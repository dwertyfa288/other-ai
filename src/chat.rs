//! Chat Completions: DeepSeek, OpenRouter, and the servers that copied OpenAI's older API. Those
//! are many (Ollama, LM Studio, vLLM, …) and differ in small ways, so the reading is lenient.

use std::collections::HashSet;

use astra_plugin_sdk::prelude::*;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde_json::{Value, json};

use crate::http::{Failure, Knob, Refusal, Session, Stream};
use crate::memory::round_key;
use crate::responses::tidy;
use crate::service::Service;
use crate::turns::{Conversation, Turn, arguments, parameters};

pub fn bearer(headers: &mut HeaderMap, key: &str) {
    if key.is_empty() {
        return;
    }
    if let Ok(mut value) = HeaderValue::from_str(&format!("Bearer {key}")) {
        value.set_sensitive(true);
        headers.insert(AUTHORIZATION, value);
    }
}

pub async fn answer(session: &Session<'_>) -> Result<(), Failure> {
    let talk = Conversation::of(session.req);
    let mut headers = HeaderMap::new();
    bearer(&mut headers, &session.key);
    let stream = session
        .ask("chat/completions", headers, |without| {
            body(session, &talk, without)
        })
        .await?;
    read(session, stream).await
}

fn body(session: &Session<'_>, talk: &Conversation, without: &HashSet<Knob>) -> Value {
    let req = session.req;
    let mut body = json!({
        "model": session.model,
        "messages": messages(session, talk, !without.contains(&Knob::Rounds)),
        "stream": true,
    });
    if req.max_tokens > 0 {
        body["max_tokens"] = req.max_tokens.into();
    }
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|tool| {
                json!({"type": "function", "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters(tool),
                }})
            })
            .collect();
    }
    if !without.contains(&Knob::Temperature) {
        body["temperature"] = tidy(req.temperature);
    }
    if !without.contains(&Knob::Effort) {
        let routed = session.service == Service::OpenRouter;
        if session.facts.switched_off(&req.reasoning_effort) {
            if routed {
                body["reasoning"] = json!({"enabled": false});
            } else {
                body["thinking"] = json!({"type": "disabled"});
            }
        } else if let Some(effort) = session.facts.effort(&req.reasoning_effort) {
            if routed {
                body["reasoning"] = json!({"effort": effort});
            } else {
                body["reasoning_effort"] = effort.into();
            }
        }
    }
    body
}

fn messages(session: &Session<'_>, talk: &Conversation, with_rounds: bool) -> Vec<Value> {
    let deepseek = session.service == Service::DeepSeek;
    let start = talk.reply_start();
    let mut messages = Vec::new();
    if !talk.system.is_empty() {
        messages.push(json!({"role": "system", "content": talk.system}));
    }
    for (at, turn) in talk.turns.iter().enumerate() {
        match turn {
            Turn::User { text, images } if images.is_empty() => {
                messages.push(json!({"role": "user", "content": text}));
            }
            Turn::User { text, images } => {
                let mut parts = Vec::new();
                if !text.trim().is_empty() {
                    parts.push(json!({"type": "text", "text": text}));
                }
                parts.extend(images.iter().map(|image| {
                    json!({"type": "image_url", "image_url": {"url": image.data_url()}})
                }));
                messages.push(json!({"role": "user", "content": parts}));
            }
            Turn::Results(results) => messages.extend(results.iter().map(|result| {
                json!({"role": "tool", "tool_call_id": result.call_id, "content": result.text})
            })),
            Turn::Assistant { text, calls } => {
                let mut message = json!({"role": "assistant", "content": text});
                if !calls.is_empty() {
                    message["tool_calls"] = calls
                        .iter()
                        .map(|call| {
                            let whole = arguments(&call.arguments_json).is_some()
                                && !call.arguments_json.trim().is_empty();
                            json!({"id": call.id, "type": "function", "function": {
                                "name": call.name,
                                "arguments": if whole { &call.arguments_json } else { "{}" },
                            }})
                        })
                        .collect();
                }
                // DeepSeek wants the field on every message of its own once tools are in play,
                // empty where the words are lost; other servers, their own field within a reply.
                if deepseek {
                    message["reasoning_content"] = "".into();
                }
                if with_rounds
                    && !calls.is_empty()
                    && (deepseek || at >= start)
                    && let Some(round) = session.memory.round(&round_key(&session.model, calls))
                {
                    for field in round.iter().filter_map(Value::as_object) {
                        for (name, words) in field {
                            message[name] = words.clone();
                        }
                    }
                }
                messages.push(message);
            }
        }
    }
    messages
}

#[derive(Default)]
struct Call {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
}

async fn read(session: &Session<'_>, mut stream: Stream<'_>) -> Result<(), Failure> {
    let service = session.service;
    let mut calls: Vec<Call> = Vec::new();
    let mut thoughts: Option<(&str, String)> = None;
    let mut details: Vec<Value> = Vec::new();
    let mut tags = (service == Service::Own).then(ThinkTags::default);
    let mut spoke = false;
    let mut finish = String::new();
    while let Some(event) = stream.next().await? {
        if !event["error"].is_null() {
            return Err(Failure::Refused(service, Refusal::read(0, &event)));
        }
        let choice = &event["choices"][0];
        let delta = &choice["delta"];
        // One server may send the same words in two of these fields: the first it uses is the one.
        let field = match &thoughts {
            Some((field, _)) => Some(*field),
            None => ["reasoning_content", "reasoning"]
                .into_iter()
                .find(|name| delta[*name].as_str().is_some_and(|s| !s.is_empty())),
        };
        if let Some(field) = field
            && let Some(words) = delta[field].as_str()
        {
            let (_, whole) = thoughts.get_or_insert((field, String::new()));
            whole.push_str(words);
            think(session, words).await?;
        }
        for piece in delta["reasoning_details"].as_array().into_iter().flatten() {
            join_detail(&mut details, piece);
        }
        if let Some(words) = delta["content"].as_str() {
            let (aside, words) = match &mut tags {
                Some(tags) => tags.split(words),
                None => (String::new(), words.to_string()),
            };
            think(session, &aside).await?;
            spoke |= !words.trim().is_empty();
            if !words.is_empty() {
                session.say(AiChunk::text(words)).await?;
            }
        }
        for part in delta["tool_calls"].as_array().into_iter().flatten() {
            add(&mut calls, part);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            finish = reason.to_string();
        }
    }
    if let Some(rest) = tags.map(ThinkTags::rest).filter(|rest| !rest.is_empty()) {
        spoke |= !rest.trim().is_empty();
        session.say(AiChunk::text(rest)).await?;
    }
    calls.retain(|call| !call.name.is_empty());
    match finish.as_str() {
        "content_filter" => return Err(Failure::Declined(service)),
        "length" if !calls.is_empty() || !spoke => return Err(Failure::CutShort(service)),
        // DeepSeek's word for a machine that gave out in the middle.
        "insufficient_system_resource" | "error" => return Err(Failure::Broken(service)),
        // The connection ended and nobody said the answer had. Some servers never say.
        "" if !calls.is_empty() && calls.iter().any(|c| arguments(&c.arguments).is_none()) => {
            return Err(Failure::Broken(service));
        }
        _ if calls.is_empty() && !spoke => return Err(Failure::Empty(service)),
        _ => {}
    }
    let calls: Vec<AiToolCall> = calls
        .into_iter()
        .map(|call| AiToolCall {
            id: if call.id.is_empty() {
                fresh_id()
            } else {
                call.id
            },
            name: call.name,
            arguments_json: call.arguments,
        })
        .collect();
    // OpenRouter's blocks hold the words too, with the signatures the model behind it checks.
    let round = if details.is_empty() {
        thoughts.map(|(field, words)| json!({ field: words }))
    } else {
        Some(json!({"reasoning_details": details}))
    };
    if let Some(round) = round.filter(|_| !calls.is_empty()) {
        let round = vec![round];
        session
            .memory
            .keep(round_key(&session.model, &calls), round);
    }
    for call in calls {
        session.say(AiChunk::ToolCall(call)).await?;
    }
    Ok(())
}

pub async fn think(session: &Session<'_>, words: &str) -> Result<(), Failure> {
    if session.req.show_reasoning && !words.is_empty() {
        session.say(AiChunk::thinking(words)).await?;
    }
    Ok(())
}

/// A piece of OpenRouter's `reasoning_details`: the text of one block comes in many, and its
/// signature after them. An encrypted block comes whole.
fn join_detail(details: &mut Vec<Value>, piece: &Value) {
    let last = details.last_mut().filter(|last| {
        last["type"] == piece["type"] && last["index"] == piece["index"] && piece["data"].is_null()
    });
    let (Some(last), Some(fields)) = (last, piece.as_object()) else {
        details.push(piece.clone());
        return;
    };
    for (name, value) in fields {
        match (last[name].as_str(), value.as_str()) {
            (Some(so_far), Some(more)) if name == "text" || name == "summary" => {
                last[name] = format!("{so_far}{more}").into();
            }
            _ if !value.is_null() => last[name] = value.clone(),
            _ => {}
        }
    }
}

/// A piece of a call: joined to the one it continues. Some servers number no pieces, and then a
/// new id is a new call.
fn add(calls: &mut Vec<Call>, part: &Value) {
    let index = part["index"].as_u64();
    let id = part["id"].as_str().unwrap_or_default();
    let at = match index {
        Some(_) => calls.iter().position(|call| call.index == index),
        None => calls
            .len()
            .checked_sub(1)
            .filter(|last| id.is_empty() || calls[*last].id == id),
    };
    let call = match at {
        Some(at) => &mut calls[at],
        None => {
            calls.push(Call {
                index,
                ..Call::default()
            });
            let last = calls.len() - 1;
            &mut calls[last]
        }
    };
    if call.id.is_empty() {
        call.id = id.to_string();
    }
    let function = &part["function"];
    if call.name.is_empty() {
        call.name = function["name"].as_str().unwrap_or_default().to_string();
    }
    match &function["arguments"] {
        Value::String(more) => call.arguments.push_str(more),
        whole @ Value::Object(_) => call.arguments = whole.to_string(),
        _ => {}
    }
}

/// A server that names no calls still needs its results matched to them.
pub fn fresh_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    format!("call_{now:x}_{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// Takes `<think>…</think>` off the front of an answer: a local server often leaves a model's
/// reasoning in its text.
#[derive(Default)]
struct ThinkTags {
    held: String,
    place: Place,
}

#[derive(Default, PartialEq)]
enum Place {
    #[default]
    Start,
    Inside,
    Past,
}

impl ThinkTags {
    /// The reasoning and the answer in `more`. What may be half a tag waits for the rest.
    fn split(&mut self, more: &str) -> (String, String) {
        const OPEN: &str = "<think>";
        const CLOSE: &str = "</think>";
        if self.place == Place::Past {
            return (String::new(), more.to_string());
        }
        self.held.push_str(more);
        if self.place == Place::Start {
            let seen = self.held.trim_start();
            if let Some(inside) = seen.strip_prefix(OPEN) {
                self.held = inside.to_string();
                self.place = Place::Inside;
            } else if OPEN.starts_with(seen) {
                return Default::default();
            } else {
                self.place = Place::Past;
                return (String::new(), std::mem::take(&mut self.held));
            }
        }
        if let Some((aside, answer)) = self.held.split_once(CLOSE) {
            let split = (aside.to_string(), answer.trim_start().to_string());
            self.held.clear();
            self.place = Place::Past;
            return split;
        }
        let half = (1..CLOSE.len())
            .rev()
            .find(|n| self.held.ends_with(&CLOSE[..*n]))
            .unwrap_or(0);
        let kept = self.held.split_off(self.held.len() - half);
        (std::mem::replace(&mut self.held, kept), String::new())
    }

    /// Text that began like a tag and was none.
    fn rest(self) -> String {
        match self.place {
            Place::Start => self.held,
            Place::Inside | Place::Past => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_tags_are_taken_off_wherever_the_text_is_cut() {
        let whole = "\n<think>2 < 3, да</think>\n\nОтвет: 5 < 6";
        let letters: Vec<char> = whole.chars().collect();
        for size in 1..=letters.len() {
            let mut tags = ThinkTags::default();
            let (mut aside, mut answer) = (String::new(), String::new());
            for piece in letters.chunks(size) {
                let (a, b) = tags.split(&piece.iter().collect::<String>());
                aside += &a;
                answer += &b;
            }
            answer += &tags.rest();
            assert_eq!(aside, "2 < 3, да", "pieces of {size}");
            assert_eq!(answer.trim_start(), "Ответ: 5 < 6", "pieces of {size}");
        }
        let mut plain = ThinkTags::default();
        assert_eq!(plain.split("<th").1, "");
        assert_eq!(plain.split("ree>").1, "<three>");
    }

    #[test]
    fn pieces_of_calls_are_joined_with_and_without_numbers() {
        let mut calls = Vec::new();
        for part in [
            json!({"index": 0, "id": "a", "function": {"name": "one", "arguments": "{\"x\""}}),
            json!({"index": 1, "id": "b", "function": {"name": "two", "arguments": ""}}),
            json!({"index": 0, "function": {"arguments": ":1}"}}),
        ] {
            add(&mut calls, &part);
        }
        assert_eq!(calls[0].arguments, "{\"x\":1}");
        assert_eq!(calls[1].name, "two");

        let mut calls = Vec::new();
        for part in [
            json!({"id": "a", "function": {"name": "one", "arguments": {"x": 1}}}),
            json!({"id": "b", "function": {"name": "two", "arguments": "{}"}}),
        ] {
            add(&mut calls, &part);
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, "{\"x\":1}");
    }
}
