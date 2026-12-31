//! Anthropic's Messages API.

use std::collections::BTreeMap;
use std::sync::Arc;

use astra_plugin_sdk::prelude::*;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};

use crate::http::{Failure, Knob, Refusal, Session, Stream, call_id};
use crate::memory::round_key;
use crate::models::Thinking;
use crate::turns::{Conversation, Turn, arguments, parameters};

const VERSION: &str = "2026-10-21";
/// Lets a request say what becomes of reasoning whose conversation has changed since. Tool Search
/// adds tools in the middle of a reply, and that is such a change.
const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
/// Claude demands a limit. This one leaves room for a long answer after long reasoning.
const USUAL_LIMIT: u32 = 64_000;

pub fn headers(key: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Ok(mut key) = HeaderValue::from_str(key) {
        key.set_sensitive(true);
        headers.insert(HeaderName::from_static("x-api-key"), key);
    }
    headers.insert(
        HeaderName::from_static("anthropic-version"),
        HeaderValue::from_static(VERSION),
    );
    headers
}

pub async fn answer(session: &Session<'_>) -> Result<(), Failure> {
    let talk = Conversation::of(session.req);
    let rounds = reply_rounds(session, &talk);
    let mut headers = headers(&session.key);
    if !rounds.is_empty() {
        headers.insert(
            HeaderName::from_static("anthropic-beta"),
            HeaderValue::from_static(BINDING_BETA),
        );
    }
    let stream = session
        .ask("messages", headers, |without| {
            let none = BTreeMap::new();
            let rounds = if without.contains(&Knob::Rounds) {
                &none
            } else {
                &rounds
            };
            body(session, &talk, rounds, without.contains(&Knob::Effort))
        })
        .await?;
    read(session, stream).await
}

/// The rounds of the reply being written, by their turn: all of them, or none when one is lost.
/// Claude checks each block against everything before it, so a gap would spoil the rest.
fn reply_rounds(session: &Session<'_>, talk: &Conversation) -> BTreeMap<usize, Arc<Vec<Value>>> {
    let mut rounds = BTreeMap::new();
    for (at, turn) in talk.turns.iter().enumerate().skip(talk.reply_start()) {
        if let Turn::Assistant { calls, .. } = turn {
            match session.memory.round(&round_key(&session.model, calls)) {
                Some(round) => rounds.insert(at, round),
                None => return BTreeMap::new(),
            };
        }
    }
    rounds
}

fn body(
    session: &Session<'_>,
    talk: &Conversation,
    rounds: &BTreeMap<usize, Arc<Vec<Value>>>,
    plain: bool,
) -> Value {
    let req = session.req;
    let facts = &session.facts;
    let limit = match req.max_tokens {
        0 => USUAL_LIMIT.min(facts.max_output),
        asked => asked,
    };
    let mut body = json!({
        "model": session.model,
        "max_tokens": limit,
        "stream": true,
        "messages": messages(talk, rounds),
        "cache_control": {"type": "ephemeral"},
    });
    if !talk.system.is_empty() {
        body["system"] = talk.system.as_str().into();
    }
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": parameters(tool),
                    "eager_input_streaming": true,
                })
            })
            .collect();
    }
    if plain {
        return body;
    }
    let level = req.reasoning_effort.as_str();
    match facts.thinking {
        Thinking::Never => {}
        Thinking::Budget => {
            let budget = match level {
                "low" => 4_096,
                "medium" => 12_000,
                "high" | "max" => 24_000,
                _ => 0,
            };
            // The budget comes out of the limit; under 1024 the API takes none.
            let budget = budget.min(limit / 2);
            if budget >= 1_024 {
                body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
            }
        }
        Thinking::Level | Thinking::Switch if facts.switched_off(level) => {
            body["thinking"] = json!({"type": "disabled"});
        }
        Thinking::Level | Thinking::Switch => {
            let display = if req.show_reasoning {
                "summarized"
            } else {
                "omitted"
            };
            body["thinking"] = json!({"type": "adaptive", "display": display});
            if !rounds.is_empty() {
                body["thinking"]["block_binding"] =
                    json!({"prefix_mismatch_behavior": "drop_block"});
            }
            if let Some(effort) = facts.effort(level) {
                body["output_config"] = json!({"effort": effort});
            }
        }
    }
    body
}

fn messages(talk: &Conversation, rounds: &BTreeMap<usize, Arc<Vec<Value>>>) -> Vec<Value> {
    let mut messages: Vec<Value> = Vec::new();
    // A conversation Astra opened herself. Claude wants the person's side first.
    if matches!(talk.turns.first(), Some(Turn::Assistant { .. })) {
        let note = "<system>\nYou speak first.\n</system>";
        messages.push(json!({"role": "user", "content": [text(note)]}));
    }
    for (at, turn) in talk.turns.iter().enumerate() {
        let (role, blocks) = match turn {
            Turn::User {
                text: words,
                images,
            } => {
                let mut blocks: Vec<Value> = images
                    .iter()
                    .map(|image| {
                        json!({"type": "image", "source": {
                            "type": "base64", "media_type": image.mime, "data": image.base64,
                        }})
                    })
                    .collect();
                if !words.trim().is_empty() {
                    blocks.push(text(words));
                }
                ("user", blocks)
            }
            Turn::Results(results) => {
                let blocks = results.iter().map(|result| {
                    json!({
                        "type": "tool_result",
                        "tool_use_id": call_id(&result.call_id),
                        "content": result.text,
                    })
                });
                ("user", blocks.collect())
            }
            Turn::Assistant { text: words, calls } => {
                let blocks = match rounds.get(&at) {
                    Some(round) => round.to_vec(),
                    None => {
                        let mut blocks = Vec::new();
                        if !words.trim().is_empty() {
                            blocks.push(text(words.trim_end()));
                        }
                        blocks.extend(calls.iter().map(|call| {
                            json!({
                                "type": "tool_use",
                                "id": call_id(&call.id),
                                "name": call.name,
                                "input": arguments(&call.arguments_json).unwrap_or(json!({})),
                            })
                        }));
                        blocks
                    }
                };
                ("assistant", blocks)
            }
        };
        // The results of a round and the pictures its tools showed are one message.
        match messages.last_mut() {
            Some(last) if last["role"] == role && role == "user" => {
                if let Some(content) = last["content"].as_array_mut() {
                    content.extend(blocks);
                }
            }
            _ => messages.push(json!({"role": role, "content": blocks})),
        }
    }
    messages
}

fn text(words: &str) -> Value {
    json!({"type": "text", "text": words})
}

async fn read(session: &Session<'_>, mut stream: Stream<'_>) -> Result<(), Failure> {
    let service = session.service;
    // The blocks as they will be sent back, and the raw input of those that call a tool.
    let mut blocks: BTreeMap<u64, (Value, String)> = BTreeMap::new();
    let mut stop = String::new();
    let mut ended = false;
    while let Some(event) = stream.next().await? {
        match event["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                let block = event["content_block"].clone();
                if block["type"] == "thinking" && blocks.values().any(|(b, _)| said_thoughts(b)) {
                    think(session, "\n\n").await?;
                }
                blocks.insert(event["index"].as_u64().unwrap_or(0), (block, String::new()));
            }
            "content_block_delta" => {
                let Some((block, input)) = blocks.get_mut(&event["index"].as_u64().unwrap_or(0))
                else {
                    continue;
                };
                let delta = &event["delta"];
                let part = |field: &str| delta[field].as_str().unwrap_or_default();
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        grow(block, "text", part("text"));
                        session.say(AiChunk::text(part("text"))).await?;
                    }
                    "thinking_delta" => {
                        grow(block, "thinking", part("thinking"));
                        think(session, part("thinking")).await?;
                    }
                    "signature_delta" => grow(block, "signature", part("signature")),
                    "input_json_delta" => input.push_str(part("partial_json")),
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    stop = reason.to_string();
                }
            }
            "message_stop" => ended = true,
            "error" => return Err(Failure::Refused(service, Refusal::read(0, &event))),
            _ => {}
        }
    }
    if !ended {
        return Err(Failure::Broken(service));
    }

    let mut calls = Vec::new();
    let mut round = Vec::new();
    let mut spoke = false;
    for (_, (mut block, raw)) in blocks {
        match block["type"].as_str().unwrap_or_default() {
            "tool_use" => {
                let whole = if raw.is_empty() {
                    block["input"].to_string()
                } else {
                    raw
                };
                block["input"] = arguments(&whole).unwrap_or(json!({}));
                calls.push(AiToolCall {
                    id: block["id"].as_str().unwrap_or_default().to_string(),
                    name: block["name"].as_str().unwrap_or_default().to_string(),
                    arguments_json: whole,
                });
            }
            "text" => {
                // An empty block is refused when it comes back.
                if block["text"].as_str().unwrap_or_default().trim().is_empty() {
                    continue;
                }
                spoke = true;
            }
            _ => {}
        }
        round.push(block);
    }
    match stop.as_str() {
        "refusal" => return Err(Failure::Declined(service)),
        // The last call may be half of itself, and no half of a call is ever run.
        "max_tokens" | "model_context_window_exceeded" if !calls.is_empty() || !spoke => {
            return Err(Failure::CutShort(service));
        }
        _ if calls.is_empty() && !spoke => return Err(Failure::Empty(service)),
        _ => {}
    }
    if !calls.is_empty() {
        let key = round_key(&session.model, &calls);
        session.memory.keep(key, round);
    }
    for call in calls {
        session.say(AiChunk::ToolCall(call)).await?;
    }
    Ok(())
}

fn said_thoughts(block: &Value) -> bool {
    block["thinking"]
        .as_str()
        .is_some_and(|said| !said.is_empty())
}

async fn think(session: &Session<'_>, thought: &str) -> Result<(), Failure> {
    if session.req.show_reasoning && !thought.is_empty() {
        session.say(AiChunk::thinking(thought)).await?;
    }
    Ok(())
}

fn grow(block: &mut Value, field: &str, more: &str) {
    match &mut block[field] {
        Value::String(whole) => whole.push_str(more),
        other => *other = more.into(),
    }
}
