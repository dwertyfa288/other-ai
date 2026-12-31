//! Google's `generateContent`: Gemini.
//!
//! A Gemini call carries a signature, and a request without the signature of a call in the reply
//! being written is refused. So a round goes back as it came (see [`crate::memory`]), and one that
//! is not remembered says so with the word Google gives for that ([`UNSIGNED`]).

use std::collections::{HashMap, HashSet};

use astra_plugin_sdk::prelude::*;
use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::{Map, Value, json};

use crate::chat::{fresh_id, think};
use crate::http::{Failure, Knob, Refusal, Session, Stream};
use crate::memory::round_key;
use crate::models::Thinking;
use crate::turns::{Conversation, Turn, arguments, parameters};

const UNSIGNED: &str = "skip_thought_signature_validator";

pub fn headers(key: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Ok(mut value) = HeaderValue::from_str(key) {
        value.set_sensitive(true);
        headers.insert("x-goog-api-key", value);
    }
    headers
}

pub async fn answer(session: &Session<'_>) -> Result<(), Failure> {
    let talk = Conversation::of(session.req);
    let path = format!("models/{}:streamGenerateContent?alt=sse", session.model);
    let stream = session
        .ask(&path, headers(&session.key), |without| {
            body(session, &talk, without)
        })
        .await?;
    read(session, stream).await
}

fn body(session: &Session<'_>, talk: &Conversation, without: &HashSet<Knob>) -> Value {
    let req = session.req;
    let mut body = json!({
        "contents": contents(session, talk, !without.contains(&Knob::Rounds)),
    });
    if !talk.system.is_empty() {
        body["systemInstruction"] = json!({"parts": [{"text": talk.system}]});
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": schema(parameters(tool)),
                })
            })
            .collect();
        body["tools"] = json!([{"functionDeclarations": tools}]);
    }
    // No temperature: Google advises against it since Gemini 3, and the newer ones ignore it.
    let mut limit = req.max_tokens;
    if !without.contains(&Knob::Effort) && session.facts.thinking != Thinking::Never {
        let mut thinking = json!({});
        if session.facts.thinking == Thinking::Budget {
            if let Some(budget) = budget(&session.model, &req.reasoning_effort) {
                thinking["thinkingBudget"] = budget.into();
                // Reasoning is taken out of the answer's own limit.
                if limit > 0 {
                    limit = limit.saturating_add(budget);
                }
            }
        } else if let Some(level) = session.facts.effort(&req.reasoning_effort) {
            thinking["thinkingLevel"] = level.into();
        }
        if req.show_reasoning && !without.contains(&Knob::Summary) {
            thinking["includeThoughts"] = true.into();
        }
        if thinking != json!({}) {
            body["generationConfig"]["thinkingConfig"] = thinking;
        }
    }
    if limit > 0 {
        body["generationConfig"]["maxOutputTokens"] = limit.into();
    }
    body
}

/// Gemini 2.5 takes a number of tokens. Its Pro cannot stop reasoning, only do the least of it.
fn budget(model: &str, asked: &str) -> Option<u32> {
    let pro = model.contains("pro");
    Some(match asked {
        "off" if pro => 128,
        "off" => 0,
        "low" => 1_024,
        "medium" => 8_192,
        "high" => 24_576,
        "max" if pro => 32_768,
        "max" => 24_576,
        _ => return None,
    })
}

fn contents(session: &Session<'_>, talk: &Conversation, with_rounds: bool) -> Vec<Value> {
    // A result names its function, and the call's id where the call had one of Gemini's own.
    let mut called: HashMap<&str, (&str, bool)> = HashMap::new();
    let mut contents = Vec::new();
    for turn in &talk.turns {
        let (role, parts) = match turn {
            Turn::User { text, images } => {
                let mut parts = Vec::new();
                if !text.trim().is_empty() {
                    parts.push(json!({"text": text}));
                }
                parts.extend(images.iter().map(
                    |image| json!({"inlineData": {"mimeType": image.mime, "data": image.base64}}),
                ));
                ("user", parts)
            }
            Turn::Results(results) => {
                let parts = results.iter().map(|result| {
                    let (name, own_id) = called
                        .get(result.call_id.as_str())
                        .copied()
                        .unwrap_or(("unknown", false));
                    let mut answer = json!({"name": name, "response": {"result": result.text}});
                    if own_id {
                        answer["id"] = result.call_id.as_str().into();
                    }
                    json!({"functionResponse": answer})
                });
                ("user", parts.collect())
            }
            Turn::Assistant { text, calls } => {
                let round = (with_rounds && !calls.is_empty())
                    .then(|| session.memory.round(&round_key(&session.model, calls)))
                    .flatten();
                for call in calls {
                    let own_id = round.iter().flat_map(|round| round.iter());
                    let own_id = own_id
                        .into_iter()
                        .any(|p| p["functionCall"]["id"] == call.id);
                    called.insert(&call.id, (&call.name, own_id));
                }
                let parts = round.map(|round| round.to_vec()).unwrap_or_else(|| {
                    let mut parts = Vec::new();
                    if !text.trim().is_empty() {
                        parts.push(json!({"text": text}));
                    }
                    parts.extend(calls.iter().enumerate().map(|(at, call)| {
                        let args = arguments(&call.arguments_json).unwrap_or_else(|| json!({}));
                        let mut part = json!({"functionCall": {"name": call.name, "args": args}});
                        // Only the first call of a round is signed.
                        if at == 0 {
                            part["thoughtSignature"] = UNSIGNED.into();
                        }
                        part
                    }));
                    parts
                });
                ("model", parts)
            }
        };
        contents.push(json!({"role": role, "parts": parts}));
    }
    contents
}

/// A tool's schema in the part of OpenAPI that Gemini reads. It refuses a whole request for one
/// word it does not know, and tools of other plugins and MCP servers bring many.
fn schema(value: Value) -> Value {
    let Value::Object(given) = value else {
        return json!({});
    };
    let mut kept = Map::new();
    for (word, value) in given {
        match (word.as_str(), value) {
            ("properties", Value::Object(fields)) => {
                let fields = fields.into_iter().map(|(name, of)| (name, schema(of)));
                kept.insert(word, Value::Object(fields.collect()));
            }
            ("items", of @ Value::Object(_)) => {
                kept.insert(word, schema(of));
            }
            ("anyOf" | "oneOf" | "allOf", Value::Array(kinds)) => {
                let kinds = kinds.into_iter().map(schema).collect();
                kept.insert("anyOf".into(), Value::Array(kinds));
            }
            // `["string", "null"]` is a string that may be left empty.
            ("type", Value::Array(kinds)) => {
                if kinds.iter().any(|kind| kind == "null") {
                    kept.insert("nullable".into(), true.into());
                }
                if let Some(kind) = kinds.into_iter().find(|kind| kind != "null") {
                    kept.insert(word, kind);
                }
            }
            // Its enum holds words only.
            ("enum", Value::Array(values)) if values.iter().all(Value::is_string) => {
                kept.insert(word, Value::Array(values));
            }
            ("const", value @ Value::String(_)) => {
                kept.entry("enum").or_insert_with(|| json!([value]));
            }
            ("format", value)
                if ["date-time", "float", "double", "int32", "int64"]
                    .iter()
                    .any(|known| value == *known) =>
            {
                kept.insert(word, value);
            }
            (
                "type" | "description" | "required" | "nullable" | "minimum" | "maximum"
                | "minLength" | "maxLength" | "minItems" | "maxItems" | "pattern",
                value,
            ) => {
                kept.insert(word, value);
            }
            _ => {}
        }
    }
    if !kept.contains_key("type") && !kept.contains_key("anyOf") {
        let kind = if kept.contains_key("properties") {
            Some("object")
        } else if kept.contains_key("items") {
            Some("array")
        } else if kept.contains_key("enum") {
            Some("string")
        } else {
            None
        };
        if let Some(kind) = kind {
            kept.insert("type".into(), kind.into());
        }
    }
    Value::Object(kept)
}

async fn read(session: &Session<'_>, mut stream: Stream<'_>) -> Result<(), Failure> {
    let service = session.service;
    let mut round: Vec<Value> = Vec::new();
    let mut calls: Vec<AiToolCall> = Vec::new();
    let mut spoke = false;
    let mut finish = String::new();
    let mut why = String::new();
    while let Some(event) = stream.next().await? {
        if !event["error"].is_null() {
            return Err(Failure::Refused(service, Refusal::read(0, &event)));
        }
        if event["promptFeedback"]["blockReason"].is_string() {
            return Err(Failure::Declined(service));
        }
        let candidate = &event["candidates"][0];
        for part in candidate["content"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let words = part["text"].as_str().unwrap_or_default();
            if part["thought"] == true {
                think(session, words).await?;
                continue;
            }
            let call = &part["functionCall"];
            if let Some(name) = call["name"].as_str() {
                let args = Some(&call["args"]).filter(|args| args.is_object());
                calls.push(AiToolCall {
                    id: call["id"].as_str().map_or_else(fresh_id, str::to_string),
                    name: name.to_string(),
                    arguments_json: args.map_or_else(|| "{}".to_string(), Value::to_string),
                });
                round.push(part.clone());
            } else if !words.is_empty() {
                spoke |= !words.trim().is_empty();
                session.say(AiChunk::text(words)).await?;
                round.push(part.clone());
            }
        }
        if let Some(reason) = candidate["finishReason"].as_str() {
            finish = reason.to_string();
            why = candidate["finishMessage"]
                .as_str()
                .unwrap_or(reason)
                .to_string();
        }
    }
    match finish.as_str() {
        "" => return Err(Failure::Broken(service)),
        "MAX_TOKENS" if !calls.is_empty() || !spoke => return Err(Failure::CutShort(service)),
        "STOP" | "MAX_TOKENS" if calls.is_empty() && !spoke => return Err(Failure::Empty(service)),
        "STOP" | "MAX_TOKENS" => {}
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "ESCALATION" => {
            return Err(Failure::Declined(service));
        }
        // A call it could not write down, and whatever Google adds later.
        reason => {
            let refusal = Refusal {
                kind: reason.to_string(),
                message: why,
                ..Refusal::default()
            };
            return Err(Failure::Refused(service, refusal));
        }
    }
    if !calls.is_empty() {
        session
            .memory
            .keep(round_key(&session.model, &calls), round);
    }
    for call in calls {
        session.say(AiChunk::ToolCall(call)).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_schema_keeps_only_what_gemini_reads() {
        let given = json!({
            "$schema": "x", "type": "object", "additionalProperties": false, "required": ["a"],
            "properties": {
                "title": {"type": ["string", "null"], "title": "T", "format": "uri"},
                "kind": {"oneOf": [{"const": "a"}, {"type": "integer", "enum": [1, 2]}]},
                "list": {"items": {"type": "string", "examples": ["x"]}},
            },
        });
        assert_eq!(
            schema(given),
            json!({
                "type": "object", "required": ["a"],
                "properties": {
                    "title": {"type": "string", "nullable": true},
                    "kind": {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "integer"}]},
                    "list": {"type": "array", "items": {"type": "string"}},
                },
            })
        );
    }
}
