//! OpenAI's Responses API, which xAI serves too. Its Chat Completions has no tools for a model
//! that reasons.

use std::collections::HashSet;

use astra_plugin_sdk::prelude::*;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use crate::chat::bearer;
use crate::http::{Failure, Knob, Refusal, Session, Stream, call_id};
use crate::memory::round_key;
use crate::service::Service;
use crate::turns::{Conversation, Turn, arguments, parameters};

/// The API refuses a smaller limit.
const LEAST_LIMIT: u32 = 16;

pub async fn answer(session: &Session<'_>) -> Result<(), Failure> {
    let talk = Conversation::of(session.req);
    let mut headers = HeaderMap::new();
    bearer(&mut headers, &session.key);
    let stream = session
        .ask("responses", headers, |without| {
            body(session, &talk, without)
        })
        .await?;
    read(session, stream).await
}

fn body(session: &Session<'_>, talk: &Conversation, without: &HashSet<Knob>) -> Value {
    let req = session.req;
    let reasons = session.facts.efforts.as_ref().is_none_or(|w| !w.is_empty());
    let mut body = json!({
        "model": session.model,
        "input": input(session, talk, !without.contains(&Knob::Rounds)),
        "stream": true,
        // The conversation stays with Astra: nothing is kept on their side to refer back to.
        "store": false,
    });
    if !talk.system.is_empty() {
        body["instructions"] = talk.system.as_str().into();
    }
    if req.max_tokens > 0 {
        body["max_output_tokens"] = req.max_tokens.max(LEAST_LIMIT).into();
    }
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters(tool),
                    "strict": false,
                })
            })
            .collect();
    }
    // An OpenAI model that reasons takes no temperature.
    let warm = session.service == Service::Grok || !reasons;
    if warm && !without.contains(&Knob::Temperature) {
        body["temperature"] = tidy(req.temperature);
    }
    if reasons || session.service == Service::Grok {
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    if !without.contains(&Knob::Effort) {
        if let Some(effort) = session.facts.effort(&req.reasoning_effort) {
            body["reasoning"]["effort"] = effort.into();
        }
        let summary = session.service == Service::OpenAi && reasons && req.show_reasoning;
        if summary && !without.contains(&Knob::Summary) {
            body["reasoning"]["summary"] = "auto".into();
        }
    }
    body
}

/// `0.7` as the person set it, and not the `0.699999988…` an `f32` widens to.
pub fn tidy(temperature: f32) -> Value {
    json!((f64::from(temperature) * 100.0).round() / 100.0)
}

fn input(session: &Session<'_>, talk: &Conversation, with_rounds: bool) -> Vec<Value> {
    let start = talk.reply_start();
    let mut input = Vec::new();
    for (at, turn) in talk.turns.iter().enumerate() {
        match turn {
            Turn::User { text, images } => {
                let mut parts = Vec::new();
                if !text.trim().is_empty() {
                    parts.push(json!({"type": "input_text", "text": text}));
                }
                parts.extend(
                    images
                        .iter()
                        .map(|image| json!({"type": "input_image", "image_url": image.data_url()})),
                );
                input.push(json!({"role": "user", "content": parts}));
            }
            Turn::Results(results) => input.extend(results.iter().map(|result| {
                json!({
                    "type": "function_call_output",
                    "call_id": call_id(&result.call_id),
                    "output": result.text,
                })
            })),
            Turn::Assistant { text, calls } => {
                let round = (with_rounds && at >= start)
                    .then(|| session.memory.round(&round_key(&session.model, calls)))
                    .flatten();
                if let Some(round) = round {
                    input.extend(round.iter().cloned());
                    continue;
                }
                if !text.trim().is_empty() {
                    input.push(json!({"role": "assistant", "content": text}));
                }
                input.extend(calls.iter().map(|call| {
                    json!({
                        "type": "function_call",
                        "call_id": call_id(&call.id),
                        "name": call.name,
                        "arguments": arguments(&call.arguments_json)
                            .unwrap_or(json!({}))
                            .to_string(),
                    })
                }));
            }
        }
    }
    input
}

async fn read(session: &Session<'_>, mut stream: Stream<'_>) -> Result<(), Failure> {
    let service = session.service;
    let mut calls = Vec::new();
    let mut round = Vec::new();
    let mut spoke = false;
    let mut thought = false;
    let mut end = None;
    while let Some(event) = stream.next().await? {
        let delta = event["delta"].as_str().unwrap_or_default();
        match event["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" | "response.refusal.delta" => {
                spoke |= !delta.trim().is_empty();
                session.say(AiChunk::text(delta)).await?;
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
                if session.req.show_reasoning =>
            {
                thought = true;
                session.say(AiChunk::thinking(delta)).await?;
            }
            "response.reasoning_summary_part.added" if thought => {
                session.say(AiChunk::thinking("\n\n")).await?;
            }
            "response.output_item.done" => {
                let item = &event["item"];
                if item["type"] == "function_call" {
                    calls.push(AiToolCall {
                        id: item["call_id"].as_str().unwrap_or_default().to_string(),
                        name: item["name"].as_str().unwrap_or_default().to_string(),
                        arguments_json: item["arguments"].as_str().unwrap_or("{}").to_string(),
                    });
                }
                round.extend(keepsake(item));
            }
            kind @ ("response.completed" | "response.incomplete") => {
                end = Some((kind == "response.completed", event["response"].clone()));
            }
            "response.failed" => {
                let refusal = Refusal::read(0, &event["response"]);
                return Err(Failure::Refused(service, refusal));
            }
            "error" => return Err(Failure::Refused(service, Refusal::read(0, &event))),
            _ => {}
        }
    }
    let Some((complete, response)) = end else {
        return Err(Failure::Broken(service));
    };
    if !complete && (!calls.is_empty() || !spoke) {
        let filtered = response["incomplete_details"]["reason"] == "content_filter";
        return Err(if filtered {
            Failure::Declined(service)
        } else {
            Failure::CutShort(service)
        });
    }
    if calls.is_empty() && !spoke {
        return Err(Failure::Empty(service));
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

/// An output item as the next request may carry it. Nothing is stored on their side, so an item
/// goes back whole and without the ids it would be looked up by.
fn keepsake(item: &Value) -> Option<Value> {
    match item["type"].as_str()? {
        "reasoning" => item["encrypted_content"].is_string().then(|| {
            json!({
                "type": "reasoning",
                "id": item["id"],
                "summary": item["summary"].as_array().cloned().unwrap_or_default(),
                "encrypted_content": item["encrypted_content"],
            })
        }),
        "function_call" => Some(json!({
            "type": "function_call",
            "call_id": item["call_id"],
            "name": item["name"],
            "arguments": item["arguments"],
        })),
        "message" => {
            let words: String = item["content"]
                .as_array()?
                .iter()
                .filter_map(|part| part["text"].as_str())
                .collect();
            if words.is_empty() {
                return None;
            }
            let mut message = json!({"role": "assistant", "content": words});
            // Which of its words were a remark on the way and which the answer.
            if item["phase"].is_string() {
                message["phase"] = item["phase"].clone();
            }
            Some(message)
        }
        _ => None,
    }
}
