//! The conversation as the dialects read it.
//!
//! Astra's history has runs these APIs refuse or misread: two messages of the person in a row
//! after a failed reply, notes in the `system` role between messages, a tool's pictures on the
//! tool's own message. Here they become turns that alternate, once for every service.

use astra_plugin_sdk::prelude::*;
use base64::Engine as _;
use serde_json::{Map, Value};

#[derive(Debug)]
pub struct Conversation {
    pub system: String,
    pub turns: Vec<Turn>,
}

#[derive(Debug)]
pub enum Turn {
    User {
        text: String,
        images: Vec<Picture>,
    },
    Assistant {
        text: String,
        calls: Vec<AiToolCall>,
    },
    /// Every result of one round. Pictures a tool showed go on the user turn after it: not every
    /// API takes them on the result.
    Results(Vec<ToolResult>),
}

#[derive(Debug)]
pub struct ToolResult {
    pub call_id: String,
    pub text: String,
}

#[derive(Debug)]
pub struct Picture {
    pub mime: String,
    pub base64: String,
}

impl Picture {
    fn of(image: &AiImage) -> Self {
        Self {
            mime: image.mime_type.clone(),
            base64: base64::engine::general_purpose::STANDARD.encode(&image.data),
        }
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.base64)
    }
}

impl Conversation {
    pub fn of(req: &AiRequest) -> Self {
        let mut system = req.system_prompt.trim().to_string();
        let mut turns: Vec<Turn> = Vec::new();
        let mut shown: Vec<Picture> = Vec::new();
        for message in &req.messages {
            let images = || message.images.iter().map(Picture::of).collect::<Vec<_>>();
            if message.role != "tool" && !shown.is_empty() {
                say(&mut turns, "", std::mem::take(&mut shown));
            }
            match message.role.as_str() {
                "system" if turns.is_empty() => join(&mut system, message.content.trim()),
                "system" => {
                    let note = message.content.trim();
                    if !note.is_empty() {
                        say(
                            &mut turns,
                            &format!("<system>\n{note}\n</system>"),
                            Vec::new(),
                        );
                    }
                }
                "assistant" => {
                    if !message.content.trim().is_empty() || !message.tool_calls.is_empty() {
                        turns.push(Turn::Assistant {
                            text: message.content.clone(),
                            calls: message.tool_calls.clone(),
                        });
                    }
                }
                "tool" => {
                    shown.extend(images());
                    let result = ToolResult {
                        call_id: message.tool_call_id.clone(),
                        text: message.content.clone(),
                    };
                    match turns.last_mut() {
                        Some(Turn::Results(results)) => results.push(result),
                        _ => turns.push(Turn::Results(vec![result])),
                    }
                }
                _ => say(&mut turns, &message.content, images()),
            }
        }
        if !shown.is_empty() {
            say(&mut turns, "", shown);
        }
        Self { system, turns }
    }

    /// Where the reply being written began: after the last assistant turn that called no tool.
    /// A model's reasoning is handed back within its reply and never beyond.
    pub fn reply_start(&self) -> usize {
        self.turns
            .iter()
            .rposition(|turn| matches!(turn, Turn::Assistant { calls, .. } if calls.is_empty()))
            .map_or(0, |at| at + 1)
    }
}

/// Add to the person's turn, or begin one.
fn say(turns: &mut Vec<Turn>, words: &str, pictures: Vec<Picture>) {
    if words.trim().is_empty() && pictures.is_empty() {
        return;
    }
    if !matches!(turns.last(), Some(Turn::User { .. })) {
        turns.push(Turn::User {
            text: String::new(),
            images: Vec::new(),
        });
    }
    if let Some(Turn::User { text, images }) = turns.last_mut() {
        join(text, words);
        images.extend(pictures);
    }
}

fn join(text: &mut String, more: &str) {
    if more.trim().is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(more);
}

/// A tool's parameters as an object schema: that is what every one of these APIs demands, and a
/// tool without parameters may come with none.
pub fn parameters(tool: &astra_plugin_sdk::proto::PluginToolDef) -> Value {
    let mut schema = match serde_json::from_str(&tool.parameters_json) {
        Ok(Value::Object(schema)) => schema,
        _ => Map::new(),
    };
    schema.entry("type").or_insert_with(|| "object".into());
    schema
        .entry("properties")
        .or_insert_with(|| Value::Object(Map::new()));
    Value::Object(schema)
}

/// A call's arguments as the object they are. A model that takes none may send nothing at all.
pub fn arguments(raw: &str) -> Option<Value> {
    if raw.trim().is_empty() {
        return Some(Value::Object(Map::new()));
    }
    serde_json::from_str(raw).ok().filter(Value::is_object)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str, content: &str) -> AiMessage {
        AiMessage {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn turns_alternate_whatever_the_history_was() {
        let mut call = message("assistant", "");
        call.tool_calls = vec![AiToolCall {
            id: "c1".into(),
            name: "look".into(),
            arguments_json: "{}".into(),
        }];
        let mut result = message("tool", "done");
        result.tool_call_id = "c1".into();
        result.images = vec![AiImage {
            mime_type: "image/png".into(),
            data: vec![1, 2, 3],
            filename: String::new(),
        }];
        let req = AiRequest {
            system_prompt: "You are Astra.".into(),
            messages: vec![
                message("system", "Memory."),
                message("user", "first"),
                message("user", "again"),
                message("assistant", "answer"),
                message("system", "It is evening."),
                message("user", "look"),
                call,
                result,
            ],
            ..Default::default()
        };
        let talk = Conversation::of(&req);
        assert_eq!(talk.system, "You are Astra.\n\nMemory.");
        assert_eq!(talk.reply_start(), 2);
        let [
            Turn::User { text: first, .. },
            Turn::Assistant { .. },
            Turn::User { text: second, .. },
            Turn::Assistant { calls, .. },
            Turn::Results(results),
            Turn::User { text: none, images },
        ] = talk.turns.as_slice()
        else {
            panic!("{:?}", talk.turns);
        };
        assert_eq!(first, "first\n\nagain");
        assert_eq!(second, "<system>\nIt is evening.\n</system>\n\nlook");
        assert_eq!((calls.len(), results.len(), images.len()), (1, 1, 1));
        assert!(none.is_empty());
    }
}
