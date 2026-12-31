//! The whole plugin against stand-in services: a local server that keeps what it was sent and
//! gives the answers a test wrote.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use astra_plugin_sdk::testing::{Harness, Running};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::settings::OWN;
use super::*;

struct Asked {
    head: String,
    body: Value,
}

struct Server {
    url: String,
    asked: Arc<Mutex<Vec<Asked>>>,
}

impl Server {
    /// Answers each request with the next of `answers`: a status and a body.
    async fn with(answers: Vec<(u16, String)>) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let asked: Arc<Mutex<Vec<Asked>>> = Arc::default();
        let kept = asked.clone();
        let mut answers = VecDeque::from(answers);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut raw = Vec::new();
                let (head, start) = loop {
                    let mut part = [0; 4096];
                    let n = socket.read(&mut part).await.unwrap();
                    raw.extend_from_slice(&part[..n]);
                    if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break (String::from_utf8_lossy(&raw[..at]).to_lowercase(), at + 4);
                    }
                };
                let length: usize = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .map_or(0, |n| n.parse().unwrap());
                while raw.len() < start + length {
                    let mut part = [0; 4096];
                    let n = socket.read(&mut part).await.unwrap();
                    raw.extend_from_slice(&part[..n]);
                }
                let body = serde_json::from_slice(&raw[start..]).unwrap_or(Value::Null);
                kept.lock().unwrap().push(Asked { head, body });
                let (status, answer) = answers.pop_front().expect("one request too many");
                let reply = format!(
                    "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{answer}",
                    answer.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
            }
        });
        Self { url, asked }
    }

    fn body(&self, at: usize) -> Value {
        self.asked.lock().unwrap()[at].body.clone()
    }

    fn head(&self, at: usize) -> String {
        self.asked.lock().unwrap()[at].head.clone()
    }

    fn count(&self) -> usize {
        self.asked.lock().unwrap().len()
    }
}

fn events(events: &[Value]) -> (u16, String) {
    let lines = events.iter().map(|event| format!("data: {event}\n\n"));
    (200, lines.collect())
}

async fn plugin(server: &Server, config: Value) -> Running<OtherAi> {
    let url = || server.url.clone();
    let endpoints = Endpoints {
        openai: url(),
        claude: url(),
        gemini: url(),
        deepseek: url(),
        grok: url(),
        openrouter: url(),
    };
    Harness::new(OtherAi::at(endpoints))
        .with_config(config)
        .start()
        .await
        .unwrap()
}

fn message(role: &str, content: &str) -> AiMessage {
    AiMessage {
        role: role.into(),
        content: content.into(),
        ..Default::default()
    }
}

fn request(model: &str, messages: Vec<AiMessage>) -> AiRequest {
    AiRequest {
        model: model.into(),
        messages,
        system_prompt: "You are Astra.".into(),
        temperature: 0.7,
        show_reasoning: true,
        reasoning_effort: "high".into(),
        tools: vec![astra_plugin_sdk::proto::PluginToolDef {
            name: "weather".into(),
            description: "Weather in a city".into(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.into(),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// What Astra sends after it ran the calls of `chunks`: the same conversation, one round longer.
fn after(messages: &[AiMessage], chunks: &[AiChunk]) -> Vec<AiMessage> {
    let mut messages = messages.to_vec();
    let mut round = message("assistant", &text_of(chunks));
    round.tool_calls = calls_of(chunks);
    let results = round.tool_calls.iter().map(|call| {
        let mut result = message("tool", "+20");
        result.tool_call_id = call.id.clone();
        result
    });
    let results: Vec<_> = results.collect();
    messages.push(round);
    messages.extend(results);
    messages
}

fn text_of(chunks: &[AiChunk]) -> String {
    let words = chunks.iter().filter_map(|chunk| match chunk {
        AiChunk::Text(words) => Some(words.as_str()),
        _ => None,
    });
    words.collect()
}

fn thoughts_of(chunks: &[AiChunk]) -> String {
    let words = chunks.iter().filter_map(|chunk| match chunk {
        AiChunk::Thinking(words) => Some(words.as_str()),
        _ => None,
    });
    words.collect()
}

fn calls_of(chunks: &[AiChunk]) -> Vec<AiToolCall> {
    let calls = chunks.iter().filter_map(|chunk| match chunk {
        AiChunk::ToolCall(call) => Some(call.clone()),
        _ => None,
    });
    calls.collect()
}

fn no_list() -> (u16, String) {
    (404, "{}".into())
}

fn chat(delta: Value) -> Value {
    json!({"choices": [{"index": 0, "delta": delta}]})
}

fn chat_end(reason: &str) -> Value {
    json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
}

fn claude_round() -> (u16, String) {
    events(&[
        json!({"type": "message_start", "message": {"id": "m"}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Need the weather."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Смотрю."}}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"Рим\"}"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
        json!({"type": "message_stop"}),
    ])
}

fn claude_text(words: &str) -> (u16, String) {
    events(&[
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": words}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ])
}

#[tokio::test]
async fn claude_gets_its_reasoning_back_with_the_results() {
    let server = Server::with(vec![no_list(), claude_round(), claude_text("В Риме +20.")]).await;
    let h = plugin(&server, json!({"claude_key": " k-1 \n"})).await;
    let mut picture = message("user", "Погода?");
    picture.images = vec![AiImage {
        mime_type: "image/png".into(),
        data: vec![1],
        filename: String::new(),
    }];
    let asked = vec![picture];
    let chunks = h
        .ai_complete(request("anthropic/claude-opus-5-6", asked.clone()))
        .await
        .unwrap();
    assert_eq!(thoughts_of(&chunks), "Need the weather.");
    assert_eq!(text_of(&chunks), "Смотрю.");
    assert_eq!(calls_of(&chunks)[0].arguments_json, "{\"city\":\"Рим\"}");

    let head = server.head(1);
    assert!(head.starts_with("post /v1/messages "), "{head}");
    assert!(head.contains("x-api-key: k-1"), "{head}");
    let first = server.body(1);
    assert_eq!(first["model"], "claude-opus-5-6");
    assert_eq!(first["max_tokens"], 64_000);
    assert_eq!(first["output_config"]["effort"], "high");
    assert_eq!(first["thinking"]["type"], "adaptive");
    assert!(first["temperature"].is_null());
    assert_eq!(first["messages"][0]["content"][0]["type"], "image");

    let next = after(&asked, &chunks);
    let answer = h
        .ai_complete(request("anthropic/claude-opus-5-6", next))
        .await
        .unwrap();
    assert_eq!(text_of(&answer), "В Риме +20.");
    let second = server.body(2);
    assert_eq!(
        second["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": "Need the weather.", "signature": "SIG"},
            {"type": "text", "text": "Смотрю."},
            {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Рим"}},
        ])
    );
    assert_eq!(
        second["messages"][2]["content"][0]["tool_use_id"],
        "toolu_1"
    );
    assert_eq!(
        second["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
    assert!(server.head(2).contains("anthropic-beta: thinking-binding"));
}

#[tokio::test]
async fn half_a_call_is_never_run() {
    let cut = events(&[
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "weather", "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"ci"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}),
        json!({"type": "message_stop"}),
    ]);
    let lost = events(&[
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "Полов"}}),
    ]);
    let server = Server::with(vec![no_list(), cut, lost]).await;
    let h = plugin(&server, json!({"claude_key": "k"})).await;
    let ask = || request("anthropic/claude-opus-5-6", vec![message("user", "?")]);
    let error = h.ai_complete(ask()).await.unwrap_err().to_string();
    assert!(error.contains("length limit"), "{error}");
    let error = h.ai_complete(ask()).await.unwrap_err().to_string();
    assert!(error.contains("connection"), "{error}");
}

#[tokio::test]
async fn openai_gets_its_reasoning_back_and_is_not_asked_twice_for_what_it_refused() {
    let refused = json!({"error": {"code": "unsupported_value", "message": "Your organization must be verified to generate reasoning summaries."}});
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC"});
    let call = json!({"type": "function_call", "id": "fc_1", "status": "completed", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"Rome\"}"});
    let round = events(&[
        json!({"type": "response.output_item.done", "output_index": 0, "item": reasoning}),
        json!({"type": "response.output_item.done", "output_index": 1, "item": call}),
        json!({"type": "response.completed", "response": {"status": "completed"}}),
    ]);
    let answer = events(&[
        json!({"type": "response.output_text.delta", "delta": "+20"}),
        json!({"type": "response.completed", "response": {"status": "completed"}}),
    ]);
    let server = Server::with(vec![no_list(), (400, refused.to_string()), round, answer]).await;
    let h = plugin(&server, json!({"openai_key": "k"})).await;
    let asked = vec![message("user", "Погода?")];
    let chunks = h
        .ai_complete(request("openai/gpt-6.2-sol", asked.clone()))
        .await
        .unwrap();
    assert_eq!(server.body(1)["reasoning"]["summary"], "auto");
    let retried = server.body(2);
    assert_eq!(retried["reasoning"], json!({"effort": "high"}));
    assert_eq!(retried["store"], false);
    assert!(retried["temperature"].is_null());

    let next = after(&asked, &chunks);
    let answer = h
        .ai_complete(request("openai/gpt-6.2-sol", next))
        .await
        .unwrap();
    assert_eq!(text_of(&answer), "+20");
    let second = server.body(3);
    assert_eq!(second["reasoning"], json!({"effort": "high"}));
    assert_eq!(
        second["input"],
        json!([
            {"role": "user", "content": [{"type": "input_text", "text": "Погода?"}]},
            reasoning,
            {"type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"Rome\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "+20"},
        ])
    );
    assert!(server.head(3).starts_with("post /v1/responses "));
}

#[tokio::test]
async fn deepseek_gets_its_reasoning_back_on_every_message_of_its_own() {
    let round = events(&[
        chat(json!({"reasoning_content": "Hm"})),
        chat(json!({"reasoning_content": "m."})),
        chat(
            json!({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "weather", "arguments": "{}"}}]}),
        ),
        chat_end("tool_calls"),
    ]);
    let answer = events(&[chat(json!({"content": "+20"})), chat_end("stop")]);
    let quiet = events(&[chat(json!({"content": "Да"})), chat_end("stop")]);
    let server = Server::with(vec![no_list(), round, answer, quiet]).await;
    let h = plugin(&server, json!({"deepseek_key": "k"})).await;
    let asked = vec![
        message("user", "Привет"),
        message("assistant", "Привет!"),
        message("user", "Погода?"),
    ];
    let model = "deepseek/deepseek-flash";
    let chunks = h.ai_complete(request(model, asked.clone())).await.unwrap();
    assert_eq!(thoughts_of(&chunks), "Hmm.");
    let next = after(&asked, &chunks);
    h.ai_complete(request(model, next)).await.unwrap();
    let sent = server.body(2);
    assert_eq!(sent["messages"][2]["reasoning_content"], "");
    assert_eq!(sent["messages"][4]["reasoning_content"], "Hmm.");
    assert_eq!(sent["reasoning_effort"], "high");
    assert_eq!(sent["temperature"], 0.7);

    let mut off = request(model, asked);
    off.reasoning_effort = "off".into();
    h.ai_complete(off).await.unwrap();
    assert_eq!(server.body(3)["thinking"]["type"], "disabled");
    assert!(server.body(3)["reasoning_effort"].is_null());
}

#[tokio::test]
async fn gemini_gets_its_signed_calls_back() {
    let list = json!({"models": [
        {"name": "models/gemini-helium", "displayName": "Gemini Helium", "inputTokenLimit": 1_048_576, "outputTokenLimit": 65_536, "supportedGenerationMethods": ["generateContent"], "thinking": true},
        {"name": "models/gemini-live-1", "supportedGenerationMethods": ["bidiGenerateContent"]},
        {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent"]},
    ]});
    let signed = json!({"functionCall": {"id": "g1", "name": "weather", "args": {"city": "Рим"}}, "thoughtSignature": "SIG"});
    let second = json!({"functionCall": {"name": "weather", "args": {}}});
    let part =
        |part: &Value| json!({"candidates": [{"content": {"role": "model", "parts": [part]}}]});
    let end =
        json!({"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}]});
    let round = events(&[
        part(&json!({"text": "Надо узнать.", "thought": true})),
        part(&json!({"text": "Смотрю."})),
        part(&signed),
        part(&second),
        end.clone(),
    ]);
    let answer = || events(&[part(&json!({"text": "+20"})), end.clone()]);
    let server = Server::with(vec![(200, list.to_string()), round, answer(), answer()]).await;
    let h = plugin(&server, json!({"gemini_key": "k-1"})).await;
    let (models, default) = h.plugin().ai_models().await;
    assert_eq!(
        (models.len(), default.as_str()),
        (1, "google/gemini-helium")
    );
    assert_eq!(models[0].name, "Gemini Helium");

    let asked = vec![message("user", "Погода?")];
    let ask = |messages| request("google/gemini-helium", messages);
    let chunks = h.ai_complete(ask(asked.clone())).await.unwrap();
    assert_eq!(thoughts_of(&chunks), "Надо узнать.");
    assert_eq!(text_of(&chunks), "Смотрю.");
    let head = server.head(1);
    assert!(
        head.contains("/models/gemini-helium:streamgeneratecontent?alt=sse "),
        "{head}"
    );
    assert!(head.contains("x-goog-api-key: k-1"), "{head}");
    let first = server.body(1);
    assert_eq!(
        first["generationConfig"],
        json!({"thinkingConfig": {"thinkingLevel": "high", "includeThoughts": true}})
    );
    assert_eq!(
        first["systemInstruction"]["parts"][0]["text"],
        "You are Astra."
    );

    let next = after(&asked, &chunks);
    h.ai_complete(ask(next.clone())).await.unwrap();
    let sent = server.body(2);
    assert_eq!(
        sent["contents"][1]["parts"],
        json!([{"text": "Смотрю."}, signed, second])
    );
    let results = &sent["contents"][2]["parts"];
    assert_eq!(
        results[0]["functionResponse"],
        json!({"id": "g1", "name": "weather", "response": {"result": "+20"}})
    );
    assert!(results[1]["functionResponse"]["id"].is_null());

    // The same conversation after a restart: nothing is remembered, and Google is told so.
    let mut foreign = next;
    foreign[1].tool_calls[0].id = "other".into();
    h.ai_complete(ask(foreign)).await.unwrap();
    let parts = server.body(3)["contents"][1]["parts"].clone();
    assert_eq!(
        parts[1]["thoughtSignature"],
        "skip_thought_signature_validator"
    );
    assert!(parts[2]["thoughtSignature"].is_null());
}

#[tokio::test]
async fn google_errors_are_read_as_what_they_mean() {
    let error = |code: u16, status: &str, message: &str| {
        let error = json!({"error": {"code": code, "status": status, "message": message}});
        (code, json!([error]).to_string())
    };
    let server = Server::with(vec![
        no_list(),
        error(400, "INVALID_ARGUMENT", "Please pass a valid API key"),
        error(
            400,
            "FAILED_PRECONDITION",
            "User location is not supported for the API use.",
        ),
        error(
            429,
            "RESOURCE_EXHAUSTED",
            "You exceeded your current quota, please check your plan and billing details.",
        ),
    ])
    .await;
    let h = plugin(&server, json!({"gemini_key": "k"})).await;
    for expected in ["did not accept the key", "country", "too many requests"] {
        let ask = request("google/gemini-helium", vec![message("user", "?")]);
        let said = h.ai_complete(ask).await.unwrap_err().to_string();
        assert!(said.to_lowercase().contains(expected), "{said}");
    }
}

#[tokio::test]
async fn openrouter_gets_the_blocks_of_the_model_behind_it_back() {
    let model = |id: &str, more: Value| {
        let mut model = json!({"id": id, "name": format!("Name of {id}"), "context_length": 1000,
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            "supported_parameters": ["tools"]});
        for (name, value) in more.as_object().unwrap() {
            model[name] = value.clone();
        }
        model
    };
    let list = json!({"data": [
        model("a/one", json!({"reasoning": {"mandatory": false, "supported_efforts": ["high", "none"]}})),
        model("a/one:batch", json!({})),
        model("a/no-tools", json!({"supported_parameters": []})),
        model("a/switch", json!({"reasoning": {"mandatory": false}})),
        model("openrouter/auto", json!({"architecture": {"output_modalities": ["text", "image"]}})),
    ]});
    let detail = |more: Value| {
        let mut detail = json!({"type": "reasoning.text", "index": 0, "format": "x"});
        for (name, value) in more.as_object().unwrap() {
            detail[name] = value.clone();
        }
        chat(json!({"reasoning": more["text"], "reasoning_details": [detail]}))
    };
    let round = events(&[
        detail(json!({"text": "Hm"})),
        detail(json!({"text": "m."})),
        detail(json!({"signature": "SIG"})),
        chat(
            json!({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "weather", "arguments": "{}"}}]}),
        ),
        chat_end("tool_calls"),
    ]);
    let answer = || events(&[chat(json!({"content": "+20"})), chat_end("stop")]);
    let server = Server::with(vec![(200, list.to_string()), round, answer(), answer()]).await;
    let h = plugin(&server, json!({"openrouter_key": "k"})).await;
    let (models, default) = h.plugin().ai_models().await;
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "openrouter/a/one",
            "openrouter/a/switch",
            "openrouter/openrouter/auto"
        ]
    );
    assert_eq!(default, "openrouter/openrouter/auto");
    assert_eq!(models[0].name, "Name of a/one");

    let asked = vec![message("user", "Погода?")];
    let mut ask = request("openrouter/a/one", asked.clone());
    ask.reasoning_effort = "medium".into();
    let chunks = h.ai_complete(ask).await.unwrap();
    assert_eq!(thoughts_of(&chunks), "Hmm.");
    assert_eq!(server.body(1)["model"], "a/one");
    assert_eq!(server.body(1)["reasoning"], json!({"effort": "high"}));

    let next = after(&asked, &chunks);
    h.ai_complete(request("openrouter/a/one", next))
        .await
        .unwrap();
    assert_eq!(
        server.body(2)["messages"][2]["reasoning_details"],
        json!([{"type": "reasoning.text", "index": 0, "format": "x", "text": "Hmm.", "signature": "SIG"}])
    );

    let mut off = request("openrouter/a/switch", asked);
    off.reasoning_effort = "off".into();
    h.ai_complete(off).await.unwrap();
    assert_eq!(server.body(3)["reasoning"], json!({"enabled": false}));
}

#[tokio::test]
async fn an_own_server_needs_only_its_address() {
    let list = json!({"object": "list", "data": [
        {"id": "qwen3:8b"}, {"id": "nomic-embed-text"}, {"id": "llava", "context_length": 8192},
    ]});
    let answer = events(&[
        chat(json!({"role": "assistant", "content": "<think>Так"})),
        chat(json!({"content": "</think>\n\nПривет"})),
        chat_end("stop"),
    ]);
    let server = Server::with(vec![(200, list.to_string()), answer]).await;
    let h = plugin(&server, json!({"own_url": format!("{}/v1/", server.url)})).await;
    let (models, default) = h.plugin().ai_models().await;
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["own/qwen3:8b", "own/llava"]);
    assert_eq!(default, "own/qwen3:8b");
    assert_eq!(models[1].hints.as_ref().unwrap().context_window, 8192);

    let chunks = h
        .ai_complete(request("own/qwen3:8b", vec![message("user", "Привет")]))
        .await
        .unwrap();
    assert_eq!(thoughts_of(&chunks), "Так");
    assert_eq!(text_of(&chunks), "Привет");
    assert!(server.head(1).starts_with("post /v1/chat/completions "));
    assert!(!server.head(1).contains("authorization"));
}

#[tokio::test]
async fn one_wrong_key_does_not_take_the_other_services_away() {
    let server = Server::with(vec![(401, "{}".into())]).await;
    let config = json!({"openai_key": "bad", "own_url": server.url, "own_model": "a, b"});
    let h = plugin(&server, config).await;
    let (models, default) = h.plugin().ai_models().await;
    assert_eq!(models.len(), 2);
    assert_eq!(default, "own/a");
}

#[tokio::test]
async fn only_the_chosen_service_is_listed_and_the_others_still_answer() {
    let list = json!({"data": [{"id": "gpt-6.2-sol", "created": 1}]});
    let server = Server::with(vec![(200, list.to_string()), no_list(), claude_text("Да")]).await;
    let config = json!({"ai_service": "ChatGPT", "openai_key": "a", "claude_key": "b"});
    let h = plugin(&server, config).await;
    let (models, default) = h.plugin().ai_models().await;
    assert_eq!(models.len(), 1);
    assert_eq!(default, "openai/gpt-6.2-sol");
    // Another role of Astra may keep a model of a service that is not on screen now.
    let ask = request("anthropic/claude-opus-5-6", vec![message("user", "?")]);
    assert_eq!(text_of(&h.ai_complete(ask).await.unwrap()), "Да");
}

#[tokio::test]
async fn a_check_without_a_model_says_what_is_wrong_with_the_service() {
    let refused = || (401, "{}".to_string());
    let server = Server::with(vec![refused(), refused()]).await;
    let ask = || request("", vec![message("user", "?")]);
    let h = plugin(&server, json!({"ai_service": "Grok", "grok_key": "bad"})).await;
    let error = h.ai_complete(ask()).await.unwrap_err().to_string();
    assert!(error.contains("Grok did not accept the key"), "{error}");

    let h = plugin(&server, json!({"ai_service": OWN, "grok_key": "k"})).await;
    let error = h.ai_complete(ask()).await.unwrap_err().to_string();
    assert!(error.contains("address"), "{error}");
}

/// The manifest and the code name a service alike, and each field belongs to one of them.
#[test]
fn every_service_of_the_list_is_known() {
    let manifest = include_str!("../plugin.toml");
    let schema = manifest.split("\"\"\"").nth(1).unwrap();
    let schema: Value = serde_json::from_str(schema).unwrap();
    let fields = schema["properties"].as_object().unwrap();
    let services: Vec<Service> = fields["ai_service"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| {
            let ai_service = name.as_str().unwrap().to_string();
            Settings {
                ai_service,
                ..Default::default()
            }
            .chosen()
            .unwrap()
        })
        .collect();
    assert_eq!(services, Service::ALL);
    for (field, about) in fields.iter().filter(|(field, _)| *field != "ai_service") {
        let ai_service = about["x-astra-show-if"]["ai_service"]
            .as_str()
            .unwrap()
            .to_string();
        let service = Settings {
            ai_service,
            ..Default::default()
        }
        .chosen()
        .unwrap();
        assert!(
            field == service.setting() || service == Service::Own,
            "{field}"
        );
    }
}

#[tokio::test]
async fn an_error_says_what_to_do_and_never_shows_the_key() {
    let quoted = json!({"error": {"message": "Bad header: Bearer sk-secret", "type": "invalid_request_error"}});
    let long = json!({"error": {"code": "context_length_exceeded", "message": "This model's maximum context length is 10 tokens."}});
    let poor = json!({"error": {"code": "insufficient_quota", "message": "You exceeded your current quota."}});
    let server = Server::with(vec![
        no_list(),
        (401, quoted.to_string()),
        (400, quoted.to_string()),
        (400, long.to_string()),
        (429, poor.to_string()),
    ])
    .await;
    let h = plugin(&server, json!({"openai_key": "sk-secret"})).await;
    let mut said = Vec::new();
    for _ in 0..4 {
        let ask = request("openai/gpt-6.2-sol", vec![message("user", "?")]);
        said.push(h.ai_complete(ask).await.unwrap_err().to_string());
    }
    assert!(
        said.iter().all(|text| !text.contains("sk-secret")),
        "{said:?}"
    );
    assert!(said[0].contains("did not accept the key"), "{said:?}");
    assert!(said[2].contains("maximum context length"), "{said:?}");
    assert!(said[3].contains("run out of money"), "{said:?}");
    assert_eq!(server.count(), 5);

    let wrong = json!({"code": "invalid-argument", "error": "Incorrect API key provided."});
    let server = Server::with(vec![no_list(), (400, wrong.to_string())]).await;
    let h = plugin(&server, json!({"grok_key": "k"})).await;
    let ask = request("xai/grok-4.7", vec![message("user", "?")]);
    let error = h.ai_complete(ask).await.unwrap_err().to_string();
    assert!(error.contains("did not accept the key"), "{error}");

    let other = request("anthropic/claude-opus-5-6", vec![message("user", "?")]);
    let error = h.ai_complete(other).await.unwrap_err().to_string();
    assert!(error.contains("Enter a Claude key"), "{error}");
}

#[tokio::test]
async fn a_busy_service_is_asked_again() {
    let server = Server::with(vec![no_list(), (529, "{}".into()), claude_text("Да")]).await;
    let h = plugin(&server, json!({"claude_key": "k"})).await;
    let ask = request("anthropic/claude-opus-5-6", vec![message("user", "?")]);
    assert_eq!(text_of(&h.ai_complete(ask).await.unwrap()), "Да");
}

/// Every text the code asks for exists in both languages.
#[test]
fn the_languages_have_the_same_texts() {
    let keys = |file: &str| {
        let texts: Value = serde_json::from_str(file).unwrap();
        let keys = texts.as_object().unwrap().keys().cloned();
        keys.collect::<std::collections::BTreeSet<_>>()
    };
    let en = keys(include_str!("../locales/en.json"));
    assert_eq!(en, keys(include_str!("../locales/ru.json")));
    for part in include_str!("http.rs")
        .split('"')
        .filter(|p| p.starts_with("error."))
    {
        assert!(en.contains(part), "{part}");
    }
}
