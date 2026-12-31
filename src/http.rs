//! One request to a service: sent, retried while it is only busy, asked again without a field it
//! refuses, and read back as a stream. What goes wrong becomes a sentence for the person.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use astra_plugin_sdk::prelude::*;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde_json::Value;

use crate::memory::Memory;
use crate::models::Facts;
use crate::service::Service;
use crate::sse::Events;

/// A reasoning model, or a local one reading a long conversation, is silent for minutes.
const SILENCE: Duration = Duration::from_secs(600);
/// The waits before asking a busy service again.
const BUSY_WAITS: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(4)];
/// A limit that lifts sooner than this is waited for; a longer one is the person's to know about.
const SHORT_LIMIT: Duration = Duration::from_secs(10);

pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(SILENCE)
        // A redirect would carry the person's key to an address they never entered.
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_default()
}

/// One answer being written: everything a dialect needs to ask for it.
pub struct Session<'a> {
    pub client: &'a reqwest::Client,
    pub service: Service,
    pub base: String,
    pub key: String,
    pub model: String,
    pub facts: Facts,
    pub req: &'a AiRequest,
    pub memory: &'a Memory,
    pub chunks: &'a tokio::sync::mpsc::Sender<AiChunk>,
}

/// A part of the request a model or a server may refuse, and the answer does without.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Knob {
    Temperature,
    /// The readable summary of the reasoning: OpenAI gives it to verified organizations only.
    Summary,
    /// The reasoning of this reply's earlier rounds.
    Rounds,
    Effort,
}

impl Knob {
    const ALL: [Self; 4] = [Self::Temperature, Self::Summary, Self::Rounds, Self::Effort];

    fn blamed_by(self, message: &str) -> bool {
        let words: &[&str] = match self {
            Self::Temperature => &["temperature"],
            Self::Summary => &["summary", "summaries"],
            Self::Rounds => &["encrypted", "decrypt", "signature", "thinking"],
            Self::Effort => &["effort", "reasoning", "thinking"],
        };
        words.iter().any(|word| message.contains(word))
    }
}

/// How a service said no.
#[derive(Debug, Clone, Default)]
pub struct Refusal {
    pub status: u16,
    /// The service's own word for it, such as `insufficient_quota`.
    pub kind: String,
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl Refusal {
    /// Read from an error's body, or from an error event in the middle of a stream.
    pub fn read(status: u16, body: &Value) -> Self {
        // Google puts the error of a stream in a list of one.
        let body = body.get(0).unwrap_or(body);
        let error = match body.get("error") {
            Some(error) if !error.is_null() => error,
            _ => body,
        };
        let word = |name: &str| error[name].as_str().unwrap_or_default().to_string();
        let kind = [word("code"), word("type"), word("status")]
            .into_iter()
            .find(|word| !word.is_empty())
            .unwrap_or_default();
        let message = error
            .as_str()
            .map(str::to_string)
            .into_iter()
            .chain([word("message"), word("detail")])
            .find(|text| !text.is_empty())
            .unwrap_or_default();
        // An error in the middle of a stream has its status in words only, if at all.
        let told = || error["code"].as_u64().and_then(|n| u16::try_from(n).ok());
        Self {
            status: if status == 0 {
                told().unwrap_or(0)
            } else {
                status
            },
            kind,
            message,
            retry_after: None,
        }
    }

    /// xAI and Google answer a wrong key with 400 and say so only in words.
    pub fn about_key(&self) -> bool {
        let said = self.message.to_lowercase();
        self.status == 401
            || [
                "incorrect api key provided",
                "api key not valid",
                "valid api key",
            ]
            .iter()
            .any(|words| said.contains(words))
    }

    /// Google answers a country it does not serve with 400.
    fn forbidden(&self) -> bool {
        self.status == 403 || self.message.contains("location is not supported")
    }

    fn about_money(&self) -> bool {
        if self.kind == "RESOURCE_EXHAUSTED" {
            // Google speaks of billing when a free key only has to wait.
            return false;
        }
        let said = format!("{} {}", self.kind, self.message).to_lowercase();
        self.status == 402
            || [
                "insufficient_quota",
                "insufficient balance",
                "credit balance",
                "billing",
            ]
            .iter()
            .any(|words| said.contains(words))
    }

    fn busy(&self) -> bool {
        matches!(self.status, 500 | 502 | 503 | 504 | 529)
            || ["overloaded", "server_error", "api_error"]
                .iter()
                .any(|word| self.kind.contains(word))
    }

    fn limited(&self) -> bool {
        self.status == 429 || self.kind.contains("rate_limit")
    }
}

#[derive(Debug)]
pub enum Failure {
    /// Nobody is waiting for the answer any more.
    Stopped,
    NothingSetUp,
    NotSetUp(Service),
    UnknownModel(String),
    /// It answered, with a list that has nothing to talk to.
    NoModels(Service),
    Refused(Service, Refusal),
    Unreachable(Service, String),
    Silent(Service),
    /// The connection ended before the answer did.
    Broken(Service),
    /// The answer hit its length limit before it said anything usable.
    CutShort(Service),
    /// The model, or its service's safety check, declined to answer.
    Declined(Service),
    Empty(Service),
}

impl Failure {
    pub fn into_tool_error(self, i18n: &I18n) -> ToolError {
        let name = |service: Service| match service.brand() {
            Some(brand) => brand.to_string(),
            None => i18n.t("service.own"),
        };
        let say = |key: &str, service: Service| i18n.ta(key, &[("service", &name(service))]);
        match self {
            Self::Stopped => ToolError::Unavailable(String::new()),
            Self::NothingSetUp => {
                ToolError::not_configured_with("ai_service", i18n.t("error.nothing_set_up"))
            }
            Self::NotSetUp(Service::Own) => {
                ToolError::not_configured_with("own_url", i18n.t("error.no_address"))
            }
            Self::NotSetUp(service) => {
                ToolError::not_configured_with(service.setting(), say("error.no_key", service))
            }
            Self::UnknownModel(model) => {
                ToolError::NotFound(i18n.ta("error.unknown_model", &[("model", &model)]))
            }
            Self::NoModels(service) => ToolError::NotFound(say("error.no_models", service)),
            Self::Unreachable(service, why) => {
                ToolError::Unavailable(with(say("error.unreachable", service), &why))
            }
            Self::Silent(service) => ToolError::Timeout(say("error.silent", service)),
            Self::Broken(service) => ToolError::Unavailable(say("error.broken", service)),
            Self::CutShort(service) => ToolError::Internal(say("error.cut_short", service)),
            Self::Declined(service) => ToolError::Internal(say("error.declined", service)),
            Self::Empty(service) => ToolError::Internal(say("error.empty", service)),
            Self::Refused(service, refusal) => {
                let detail = if refusal.message.is_empty() {
                    format!("HTTP {}", refusal.status)
                } else {
                    refusal.message.clone()
                };
                let told = |key: &str| with(say(key, service), &detail);
                if refusal.about_money() {
                    ToolError::Unauthorized(told("error.money"))
                } else if refusal.about_key() {
                    // OpenAI repeats a part of the key in this message.
                    ToolError::Unauthorized(say("error.key", service))
                } else if refusal.limited() {
                    ToolError::RateLimited {
                        retry_after: refusal.retry_after,
                        message: told("error.limit"),
                    }
                } else if refusal.busy() {
                    ToolError::Unavailable(told("error.busy"))
                } else if refusal.forbidden() {
                    ToolError::Unauthorized(told("error.forbidden"))
                } else if refusal.status == 404 {
                    ToolError::NotFound(told("error.not_found"))
                } else {
                    ToolError::BadArguments(told("error.refused"))
                }
            }
        }
    }
}

/// Our sentence with the service's own words after it.
fn with(sentence: String, detail: &str) -> String {
    let detail: String = detail.trim().chars().take(600).collect();
    if detail.is_empty() {
        sentence
    } else {
        format!("{sentence} ({detail})")
    }
}

impl<'a> Session<'a> {
    /// The body `build` makes, sent. A field the service refuses is left out and the question is
    /// asked again; one that proved unwanted stays out of later requests to this model.
    pub async fn ask(
        &self,
        path: &str,
        headers: HeaderMap,
        build: impl Fn(&HashSet<Knob>) -> Value,
    ) -> Result<Stream<'a>, Failure> {
        let target = format!("{}\n{}", self.base, self.service.id(&self.model));
        let known = self.memory.refused(&target);
        let mut without = known.clone();
        loop {
            let request = self
                .client
                .post(crate::service::url(&self.base, path))
                .headers(headers.clone())
                .json(&build(&without));
            let refusal = match self.send(request).await {
                Ok(response) => {
                    // Lost reasoning is this conversation's trouble, not the model's; Claude
                    // speaks of `thinking` in both cases, so nothing is concluded from it.
                    if self.service != Service::Claude {
                        let refused = without.difference(&known).filter(|k| **k != Knob::Rounds);
                        refused.for_each(|knob| self.memory.refuse(&target, *knob));
                    }
                    return Ok(Stream {
                        service: self.service,
                        response: Some(response),
                        events: Events::default(),
                        ready: VecDeque::new(),
                        chunks: self.chunks,
                    });
                }
                Err(Failure::Refused(_, refusal)) => refusal,
                Err(other) => return Err(other),
            };
            let message = refusal.message.to_lowercase();
            let blamed = Knob::ALL
                .into_iter()
                .find(|knob| !without.contains(knob) && knob.blamed_by(&message));
            match blamed {
                Some(knob) if matches!(refusal.status, 400 | 422) => {
                    without.insert(knob);
                }
                _ => return Err(Failure::Refused(self.service, refusal)),
            }
        }
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> Result<reqwest::Response, Failure> {
        let mut waits = BUSY_WAITS.into_iter();
        loop {
            let Some(attempt) = request.try_clone() else {
                return Err(Failure::Broken(self.service));
            };
            let failure = tokio::select! {
                answer = respond(attempt, self.service, &self.key) => match answer {
                    Ok(response) => return Ok(response),
                    Err(failure) => failure,
                },
                () = self.chunks.closed() => return Err(Failure::Stopped),
            };
            let wait = match &failure {
                Failure::Refused(_, refusal) if refusal.about_money() => None,
                Failure::Refused(_, refusal) if refusal.limited() => {
                    refusal.retry_after.filter(|wait| *wait <= SHORT_LIMIT)
                }
                Failure::Refused(_, refusal) if refusal.busy() => Some(Duration::ZERO),
                _ => None,
            };
            let (Some(asked), Some(pause)) = (wait, waits.next()) else {
                return Err(failure);
            };
            tokio::select! {
                () = tokio::time::sleep(asked.max(pause)) => {}
                () = self.chunks.closed() => return Err(Failure::Stopped),
            }
        }
    }

    pub async fn say(&self, chunk: AiChunk) -> Result<(), Failure> {
        self.chunks.send(chunk).await.map_err(|_| Failure::Stopped)
    }
}

/// The answer to one request, or how it was refused.
pub async fn respond(
    request: reqwest::RequestBuilder,
    service: Service,
    key: &str,
) -> Result<reqwest::Response, Failure> {
    let response = request.send().await.map_err(|e| lost(service, e))?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = response
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok()?.trim().parse::<f64>().ok())
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok());
    let text = response.text().await.unwrap_or_default();
    let mut refusal = match serde_json::from_str::<Value>(&text) {
        Ok(body) => Refusal::read(status.as_u16(), &body),
        Err(_) => Refusal {
            status: status.as_u16(),
            ..Refusal::default()
        },
    };
    // A server may quote the request back, and the person may show the error to somebody. A local
    // server's key is often a word that hides nothing.
    if key.len() >= 8 {
        refusal.message = refusal.message.replace(key, "•••");
    }
    refusal.retry_after = retry_after;
    Err(Failure::Refused(service, refusal))
}

fn lost(service: Service, error: reqwest::Error) -> Failure {
    if error.is_connect() || error.is_builder() {
        // The innermost cause says it plainly: "connection refused", "no such host".
        let mut cause: &dyn std::error::Error = &error;
        while let Some(deeper) = cause.source() {
            cause = deeper;
        }
        Failure::Unreachable(service, cause.to_string())
    } else if error.is_timeout() {
        Failure::Silent(service)
    } else {
        Failure::Broken(service)
    }
}

/// An answer arriving, as the JSON of its events.
pub struct Stream<'a> {
    service: Service,
    response: Option<reqwest::Response>,
    events: Events,
    ready: VecDeque<String>,
    chunks: &'a tokio::sync::mpsc::Sender<AiChunk>,
}

impl Stream<'_> {
    /// The next event; `None` when the service has sent everything.
    pub async fn next(&mut self) -> Result<Option<Value>, Failure> {
        loop {
            while let Some(data) = self.ready.pop_front() {
                if data.trim() == "[DONE]" {
                    self.response = None;
                    self.ready.clear();
                } else if let Ok(event) = serde_json::from_str(&data) {
                    return Ok(Some(event));
                }
            }
            let Some(response) = &mut self.response else {
                return Ok(None);
            };
            let bytes = tokio::select! {
                bytes = response.chunk() => bytes.map_err(|e| lost(self.service, e))?,
                () = self.chunks.closed() => return Err(Failure::Stopped),
            };
            match bytes {
                Some(bytes) => self.ready.extend(self.events.feed(&bytes)),
                None => {
                    self.response = None;
                    self.ready.extend(std::mem::take(&mut self.events).finish());
                }
            }
        }
    }
}

/// An id every service takes back: a conversation may hold calls another service named.
pub fn call_id(id: &str) -> String {
    id.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | '-' => c,
            _ => '_',
        })
        .take(64)
        .collect()
}
