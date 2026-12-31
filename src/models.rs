//! The models each service offers, and what is known about each.
//!
//! The services answer for themselves where they can: Anthropic, xAI and OpenRouter list a model's
//! abilities, Google some of them, OpenAI and DeepSeek only names, so theirs are known here by family. A model newer than this
//! file still works: a field it refuses is left out (see [`crate::http::Knob`]).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use astra_plugin_sdk::prelude::*;
use serde_json::Value;
use tokio::sync::RwLock;
use tracing::warn;

use crate::claude;
use crate::gemini;
use crate::http::{Failure, respond};
use crate::service::{Endpoints, Service, url};
use crate::settings::Settings;

/// Astra waits a few seconds for the list of a plugin that starts.
const LIST_WAIT: Duration = Duration::from_secs(6);

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facts {
    pub images: bool,
    /// 0 = unknown, as in Astra's own hints.
    pub context: u32,
    pub max_output: u32,
    /// The words the service takes for reasoning effort, weakest first. `None` = unknown;
    /// empty = the model does not reason, or its reasoning has no levels.
    pub efforts: Option<Vec<String>>,
    pub thinking: Thinking,
}

/// How reasoning is switched, beside its level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Thinking {
    /// There is no switch: the level is all.
    #[default]
    Level,
    /// `thinking: {type: "disabled"}` turns it off.
    Switch,
    /// Claude before 4.6 and Gemini before 3: a number of tokens instead of a level.
    Budget,
    /// Claude or Gemini that does not reason.
    Never,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub facts: Facts,
}

#[derive(Default)]
pub struct Catalogue(RwLock<HashMap<Service, Arc<Vec<Model>>>>);

impl Catalogue {
    /// Another key may open other models.
    pub async fn forget(&self) {
        self.0.write().await.clear();
    }

    /// The models of the chosen service (of all that are set up, before one is chosen), asked now,
    /// and the model to begin with.
    pub async fn offered(
        &self,
        settings: &Settings,
        client: &reqwest::Client,
        endpoints: &Endpoints,
    ) -> (Vec<AiModelInfo>, String) {
        let chosen = settings.chosen();
        let list = async |service| match chosen {
            Some(chosen) if chosen != service => Arc::default(),
            _ => self.list(service, settings, client, endpoints).await,
        };
        // At once: one unreachable service must not hold the others back.
        let (a, b, c, d, e, f, g) = tokio::join!(
            list(Service::OpenAi),
            list(Service::Claude),
            list(Service::Gemini),
            list(Service::DeepSeek),
            list(Service::Grok),
            list(Service::OpenRouter),
            list(Service::Own),
        );
        let mut infos = Vec::new();
        let mut default = String::new();
        for (service, models) in Service::ALL.into_iter().zip([a, b, c, d, e, f, g]) {
            if default.is_empty()
                && let Some(model) = first_choice(service, &models)
            {
                default = service.id(&model.id);
            }
            infos.extend(models.iter().map(|model| {
                AiModelInfo::new(service.id(&model.id), &model.name).with_hints(hints(&model.facts))
            }));
        }
        (infos, default)
    }

    /// The service and the model a request means.
    pub async fn choose(
        &self,
        asked: &str,
        settings: &Settings,
        client: &reqwest::Client,
        endpoints: &Endpoints,
    ) -> Result<(Service, String), Failure> {
        let mut asked = asked.trim().to_string();
        if asked.is_empty() {
            let service = settings.chosen().or(settings.configured().next());
            let service = service.ok_or(Failure::NothingSetUp)?;
            if !settings.has(service) {
                return Err(Failure::NotSetUp(service));
            }
            asked = self.offered(settings, client, endpoints).await.1;
            if asked.is_empty() {
                // Why there is nothing to choose from: a refused key, a server that is off.
                fetch(service, settings, client, endpoints).await?;
                return Err(Failure::NoModels(service));
            }
        }
        match Service::of_model(&asked) {
            Some((service, model)) if settings.has(service) => Ok((service, model.to_string())),
            Some((service, _)) => Err(Failure::NotSetUp(service)),
            None if settings.has(Service::Own) && !asked.is_empty() => Ok((Service::Own, asked)),
            None => Err(Failure::UnknownModel(asked)),
        }
    }

    pub async fn facts(
        &self,
        service: Service,
        model: &str,
        settings: &Settings,
        client: &reqwest::Client,
        endpoints: &Endpoints,
    ) -> Facts {
        let known = self.0.read().await.get(&service).cloned();
        let models = match known {
            Some(models) => models,
            None => self.list(service, settings, client, endpoints).await,
        };
        models
            .iter()
            .find(|listed| listed.id == model)
            .map(|listed| listed.facts.clone())
            .unwrap_or_else(|| facts(service, model, &Value::Null, settings))
    }

    async fn list(
        &self,
        service: Service,
        settings: &Settings,
        client: &reqwest::Client,
        endpoints: &Endpoints,
    ) -> Arc<Vec<Model>> {
        if !settings.has(service) {
            return Arc::default();
        }
        if service == Service::Own && !settings.own_model.is_empty() {
            let named = settings.own_model.split(',').map(str::trim);
            let models = named.filter(|id| !id.is_empty());
            return Arc::new(models.map(|id| known(service, id, settings)).collect());
        }
        let models = match fetch(service, settings, client, endpoints).await {
            Ok(models) => Arc::new(models),
            Err(Failure::Refused(_, refusal)) if refusal.about_key() || refusal.status == 403 => {
                warn!("{service:?}: no model list, HTTP {}", refusal.status);
                Arc::default()
            }
            // Out of reach for now, not gone: what was listed last, else what is known here.
            Err(failure) => {
                warn!("{service:?}: no model list: {failure:?}");
                let last = self.0.read().await.get(&service).cloned();
                last.unwrap_or_else(|| {
                    let ids = flagships(service).iter();
                    Arc::new(ids.map(|id| known(service, id, settings)).collect())
                })
            }
        };
        // A failure is kept too, or every message would wait for the list first. Astra's own
        // refresh asks again.
        self.0.write().await.insert(service, models.clone());
        models
    }
}

fn known(service: Service, id: &str, settings: &Settings) -> Model {
    Model {
        id: id.to_string(),
        name: name(service, id),
        facts: facts(service, id, &Value::Null, settings),
    }
}

async fn fetch(
    service: Service,
    settings: &Settings,
    client: &reqwest::Client,
    endpoints: &Endpoints,
) -> Result<Vec<Model>, Failure> {
    let asked = tokio::time::timeout(LIST_WAIT, ask(service, settings, client, endpoints));
    asked.await.unwrap_or(Err(Failure::Silent(service)))
}

async fn ask(
    service: Service,
    settings: &Settings,
    client: &reqwest::Client,
    endpoints: &Endpoints,
) -> Result<Vec<Model>, Failure> {
    let base = endpoints.base(service, settings);
    let key = settings.key(service);
    let request = match service {
        Service::Claude => client
            .get(url(&base, "models?limit=1000"))
            .headers(claude::headers(key)),
        Service::Gemini => client
            .get(url(&base, "models?pageSize=1000"))
            .headers(gemini::headers(key)),
        Service::Grok => client.get(url(&base, "language-models")).bearer_auth(key),
        _ if key.is_empty() => client.get(url(&base, "models")),
        _ => client.get(url(&base, "models")).bearer_auth(key),
    };
    let answer: Value = respond(request, service, key)
        .await?
        .json()
        .await
        .map_err(|_| Failure::Broken(service))?;
    let listed = ["data", "models"]
        .iter()
        .find_map(|field| answer[*field].as_array())
        .or(answer.as_array())
        .ok_or(Failure::Broken(service))?;
    Ok(read_list(service, listed, settings))
}

fn read_list(service: Service, listed: &[Value], settings: &Settings) -> Vec<Model> {
    let mut entries: Vec<(&str, &Value)> = listed
        .iter()
        .filter_map(|entry| {
            // Google's have no `id` but a `name`, `models/…`.
            let named = || entry["name"].as_str()?.strip_prefix("models/");
            Some((entry["id"].as_str().or_else(named)?, entry))
        })
        .filter(|(id, entry)| offers_chat(service, id, entry))
        .collect();
    if matches!(service, Service::OpenAi | Service::Grok) {
        // These two list in no order. The newest first, as Anthropic does.
        entries.sort_by_key(|(id, entry)| (-entry["created"].as_i64().unwrap_or(0), *id));
    }
    let ids: Vec<&str> = entries.iter().map(|(id, _)| *id).collect();
    entries
        .iter()
        // A dated copy of a model that is in the list under its own name.
        .filter(|(id, _)| !undated(id).is_some_and(|plain| ids.contains(&plain)))
        .map(|(id, entry)| Model {
            id: id.to_string(),
            name: match service {
                Service::Gemini => entry["displayName"].as_str(),
                Service::OpenRouter => entry["name"].as_str(),
                _ => entry["display_name"].as_str(),
            }
            .map_or_else(|| name(service, id), str::to_string),
            facts: facts(service, id, entry, settings),
        })
        .collect()
}

/// `gpt-6-sol-2026-09-01` → `gpt-6-sol`; `None` for a name without a date.
fn undated(id: &str) -> Option<&str> {
    let (plain, date) = id.split_at_checked(id.len().checked_sub(11)?)?;
    let date = date.strip_prefix('-')?;
    let shape = date.chars().enumerate().all(|(at, c)| match at {
        4 | 7 => c == '-',
        _ => c.is_ascii_digit(),
    });
    shape.then_some(plain)
}

fn offers_chat(service: Service, id: &str, entry: &Value) -> bool {
    let has = |words: &[&str]| words.iter().any(|word| id.contains(word));
    let lists = |list: &Value, word: &str| {
        list.as_array()
            .is_some_and(|words| words.iter().any(|w| w == word))
    };
    match service {
        Service::OpenAi => {
            Service::of_model(id).is_some_and(|(service, _)| service == Service::OpenAi)
                && !has(&[
                    "audio",
                    "computer-use",
                    "cyber",
                    "embedding",
                    "image",
                    "instruct",
                    "live",
                    "moderation",
                    "oss",
                    "realtime",
                    "research",
                    "search",
                    "transcribe",
                    "tts",
                ])
        }
        Service::Grok => !has(&["embedding", "image", "imagine", "video"]),
        Service::Gemini => {
            id.starts_with("gemini-")
                && lists(&entry["supportedGenerationMethods"], "generateContent")
                && !has(&[
                    "audio",
                    "banana",
                    "computer-use",
                    "embedding",
                    "image",
                    "live",
                    "robotics",
                    "transcribe",
                    "translate",
                    "tts",
                ])
        }
        // Hundreds, of everybody: the ones that write text and can use Astra's tools, without the
        // `:batch` copies that answer hours later.
        Service::OpenRouter => {
            let writes = &entry["architecture"]["output_modalities"];
            // Its own `openrouter/auto` chooses among all, and so lists pictures too.
            (*writes == serde_json::json!(["text"])
                || (id.starts_with("openrouter/") && lists(writes, "text")))
                && lists(&entry["supported_parameters"], "tools")
                && !id.ends_with(":batch")
        }
        Service::Own => !has(&["embed", "rerank", "whisper", "tts"]),
        Service::Claude | Service::DeepSeek => true,
    }
}

/// Offered when the service's own list is out of reach, the best to begin with first.
fn flagships(service: Service) -> &'static [&'static str] {
    match service {
        Service::OpenAi => &[
            "gpt-6.2-sol",
            "gpt-6.3-astra",
            "gpt-6.1-terra",
            "gpt-6-luna",
        ],
        Service::Claude => &[
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-haiku-5-5",
            "claude-fable-5-2",
        ],
        Service::Gemini => &["gemini-helium", "gemini-4-neon", "gemini-4-carbon"],
        Service::DeepSeek => &["deepseek-flash", "deepseek-v4-pro"],
        Service::Grok => &["grok-4.7", "grok-4.6", "grok-4.5", "grok-4.3"],
        Service::OpenRouter => &["openrouter/auto", "openrouter/free"],
        Service::Own => &[],
    }
}

fn first_choice(service: Service, models: &[Model]) -> Option<&Model> {
    flagships(service)
        .iter()
        .find_map(|id| models.iter().find(|model| model.id == *id))
        .or(models.first())
}

fn name(service: Service, id: &str) -> String {
    if matches!(service, Service::Own | Service::OpenRouter) {
        return id.to_string();
    }
    if id == "chat-latest" {
        return "ChatGPT".to_string();
    }
    let words: Vec<String> = id
        .split('-')
        .map(|word| match word {
            "gpt" => "GPT".to_string(),
            "chatgpt" => "ChatGPT".to_string(),
            "deepseek" => "DeepSeek".to_string(),
            "o1" | "o3" | "o4" => word.to_string(),
            _ => {
                let mut letters = word.chars();
                letters
                    .next()
                    .map(|first| first.to_uppercase().chain(letters).collect())
                    .unwrap_or_default()
            }
        })
        .collect();
    words.join(" ").replacen("GPT ", "GPT-", 1)
}

/// What is known of `id`: from the service's own `entry` where it says, else by the family.
fn facts(service: Service, id: &str, entry: &Value, settings: &Settings) -> Facts {
    let number = |field: &str| {
        let value = entry[field].as_u64().unwrap_or(0);
        u32::try_from(value).unwrap_or(u32::MAX)
    };
    let reads_images = |list: &Value| {
        list.as_array()
            .map(|kinds| kinds.iter().any(|kind| kind == "image"))
    };
    match service {
        Service::OpenAi => openai(id),
        Service::Claude => claude_facts(id, entry),
        Service::Gemini => Facts {
            images: true,
            context: match number("inputTokenLimit") {
                0 => 1_048_576,
                told => told,
            },
            max_output: match number("outputTokenLimit") {
                0 => 65_536,
                told => told,
            },
            ..gemini_thinking(id, &entry["thinking"])
        },
        Service::OpenRouter => routed(entry, &number),
        Service::DeepSeek => Facts {
            images: id != "deepseek-v4-pro",
            context: 1_048_576,
            max_output: 393_216,
            efforts: words("low high max"),
            thinking: Thinking::Switch,
        },
        Service::Grok => {
            let told = entry["capabilities"]["reasoning_effort"].as_array();
            Facts {
                images: reads_images(&entry["input_modalities"]).unwrap_or(true),
                context: match number("context_length") {
                    0 if id.starts_with("grok-4.3") || id.starts_with("grok-4.20") => 1_000_000,
                    0 if id.starts_with("grok-4.") => 500_000,
                    told => told,
                },
                efforts: match told {
                    Some(told) => Some(ladder(told.iter().filter_map(Value::as_str))),
                    None if id.starts_with("grok-4.20") => words(""),
                    None if id.starts_with("grok-4.3") => words("none low medium high"),
                    None => words("low medium high"),
                },
                ..Facts::default()
            }
        }
        Service::Own => Facts {
            images: settings.own_vision
                || reads_images(&entry["architecture"]["input_modalities"])
                    .or(reads_images(&entry["input_modalities"]))
                    .unwrap_or(false),
            context: ["context_length", "context_window", "max_model_len"]
                .iter()
                .map(|field| number(field))
                .find(|told| *told > 0)
                .unwrap_or(0),
            ..Facts::default()
        },
    }
}

fn gemini_thinking(id: &str, told: &Value) -> Facts {
    let family = |names: &[&str]| names.iter().any(|name| id.starts_with(name));
    let (thinking, levels) = if *told == false || family(&["gemini-1", "gemini-2.0"]) {
        (Thinking::Never, "")
    } else if family(&["gemini-2"]) {
        (Thinking::Budget, "")
    } else if family(&["gemini-helium"]) {
        (Thinking::Level, "minimal low medium high xhigh")
    } else if family(&["gemini-4-neon", "gemini-4-hydrogen"]) {
        (Thinking::Level, "low medium high xhigh")
    } else if family(&["gemini-3-pro"]) {
        (Thinking::Level, "low high")
    } else if family(&["gemini-3-flash", "gemini-3.5", "gemini-3.6"]) || id.contains("3.1-flash") {
        (Thinking::Level, "minimal low medium high")
    } else {
        (Thinking::Level, "low medium high")
    };
    Facts {
        efforts: words(levels),
        thinking,
        ..Facts::default()
    }
}

/// OpenRouter tells the most of all: which levels a model has, and whether it can do without.
fn routed(entry: &Value, number: &dyn Fn(&str) -> u32) -> Facts {
    let reasoning = &entry["reasoning"];
    let can_stop = reasoning.is_object() && reasoning["mandatory"] != true;
    let mut levels: Vec<&str> = match reasoning.get("supported_efforts") {
        Some(Value::Array(told)) => told.iter().filter_map(Value::as_str).collect(),
        // `null`: every word is taken. No field: there are no levels.
        Some(_) => LADDER.to_vec(),
        None => Vec::new(),
    };
    levels.retain(|word| *word != "none");
    let limit = entry["top_provider"]["max_completion_tokens"].as_u64();
    let kinds = entry["architecture"]["input_modalities"].as_array();
    Facts {
        images: kinds.is_some_and(|kinds| kinds.iter().any(|kind| kind == "image")),
        context: number("context_length"),
        max_output: limit.and_then(|n| u32::try_from(n).ok()).unwrap_or(0),
        // A model typed by hand, or a list that did not come: unknown, not "has none".
        efforts: (!entry.is_null()).then(|| ladder(levels.into_iter())),
        thinking: if can_stop {
            Thinking::Switch
        } else {
            Thinking::Level
        },
    }
}

fn openai(id: &str) -> Facts {
    let family = |names: &[&str]| names.iter().any(|name| id.starts_with(name));
    let (context, max_output) = if family(&["gpt-6", "gpt-5.6"]) {
        (1_050_000, 128_000)
    } else if family(&["gpt-5"]) {
        (400_000, 128_000)
    } else if family(&["gpt-4.1"]) {
        (1_000_000, 32_768)
    } else if family(&["gpt-4o", "chatgpt-4o"]) {
        (128_000, 16_384)
    } else if family(&["o1", "o3", "o4"]) {
        (200_000, 100_000)
    } else {
        (0, 0)
    };
    let efforts = if id.contains("chat") || family(&["gpt-3", "gpt-4"]) {
        words("")
    } else if family(&["o1", "o3", "o4"]) {
        words("low medium high")
    } else if id.contains("-pro") {
        words("medium high xhigh")
    } else if family(&["gpt-6", "gpt-5.6"]) && id.contains("-astra") {
        words("low medium high xhigh max")
    } else if family(&["gpt-6", "gpt-5.6"]) {
        words("none low medium high xhigh max")
    } else if family(&["gpt-5.1"]) {
        words("none low medium high")
    } else if family(&["gpt-5."]) {
        words("none low medium high xhigh")
    } else if family(&["gpt-5"]) {
        words("low medium high")
    } else {
        None
    };
    Facts {
        images: !family(&["gpt-3", "o1-mini", "o3-mini"]) && id != "gpt-4",
        context,
        max_output,
        efforts,
        thinking: Thinking::Level,
    }
}

fn claude_facts(id: &str, entry: &Value) -> Facts {
    let can = &entry["capabilities"];
    let is = |name: &str| {
        // The model itself or a dated copy, not `claude-opus-5-6` for `claude-opus-5`.
        id.strip_prefix(name).is_some_and(|rest| {
            rest.is_empty() || rest.strip_prefix('-').is_some_and(|tail| tail.len() >= 8)
        })
    };
    let old = [
        "claude-3",
        "claude-opus-4-1",
        "claude-opus-4-2",
        "claude-sonnet-4-2",
    ];
    let budget = ["claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5"];
    let either = |names: &[&str]| names.iter().any(|name| id.starts_with(name));

    let types = &can["thinking"]["types"];
    let adaptive = types["adaptive"]["supported"].as_bool();
    let thinking = if adaptive.unwrap_or(!either(&old) && !either(&budget)) {
        let switch = [
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-4-6",
            "claude-sonnet-5",
            "claude-haiku-5-5",
        ];
        if switch.into_iter().any(is) {
            Thinking::Switch
        } else {
            Thinking::Level
        }
    } else if types["enabled"]["supported"]
        .as_bool()
        .unwrap_or(!either(&old))
    {
        Thinking::Budget
    } else {
        Thinking::Never
    };
    let told = can["effort"].as_object().map(|levels| {
        let on = levels
            .iter()
            .filter(|(_, level)| level["supported"] == true);
        ladder(on.map(|(word, _)| word.as_str()))
    });
    let short = either(&old) || either(&budget);
    let tokens = |field: &str, usual: u32| {
        let told = entry[field].as_u64().and_then(|n| u32::try_from(n).ok());
        told.filter(|n| *n > 0).unwrap_or(usual)
    };
    Facts {
        images: can["image_input"]["supported"].as_bool().unwrap_or(true),
        context: tokens("max_input_tokens", if short { 200_000 } else { 1_000_000 }),
        max_output: tokens("max_tokens", if short { 32_000 } else { 128_000 }),
        efforts: match thinking {
            // Levels without adaptive thinking would be a second dial beside the budget.
            Thinking::Budget | Thinking::Never => words(""),
            _ => told.or_else(|| words("low medium high max")),
        },
        thinking,
    }
}

/// Effort words, weakest first. `max` and `xhigh` are both here: a model may take either.
const LADDER: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn ladder<'a>(words: impl Iterator<Item = &'a str>) -> Vec<String> {
    let given: Vec<&str> = words.collect();
    let known = LADDER.into_iter().filter(|word| given.contains(word));
    known.map(str::to_string).collect()
}

fn words(list: &str) -> Option<Vec<String>> {
    Some(ladder(list.split_whitespace()))
}

impl Facts {
    /// Whether the person asked for no reasoning and the model has a switch for that.
    pub fn switched_off(&self, asked: &str) -> bool {
        asked == "off" && matches!(self.thinking, Thinking::Switch | Thinking::Budget)
    }

    /// The service's word for the level the person chose; `None` leaves it to the model.
    pub fn effort(&self, asked: &str) -> Option<String> {
        let wanted = match asked {
            "off" => "none",
            "low" | "medium" | "high" | "max" => asked,
            _ => return None,
        };
        let Some(words) = &self.efforts else {
            // Of a server nothing is known about, only the words every one of them shares.
            return match wanted {
                "none" => None,
                "max" => Some("high".to_string()),
                word => Some(word.to_string()),
            };
        };
        let step = |word: &str| LADDER.iter().position(|w| *w == word).unwrap_or(0);
        let wanted = step(wanted);
        // The nearest one the model has, the deeper of two equally near.
        words
            .iter()
            .min_by_key(|word| (step(word).abs_diff(wanted), std::cmp::Reverse(step(word))))
            .cloned()
    }
}

fn hints(facts: &Facts) -> AiModelHints {
    let mut hints = AiModelHints::new();
    if facts.images {
        hints = hints.accepts_images();
    }
    if facts.context > 0 {
        hints = hints.with_context_window(facts.context);
    }
    if facts.max_output > 0 {
        hints = hints.with_max_output_tokens(facts.max_output);
    }
    let mut levels = Vec::new();
    if let Some(words) = &facts.efforts {
        let has = |word: &str| words.iter().any(|w| w == word);
        let off = has("none") || facts.thinking != Thinking::Level || words.is_empty();
        for (level, offered) in [
            (AiReasoningEffort::Off, off),
            (AiReasoningEffort::Low, has("low")),
            (AiReasoningEffort::Medium, has("medium")),
            (AiReasoningEffort::High, has("high")),
            (AiReasoningEffort::Max, has("xhigh") || has("max")),
        ] {
            if offered {
                levels.push(level);
            }
        }
        if facts.thinking == Thinking::Budget {
            levels.extend([
                AiReasoningEffort::Low,
                AiReasoningEffort::Medium,
                AiReasoningEffort::High,
            ]);
        }
    }
    hints.with_reasoning_efforts(&levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn of(service: Service, id: &str) -> Facts {
        facts(service, id, &Value::Null, &Settings::default())
    }

    #[test]
    fn a_level_becomes_a_word_the_model_takes() {
        let word = |service, id, level| of(service, id).effort(level);
        let some = |word: &str| Some(word.to_string());
        assert_eq!(word(Service::OpenAi, "gpt-6.2-sol", "off"), some("none"));
        assert_eq!(word(Service::OpenAi, "gpt-6.3-astra", "off"), some("low"));
        assert_eq!(word(Service::OpenAi, "gpt-5.4", "max"), some("xhigh"));
        assert_eq!(word(Service::OpenAi, "gpt-4o", "high"), None);
        assert_eq!(
            word(Service::DeepSeek, "deepseek-flash", "medium"),
            some("high")
        );
        assert_eq!(word(Service::Grok, "grok-4.5", "max"), some("high"));
        assert_eq!(word(Service::Own, "qwen3", "max"), some("high"));
        assert_eq!(word(Service::Claude, "claude-opus-5-6", "auto"), None);
    }

    #[test]
    fn claude_says_what_it_can_and_its_family_fills_the_gaps() {
        let entry = json!({
            "max_input_tokens": 1_000_000, "max_tokens": 128_000,
            "capabilities": {
                "image_input": {"supported": true},
                "thinking": {"supported": true, "types": {"adaptive": {"supported": true}}},
                "effort": {"supported": true, "low": {"supported": true}, "xhigh": {"supported": false}, "max": {"supported": true}},
            },
        });
        let told = claude_facts("claude-opus-5-6", &entry);
        assert_eq!(told.efforts, words("low max"));
        assert_eq!(told.thinking, Thinking::Level);
        assert_eq!(
            of(Service::Claude, "claude-opus-5").thinking,
            Thinking::Switch
        );
        let haiku = of(Service::Claude, "claude-haiku-4-5-20251001");
        assert_eq!((haiku.thinking, haiku.context), (Thinking::Budget, 200_000));
    }

    #[test]
    fn a_list_keeps_the_models_that_talk() {
        let listed = [
            json!({"id": "gpt-6-sol", "created": 2}),
            json!({"id": "gpt-6-sol-2026-09-01", "created": 2}),
            json!({"id": "gpt-6.2-sol", "created": 3}),
            json!({"id": "o3-mini", "created": 1}),
            json!({"id": "gpt-6-realtime", "created": 4}),
            json!({"id": "text-embedding-3-large", "created": 1}),
        ];
        let models = read_list(Service::OpenAi, &listed, &Settings::default());
        let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["GPT-6.2 Sol", "GPT-6 Sol", "o3 Mini"]);
        assert_eq!(
            first_choice(Service::OpenAi, &models).unwrap().id,
            "gpt-6.2-sol"
        );
        assert_eq!(
            name(Service::DeepSeek, "deepseek-v4-pro"),
            "DeepSeek V4 Pro"
        );
    }
}
