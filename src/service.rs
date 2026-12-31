//! The services, and the model ids that say whose a model is.

use crate::settings::Settings;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Service {
    OpenAi,
    Claude,
    Gemini,
    DeepSeek,
    Grok,
    OpenRouter,
    Own,
}

impl Service {
    /// The order the model list keeps, and the order a default is looked for in.
    pub const ALL: [Self; 7] = [
        Self::OpenAi,
        Self::Claude,
        Self::Gemini,
        Self::DeepSeek,
        Self::Grok,
        Self::OpenRouter,
        Self::Own,
    ];

    /// The part of a model id before the slash. Saved in the person's settings: never renamed.
    pub fn prefix(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Claude => "anthropic",
            Self::Gemini => "google",
            Self::DeepSeek => "deepseek",
            Self::Grok => "xai",
            Self::OpenRouter => "openrouter",
            Self::Own => "own",
        }
    }

    /// The service as the person knows it; `None` is their own server, which i18n names.
    pub fn brand(self) -> Option<&'static str> {
        match self {
            Self::OpenAi => Some("ChatGPT"),
            Self::Claude => Some("Claude"),
            Self::Gemini => Some("Gemini"),
            Self::DeepSeek => Some("DeepSeek"),
            Self::Grok => Some("Grok"),
            Self::OpenRouter => Some("OpenRouter"),
            Self::Own => None,
        }
    }

    /// The setting a missing key or address is asked for in.
    pub fn setting(self) -> &'static str {
        match self {
            Self::OpenAi => "openai_key",
            Self::Claude => "claude_key",
            Self::Gemini => "gemini_key",
            Self::DeepSeek => "deepseek_key",
            Self::Grok => "grok_key",
            Self::OpenRouter => "openrouter_key",
            Self::Own => "own_url",
        }
    }

    pub fn id(self, model: &str) -> String {
        format!("{}/{model}", self.prefix())
    }

    /// Whose model this is: by our prefix, or by the name's own family for an id typed by hand.
    pub fn of_model(id: &str) -> Option<(Self, &str)> {
        if let Some((prefix, model)) = id.split_once('/')
            && let Some(service) = Self::ALL.into_iter().find(|s| s.prefix() == prefix)
        {
            return Some((service, model));
        }
        let family = |names: &[&str]| names.iter().any(|name| id.starts_with(name));
        let service = if id.contains('/') {
            return None;
        } else if family(&["gpt-", "chatgpt-", "chat-latest", "o1", "o3", "o4"]) {
            Self::OpenAi
        } else if family(&["claude-"]) {
            Self::Claude
        } else if family(&["gemini-"]) {
            Self::Gemini
        } else if family(&["deepseek-"]) {
            Self::DeepSeek
        } else if family(&["grok-"]) {
            Self::Grok
        } else {
            return None;
        };
        Some((service, id))
    }
}

/// Where each service answers. The tests put a local server here.
#[derive(Clone)]
pub struct Endpoints {
    pub openai: String,
    pub claude: String,
    pub gemini: String,
    pub deepseek: String,
    pub grok: String,
    pub openrouter: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            openai: "https://api.openai.com".into(),
            claude: "https://api.anthropic.com".into(),
            gemini: "https://generativelanguage.googleapis.com/v1beta".into(),
            deepseek: "https://api.deepseek.com".into(),
            grok: "https://api.x.ai".into(),
            openrouter: "https://openrouter.ai/api".into(),
        }
    }
}

impl Endpoints {
    pub fn base(&self, service: Service, settings: &Settings) -> String {
        match service {
            Service::OpenAi => self.openai.clone(),
            Service::Claude => self.claude.clone(),
            Service::Gemini => self.gemini.clone(),
            Service::DeepSeek => self.deepseek.clone(),
            Service::Grok => self.grok.clone(),
            Service::OpenRouter => self.openrouter.clone(),
            Service::Own => own_base(&settings.own_url),
        }
    }
}

/// The person's address without the parts [`url`] adds: people paste a server's root, its `/v1`
/// and the whole address of a request alike, and a local server's often without `http://`.
fn own_base(typed: &str) -> String {
    let mut base = typed.trim().trim_end_matches('/');
    for tail in ["/chat/completions", "/models"] {
        base = base.strip_suffix(tail).unwrap_or(base);
    }
    let base = base.trim_end_matches('/');
    if base.contains("://") || base.is_empty() {
        base.to_string()
    } else {
        format!("http://{base}")
    }
}

/// `path` under `base`, with one `/v1` between them however the base was written. An address that
/// names a version of its own (`…/v4`) keeps it.
pub fn url(base: &str, path: &str) -> String {
    let last = base.rsplit('/').next().unwrap_or("");
    let versioned = last
        .strip_prefix('v')
        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()));
    if versioned {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_id_says_whose_it_is() {
        let of = Service::of_model;
        assert_eq!(of("openai/gpt-6-sol"), Some((Service::OpenAi, "gpt-6-sol")));
        assert_eq!(of("own/qwen/qwen3"), Some((Service::Own, "qwen/qwen3")));
        assert_eq!(
            of("claude-opus-5-6"),
            Some((Service::Claude, "claude-opus-5-6"))
        );
        assert_eq!(of("grok-4.7"), Some((Service::Grok, "grok-4.7")));
        let routed = "openrouter/openai/gpt-6-sol";
        assert_eq!(of(routed), Some((Service::OpenRouter, "openai/gpt-6-sol")));
        assert_eq!(of("qwen/qwen3"), None);
        for service in Service::ALL {
            assert_eq!(of(&service.id("a/b")), Some((service, "a/b")));
        }
    }

    #[test]
    fn an_address_is_read_however_it_was_pasted() {
        let full = |typed: &str| url(&own_base(typed), "chat/completions");
        for typed in [
            "http://localhost:1234",
            "http://localhost:1234/",
            "http://localhost:1234/v1",
            "http://localhost:1234/v1/",
            "http://localhost:1234/v1/chat/completions",
            "localhost:1234/v1",
        ] {
            assert_eq!(
                full(typed),
                "http://localhost:1234/v1/chat/completions",
                "{typed}"
            );
        }
        assert_eq!(
            full("https://openrouter.ai/api/v1"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            full("https://api.example.com/api/paas/v4"),
            "https://api.example.com/api/paas/v4/chat/completions"
        );
    }
}
