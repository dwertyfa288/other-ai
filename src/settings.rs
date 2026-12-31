//! What the person fills in under this provider on Astra's AI page.

use astra_plugin_sdk::prelude::*;

use crate::service::Service;

/// The person's own server in the list of services, as `plugin.toml` spells it.
pub const OWN: &str = "Own AI / Свой ИИ";

#[astra::config]
#[derive(Clone, Default, PartialEq)]
pub struct Settings {
    /// The service on screen, as `plugin.toml` spells it; empty until one is chosen.
    pub ai_service: String,
    pub openai_key: String,
    pub claude_key: String,
    pub gemini_key: String,
    pub deepseek_key: String,
    pub grok_key: String,
    pub openrouter_key: String,
    pub own_url: String,
    pub own_url_key: String,
    pub own_model: String,
    pub own_vision: bool,
}

impl Settings {
    /// A key is pasted, and a pasted key often brings a space or a line break with it.
    pub fn trimmed(mut self) -> Self {
        for field in [
            &mut self.openai_key,
            &mut self.claude_key,
            &mut self.gemini_key,
            &mut self.deepseek_key,
            &mut self.grok_key,
            &mut self.openrouter_key,
            &mut self.own_url,
            &mut self.own_url_key,
            &mut self.own_model,
        ] {
            *field = field.trim().to_string();
        }
        self
    }

    /// The service whose models are listed; `None` = every one that is set up.
    pub fn chosen(&self) -> Option<Service> {
        let named = |service: &Service| service.brand().unwrap_or(OWN) == self.ai_service;
        Service::ALL.into_iter().find(named)
    }

    pub fn key(&self, service: Service) -> &str {
        match service {
            Service::OpenAi => &self.openai_key,
            Service::Claude => &self.claude_key,
            Service::Gemini => &self.gemini_key,
            Service::DeepSeek => &self.deepseek_key,
            Service::Grok => &self.grok_key,
            Service::OpenRouter => &self.openrouter_key,
            Service::Own => &self.own_url_key,
        }
    }

    /// Set up well enough to be asked. The person's own server may want no key.
    pub fn has(&self, service: Service) -> bool {
        match service {
            Service::Own => !self.own_url.is_empty(),
            _ => !self.key(service).is_empty(),
        }
    }

    pub fn configured(&self) -> impl Iterator<Item = Service> + '_ {
        Service::ALL
            .into_iter()
            .filter(|service| self.has(*service))
    }
}
