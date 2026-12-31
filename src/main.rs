//! ChatGPT, Claude, Gemini, DeepSeek, Grok, OpenRouter and any OpenAI-compatible server as one AI
//! provider of Astra.
//!
//! Astra shows a plugin as ONE provider, so the services share its model list and a model's id
//! says whose it is (`openai/gpt-6-sol`, see [`service`]). Each service is spoken to in the API
//! it documents: [`responses`] for OpenAI and xAI, [`claude`] for Anthropic, [`gemini`] for Google,
//! [`chat`] for DeepSeek, OpenRouter and a server the person names. [`turns`] is the conversation
//! as all four read it.

mod chat;
mod claude;
mod gemini;
mod http;
mod memory;
mod models;
mod responses;
mod service;
mod settings;
mod sse;
mod turns;

use std::sync::Arc;

use astra_plugin_sdk::prelude::*;
use tokio::sync::{RwLock, mpsc};

use http::{Failure, Session};
use memory::Memory;
use models::Catalogue;
use service::{Endpoints, Service};
use settings::Settings;

struct OtherAi {
    endpoints: Endpoints,
    settings: RwLock<Arc<Settings>>,
    client: reqwest::Client,
    catalogue: Catalogue,
    memory: Memory,
}

impl Default for OtherAi {
    fn default() -> Self {
        Self::at(Endpoints::default())
    }
}

impl OtherAi {
    fn at(endpoints: Endpoints) -> Self {
        Self {
            endpoints,
            settings: RwLock::default(),
            client: http::client(),
            catalogue: Catalogue::default(),
            memory: Memory::default(),
        }
    }

    async fn answer(&self, req: &AiRequest, chunks: &mpsc::Sender<AiChunk>) -> Result<(), Failure> {
        let settings = self.settings.read().await.clone();
        let (service, model) = self
            .catalogue
            .choose(&req.model, &settings, &self.client, &self.endpoints)
            .await?;
        let facts = self
            .catalogue
            .facts(service, &model, &settings, &self.client, &self.endpoints)
            .await;
        let session = Session {
            client: &self.client,
            service,
            base: self.endpoints.base(service, &settings),
            key: settings.key(service).to_string(),
            model,
            facts,
            req,
            memory: &self.memory,
            chunks,
        };
        match service {
            Service::OpenAi | Service::Grok => responses::answer(&session).await,
            Service::Claude => claude::answer(&session).await,
            Service::Gemini => gemini::answer(&session).await,
            Service::DeepSeek | Service::OpenRouter | Service::Own => chat::answer(&session).await,
        }
    }
}

#[astra::plugin]
impl OtherAi {
    #[hook]
    async fn on_config(&self, _ctx: &PluginContext, new: Settings) {
        *self.settings.write().await = Arc::new(new.trimmed());
        self.catalogue.forget().await;
    }

    #[hook]
    async fn ai_models(&self) -> (Vec<AiModelInfo>, String) {
        let settings = self.settings.read().await.clone();
        self.catalogue
            .offered(&settings, &self.client, &self.endpoints)
            .await
    }

    #[hook]
    async fn ai_complete(
        &self,
        ctx: &PluginContext,
        req: AiRequest,
        chunks: mpsc::Sender<AiChunk>,
    ) -> anyhow::Result<()> {
        match self.answer(&req, &chunks).await {
            Ok(()) => Ok(()),
            // The person pressed Stop: nobody is left to read an error.
            Err(Failure::Stopped) => Ok(()),
            Err(failure) => Err(failure.into_tool_error(ctx.i18n()).into()),
        }
    }

    /// `max_tokens == 0` is never sent on: each dialect leaves the limit to the service then, or
    /// gives the model's own (Claude requires a number).
    #[hook]
    fn ai_max_tokens_zero_is_default(&self) -> bool {
        true
    }
}

astra::main!(OtherAi::default());

#[cfg(test)]
mod tests;
