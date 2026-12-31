//! What the plugin remembers between two requests of one conversation.
//!
//! Astra's plugin protocol carries text and tool calls, not a model's reasoning. Every
//! service here wants its own back with the results of the tools it led to, so a round is kept here
//! as the service sent it and found again by the ids of its calls. In this process only: after a
//! restart the model reasons anew, which every service accepts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::{Arc, Mutex, PoisonError};

use astra_plugin_sdk::prelude::*;
use serde_json::Value;

use crate::http::Knob;

/// Rounds kept, the oldest going first: far more than one reply has.
const ROUNDS: usize = 400;

#[derive(Default)]
pub struct Memory(Mutex<Inner>);

#[derive(Default)]
struct Inner {
    rounds: HashMap<String, Arc<Vec<Value>>>,
    order: VecDeque<String>,
    refused: HashMap<String, HashSet<Knob>>,
}

/// One round of `model`, named by the calls Astra's history keeps of it. A call that was changed on
/// the way no longer matches: the reasoning that led to another call is not its own.
pub fn round_key(model: &str, calls: &[AiToolCall]) -> String {
    let mut hash = DefaultHasher::new();
    for call in calls {
        (&call.id, &call.name, &call.arguments_json).hash(&mut hash);
    }
    format!("{model}\n{:016x}", hash.finish())
}

impl Memory {
    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn keep(&self, key: String, round: Vec<Value>) {
        let mut inner = self.inner();
        if inner.rounds.insert(key.clone(), Arc::new(round)).is_none() {
            inner.order.push_back(key);
        }
        while inner.order.len() > ROUNDS {
            if let Some(oldest) = inner.order.pop_front() {
                inner.rounds.remove(&oldest);
            }
        }
    }

    pub fn round(&self, key: &str) -> Option<Arc<Vec<Value>>> {
        self.inner().rounds.get(key).cloned()
    }

    /// The fields `target` has refused, so that the next request does not find out again.
    pub fn refused(&self, target: &str) -> HashSet<Knob> {
        self.inner()
            .refused
            .get(target)
            .cloned()
            .unwrap_or_default()
    }

    pub fn refuse(&self, target: &str, knob: Knob) {
        let mut inner = self.inner();
        inner.refused.entry(target.into()).or_default().insert(knob);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_rounds_go_first_and_a_changed_call_is_not_found() {
        let memory = Memory::default();
        for n in 0..=ROUNDS {
            memory.keep(n.to_string(), vec![]);
        }
        assert!(memory.round("0").is_none() && memory.round("1").is_some());

        let call = |arguments: &str| AiToolCall {
            id: "1".into(),
            name: "open".into(),
            arguments_json: arguments.into(),
        };
        assert_ne!(
            round_key("m", &[call("{}")]),
            round_key("m", &[call("{\"a\":1}")])
        );
    }
}
