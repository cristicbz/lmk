#![doc = include_str!("../README.md")]

pub mod asr;
mod attn;
pub mod container;
pub mod encoder;
pub mod forward;
pub mod kv;
pub mod lm_api;
pub mod mel;
pub mod model;
pub mod profile;
pub mod team;
pub mod tokenizer;
mod tokenizer_tables;
pub mod vocab_map;
pub mod weights;

pub use lm_api::{LanguageModel, Multi, MultiRow};
pub use model::{Qwen3Model, Snapshot};
pub use tokenizer::Tokenizer;
pub use vocab_map::{RemappedModel, RemappedSnapshot, VocabMap, VocabMapError};

/// Returns the active kernel backend identifier.
pub fn backend_name() -> &'static str {
    lmk_kernels::Backend::best().name()
}

/// Cross-crate test hooks exposed only when the `testing` feature is enabled.
#[cfg(feature = "testing")]
pub mod testing {
    pub use crate::forward::Tuning;
    pub use crate::team::{DEFAULT_SPIN, set_spin};
}
