#![doc = include_str!("../README.md")]

pub mod emoji;
pub mod engine;
pub mod fused;
pub mod lexcands;
pub mod lexicon_lm;
pub mod qwen3;
pub mod rank;
pub mod rows;
mod search;
mod tables;
#[cfg(feature = "testing")]
pub mod toy;
pub mod trie;
pub mod util;
pub mod vocab;
pub mod wire;

pub use emoji::{
    EmojiHit, EmojiHitDebug, EmojiKeywordEntry, EmojiLangKeywords, EmojiParams, EmojiParamsPatch, EmojiPhaseTiming,
    EmojiReply, EmojiReplyDebug, EmojiRequest, EmojiTimingInfo,
};
pub use engine::{
    Engine, EngineConfig, EngineError, ExplainCand, ExplainChoice, ExplainLiteral, MergeInfo, PredictAutocorrect,
    PredictExplain, PredictMerge, PredictReply, PredictRequest, PredictTimingInfo, SearchKind, SearchMode,
};
pub use fused::{
    FusedCallsTiming, FusedIndexTiming, FusedKnobs, FusedKnobsPatch, FusedMsTiming, FusedScanTiming, FusedTiming,
    SpaceFixTiming,
};
pub use lexicon_lm::{LexSnapshot, LexiconLm, lexicon_engine};
pub use lmk_model::{LanguageModel, Multi, MultiRow};
pub use rank::{RankReply, RankRequest, RankTimingInfo};
pub use rows::Work;
pub use vocab::{Encoder, Vocab};
