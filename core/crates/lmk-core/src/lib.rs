#![doc = include_str!("../README.md")]

pub mod align;
pub mod lexicon;
pub mod params;
pub mod predict;
pub mod text;
pub mod unicode;

pub use align::{AlignEntry, Aligner, Penalties, Tap, TapSrc};
pub use lexicon::{HeaderStyle, Language, LanguageCatalog, Lexicons};
pub use params::{Params, ParamsPatch};
pub use predict::{Autocorrect, Candidate, Prediction};
pub use text::Mode;
