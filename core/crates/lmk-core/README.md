# lmk-core

Pure model-free keyboard logic shared across inference, tooling, and evaluation:

- **`text`**: NFKC/NFC word splitting around caret, words-vs-chunks mode detection, context truncation, and Romanian hints (`ro_hint`).
- **`align`**: spatial tap alignment DP (`Aligner`, `Tap`, `Penalties`) scoring character prefixes and human typing error distributions.
- **`lexicon`**: compressed `<lang>.tsv.gz` lexicon loader, multi-language bigram/character language detection, and autocorrect gate lists (`Language`, `Lexicons`).
- **`predict`**: suggestion ranking, literal inclusion, completion filtering, and language-specific autocorrect rules (`Candidate`, `Autocorrect`, `Prediction`).
- **`params`**: tunable search and autocorrect parameters (`Params`) with per-request override validation.
