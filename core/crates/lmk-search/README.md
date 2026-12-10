# lmk-search

Typed prediction, autocorrect, glide ranking, and emoji search engine over [`LanguageModel`]:

- **Search (`fused`, `search`, `lexcands`, `trie`)**: fused first-token search combining lexicon path tries, spatial tap DP, lazy frontier evaluation, space-bar split/merge checks, and exact `+S` autocorrect rescoring, plus full beam search fallback.
- **Glide (`rank`)**: batched token-trie scoring for glide-typing candidates with unigram fallback for vocabulary-remapped `OTHER` tokens.
- **Emoji (`emoji`)**: accent/tap-tolerant keyword search fused with in-context LM scoring and template-based association fallback.
- **Typed & Wire API (`engine`, `wire`)**: typed [`Engine::predict`], [`Engine::rank`], and [`Engine::emoji`] entrypoints alongside JSON wire adapters ([`wire`]) used by parity tests and stdio evaluation harnesses.
