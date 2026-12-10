# lmk-model

On-device Qwen3 text decoder and Qwen3-ASR audio front end:

- **`container`**: LMKM binary weight container parser (`LMQ4` int4 matrices, residual int4 edge layers, int8 tied embeddings, f32 norms).
- **`tokenizer` & `vocab_map`**: exact HF byte-level BPE tokenizer plus vocabulary remapping (`VocabMap`, `RemappedModel`) with `OTHER` token probability mass tracking for distilled 10M tiny models.
- **`Qwen3Model` & `kv`**: quantized forward pass over `lmk-kernels`, multi-thread `team` spin-barrier execution, and f16 immutable prefix/beam KV cache snapshots implementing [`LanguageModel`].
- **Dictation (`mel`, `encoder`, `asr`)**: 128-bin Slaney log-mel STFT feature extractor (16 kHz mono, 0.5 s minimum chunk), `Qwen3ASREncoder` (`audio.lmq4` with `q4x2` conv/transformer layers and windowed attention at 13 tokens/s), `<|audio_pad|>` embedding injection, and streaming greedy [`asr::Stream`] decoding.
