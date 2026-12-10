# lmk-kernels

On-device quantized matrix multiplication and activation kernels for `lmk`.

- **Formats**: symmetric group-wise int4 weights (`Q4Matrix`, on-disk `LMQ4`), 8-row packed panels (`PackedQ4`), per-row int8 weights (`Q8Rows`, `PackedQ8`), and dynamic per-(row, group) int8 activations (`QuantActs`).
- **Backends** (`Backend`): `aarch64` NEON + dotprod (`sdot`) and portable scalar fallback, bit-identical to the scalar reference across parity tests.
- **Elementwise ops** (`ops`): RMSNorm, SiLU/SwiGLU, softmax/log-softmax, and fused top-k.
