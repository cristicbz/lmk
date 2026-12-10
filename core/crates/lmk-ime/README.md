# lmk-ime

Event-driven Rust IME session and background inference engine targeting Android via typed UniFFI bindings (`API.md`).

- **`ImeSession`** (`session/`): foreground editor buffer synchronization, synchronous tap/space/backspace/pick/glide actions, suggestion strip arrangement, Touch Model v2, late autocorrect pinning, emoji panel state, and dictation audio framing.
- **`worker/`**: dedicated `lmk-engine` worker thread managing `ModelSource` streaming loads, `TinyFamily` lazy language-slot swapping, big+mid CPU affinity, two-level prediction cancellation, emoji/rank dispatch, and Qwen3-ASR decoding.
- **`protocol`**: typed `uniffi::{Record, Enum, Error}` FFI surface (`ImeAction`, `ActionOutcome`, `ImeEvent`, `EditOp`, `EditorFlags`) eliminating wire JSON across the JNI boundary.
- **`harness`**: Rust integration-test and benchmark entrypoints (`stdio_ime`, `ime_bench`), with test-only helpers gated behind `testing`.
