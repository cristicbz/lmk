# Rust Style & Engineering Conventions

Conventions for all Rust crates in `core/crates/` (`lmk-num`, `lmk-kernels`, `lmk-core`, `lmk-model`, `lmk-search`, `lmk-ime`).

## Error Handling & Invariants

- Never use `.unwrap()` in library or binary production code (`src/`); limit `.unwrap()` to `#[cfg(test)]` items, integration tests (`tests/`), and CLI benchmarks/examples (`examples/`). Prefer `.expect("reason")` only on compile-time invariants or immediately after a structural guard, and propagate fallible operations with `?` and structured error types (`thiserror`, `anyhow`, or `ImeError`).
- Return `Result<T, E>` from I/O, parsing, FFI, model loading, and initialization boundaries instead of panicking.
- Keep `unsafe` confined to `lmk-kernels` and `lmk-model` (NEON/SIMD intrinsics and aligned weight/KV loops) plus explicitly audited OS FFI in `lmk-ime` (`sched_setaffinity`, `malloc_trim`); `lmk-num`, `lmk-core`, and `lmk-search` contain zero `unsafe`. Every `unsafe` block, impl, or extern must carry a `// SAFETY:` comment explaining the exact aliasing, alignment, bounds, and lifetime preconditions upheld by the caller.
- Guard all index calculations into model tensors, vocab tables, and ring buffers against malformed model files or out-of-range inputs before indexing.

## Numeric Conversions & Arithmetic

- Avoid unchecked lossy `as` casts (`clippy::cast_possible_truncation`, `clippy::cast_sign_loss`, `clippy::cast_precision_loss`, `clippy::cast_possible_wrap` are enabled at workspace level).
- Prefer `From`, `TryFrom`, `.cast_signed()` / `.cast_unsigned()`, or `lmk_num::{LossyFrom, SaturatingFrom}` when moving between widths, signedness, or integer/float representations.
- Where bit-level reinterpretation, quantizer scaling, or SIMD lane conversion outside `lmk-num` requires `as`, isolate it in a small helper function with an explicit `#[expect(..., reason = "...")]` explaining the bounds and domain guarantees rather than scattering casts or suppressions across business logic.
- Quantized NEON kernels and portable scalar fallback paths in `lmk-kernels` and `lmk-model` must agree within deterministic tolerance and pass cross-backend parity tests (`aarch64` NEON vs scalar).

## API Design & Data Flow

- Internal crate boundaries (`lmk-search` <-> `lmk-ime`, `lmk-model` <-> `lmk-search`, `lmk-kernels` <-> `lmk-model`) must pass typed Rust structs and enums directly. Never serialize requests or replies to `serde_json::Value` and parse them back inside the same process; reserve JSON serialization strictly for external protocol adapters (`stdio_ime`, diagnostic dumps, fixture loaders).
- Borrow inputs (`&str`, `&[T]`, `Option<&T>`) unless ownership or mutation is required.
- Model multi-variant state explicitly with enums rather than boolean flags or sentinel integers.
- Tighten visibility by default: expose only the UniFFI surface and documented library types at `pub`, use `pub(crate)` for cross-module crate internals, and keep helpers private.

## Module Layout & Ordering

- Keep module trees flat (`mod.rs` + single-level submodules such as `src/session/{mod,actions,events,emoji,dictation}.rs` and `src/worker/{mod,models,dictation,affinity}.rs`); avoid nested multi-directory module trees inside a single crate.
- Order items in each module by descending visibility (`pub` exports first, then `pub(crate)`, then private helpers) and breadth-first: state high-level entrypoints and control flow before low-level parsing or formatting helpers. Keep `use` imports at module/submodule top rather than inside functions, avoid `pub use ...::*;` globs in `src/`, and gate test-only cross-crate exports with `#[cfg(feature = "testing")]` (never `cfg(any(test, feature = "testing"))`).
- Do not duplicate logic across variants (for example keyboard layers, language packs, or audio/model pipelines); factor shared helpers parameterized over the differing data.

## Documentation & Comments

- Every crate has a concise `README.md` linked from `src/lib.rs` via `#![doc = include_str!("../README.md")]`.
- Write concise, accurate doc comments on all `pub` items (`missing_docs = "deny"` at workspace level). Link related types with intra-doc links (`[`Type`]`).
- Do not place doc comments (`///`, `/** */`, or `#[doc = ...]`) on private items; use brief `//` comments only to explain non-obvious invariants, concurrency/cancellation ordering, or math/SIMD choices.
- Never write doc comments that restate the symbol name or explain obvious boilerplate.

## Workspace Lints & Policy

- Requires Rust `1.100.1+` (`edition = "2024"`). All workspace lints live in `core/Cargo.toml` under `[workspace.lints]` (including `[workspace.lints.cargo]` `unused_dependencies = "deny"` and `unused_workspace_dependencies = "deny"`) and apply to every crate via `[lints] workspace = true`.
- `clippy::pedantic` is enabled workspace-wide; per-site `#[allow(...)]` is forbidden. Use clean types/refactorings first, or a narrowly scoped `#[expect(..., reason = "...")]` on an isolated helper only when no cleaner alternative exists.
- Keep `cargo fmt --all -- --check`, `cargo clippy --workspace --lib -- -D warnings`, `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, and `cargo nextest run --workspace` green before every commit.
