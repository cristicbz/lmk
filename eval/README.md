# lmk eval

Typing-simulation harness for `lmk`. It drives any backend exposing `POST /api/predict`
and `POST /api/rank`, typically `stdio_ime` wrapped by `scripts/stdio_engine_http.py`.

```sh
uv run pytest                                    # unit tests (tap simulator, segmentation, overlap, Wilson CIs, glide)
uv run python scripts/check_overlap.py           # verify 0 exact / normalized / 6-word shingle overlap vs training/val
uv run python mock_server.py &                   # toy server on :8767 (no model)
uv run lmk-eval --server http://localhost:8767 --limit 3
uv run lmk-eval --limit 3 --params '{"autocorrect_margin": 2.0}'
uv run lmk-eval --limit 3 --metrics noisy,completion --sweep autocorrect_margin=1.5,2.5,3.5 --sweep accent_penalty=-1,-2
uv run lmk-eval --langs en,ro,en_ro --metrics next_word,noisy,glide --glide-styles careful,sloppy
uv run lmk-eval --compare results/A.json results/B.json   # add --all to also list unchanged metrics
```

Flags: `--langs en,fr,...,zh` (also `en_ro` for bilingual EN/RO code-switching),
`--metrics next_word,completion,noisy,chunks,spacing,glide`,
`--noise sloppy,normal` (noisy metric; also `careful`, and `clean`: every press at its key's
centre, so any correction is a false one), `--completion-noise normal`,
`--glide-styles sloppy` (`careful,sloppy`), `--limit N`
(sentences per language), `--seed`, `--p-longpress 0.5`, `--debug`, `--out`.

## Running against the Android IME core (`scripts/stdio_engine_http.py`)

`scripts/stdio_engine_http.py` wraps `stdio_ime` (`EngineWorker` + `LanguageRouter` +
`TinyFamilyModel` / `Qwen3` / `lexicon`) over HTTP (`/api/health`, `/api/languages`,
`/api/predict`, `/api/rank`, `/api/emoji`):

```sh
cd ../core
cargo build --release -p lmk-ime --example stdio_ime

# Multi-language tiny family with hysteresis routing, 0.6B package, or lexicon-only:
python3 ../eval/scripts/stdio_engine_http.py 8922 target/release/examples/stdio_ime tiny-family:../models ../shared 4
python3 ../eval/scripts/stdio_engine_http.py 8923 target/release/examples/stdio_ime qwen3:../models/qwen3-asr-0.6b ../shared 4
python3 ../eval/scripts/stdio_engine_http.py 8924 target/release/examples/stdio_ime lexicon ../shared 4
```

Device-engine eval flags:

* `--keystrokes`: the noisy metric sends every prefix of a word's taps first, one request per
  keystroke like the IME, and decides on the last one. Without it a word's taps arrive in
  one request and the engine's per-keystroke lazy rows never accumulate.
* `--client-ac`: the IME autocorrect policy: a correction that only completes the literal is
  not applied automatically on space.
* `--explain D`: each word's last request carries `explain`: the reply lists the decision's
  literal and candidates with margins, required margins, rules and gates; with `D > 1` the
  best D suggestions are rescored exactly, so the decision knobs can be swept offline:

  ```sh
  uv run python -m lmk_eval.acreplay results/X.json --arms '[{"label": "now", "params": {}},
      {"label": "oov -1", "params": {"oov_margin": -1}}]' --miss
  ```

  (`core/crates/lmk-core/examples/ac_replay.rs`, built with `cargo build --release -p lmk-core
  --example ac_replay`, re-runs `predict::autocorrect`; the first arm is checked against the
  recorded decisions). `--miss` classifies every typo left uncorrected and every false
  correction.

Every run writes `results/<timestamp>.json` (meta, per-setting summary including 95% Wilson
confidence intervals `*_ci95` and sample sizes `n`, every raw case with its full response and
params, per-request latency log) and prints a markdown summary with compact `val ± hw` intervals
(or a sweep table).

## Tap model

Key centres come from `../shared/layout.json` (rows of 10 units, row height
1.35 units). A press is the target key centre plus isotropic Gaussian noise
(`careful` 0.30, `normal` 0.40, `sloppy` 0.55 key widths). The tap uses an
isotropic Gaussian per char key of the letters layer (sigma 0.42 key widths for
touch, y sigma scaled by keyHeight/keyWidth), keeps p >= 0.01 (at most 8),
renormalises, natural logs, sorted. Randomness is keyed on
`(seed, lang, sentence, word, noise)`, so runs are reproducible and `--limit`
does not change the taps of the words it keeps; `completion` and `noisy normal`
use the same taps for a word.

## Metrics & Wilson 95% CIs

All proportion metrics report two-sided 95% Wilson score intervals (`*_ci95: [lo, hi]` in JSON,
printed as `val ± hw` in markdown alongside sample size `n`):

* `next_word`: at each word start (context = sentence prefix, no taps):
  top-1 / top-3 exact-match accuracy (`top1_ci95`, `top3_ci95`).
* `completion`: type with `normal` noise; after each tap, if the target is
  among the suggestions it is picked (1 keystroke); a fully typed word is
  committed with space (`autocorrect.text` if non-null, else the literal).
  KSR = 1 − keystrokes / (len(word) + 1), aggregated over all chars (`ksr`) and
  per-word (`ksr_mean`); `compl acc` = final word correct (`final_acc_ci95`);
  `picked` (`picked_ci95`); `space acc` = accuracy of the words committed with space (`space_acc_ci95`).
* `noisy`: type the whole word, then space. literal / final accuracy, rescued
  (literal wrong → final right), broken (literal right → final wrong), how
  often autocorrect fired, whether the word was in the top 3 (with `*_ci95`).
* `glide` (only with `--metrics glide`; `--glide-styles careful,sloppy`):
  synthesizes deterministic swipe trajectories, decodes geometric top-32 candidates
  against `shared/lexicon/<lang>.tsv.gz` (or the union of constituent lexicons for
  compound codes like `en_ro`), calls `POST /api/rank`, and rescores with
  `DEFAULT_GLIDE` weights (`w_lm=0.75, w_prior_lm=0.2, w_accent=0.5,
  cap_penalty=1.5`). Reports `geo_top1`, `geo_top3`, `lm_top1`, `lm_top3`, `lm_rescued`,
  `lm_broken`, `n`, and 95% Wilson CIs.
* `chunks` (zh): at each position inside CJK text, hit if a suggestion
  (`lead + text`) is a prefix of the remaining text (top 1 / top 3).
* `spacing` (only with `--metrics spacing`): whole sentences typed press by press, spaces
  included, so a letter can land on the space bar (MERGE: "a out") and a space on c v b n m
  or be omitted (SPLIT: "thisnis", "thisis"). Supports `--spacing-gens iso,thumbs` and
  `--spacing-modes current,oracle,v2,fix` (`--params '{"fused_merge": 1, "fused_split": 1}'`).
* latency: client round trip and `timing.total_ms` p50/p95/max, cache hit rate.

## Held-out corpora & zero-overlap verification

Corpora live in `corpus/<lang>.txt` (one NFC sentence per line, `#` comments);
each sentence is evaluated on its own (context starts at the sentence start):

* **Expanded everyday corpora** (140 sentences each): `en`, `es`, `fr`, `de`, `pt`, `it`, `ro`
  (plus baseline `nl`, `pl`, `zh`).
* **Mixed-language bilingual corpus** (90 sentences): `en_ro` (natural English + Romanian
  code-switching and alternating clauses; with `--languages own`, `Client.languages_for("en_ro")`
  automatically sends `languages: ["en", "ro"]`).
* **Automated zero-overlap check**: `uv run python scripts/check_overlap.py` scans all 8
  held-out corpora (`en, es, fr, de, pt, it, ro, en_ro`) against training/validation splits,
  verifying **0 internal duplicates, 0 exact matches, 0 normalized matches, and 0 6-word
  normalized shingle overlaps**.
