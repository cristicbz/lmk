# Credits

`lmk` is built on data, models, and tools from the projects below. Detailed,
per-file attribution lives in the credits files next to the assets:

* [`shared/lexicon/CREDITS.md`](shared/lexicon/CREDITS.md) — word-frequency lexicons.
* [`shared/emoji/CREDITS.md`](shared/emoji/CREDITS.md) — emoji catalog.
* [`shared/emoji/keywords/CREDITS.md`](shared/emoji/keywords/CREDITS.md) — emoji keywords.
* `NOTICE` — third-party notices reproduced for redistribution.

## Base model

The dictation engine and the tiny predictive models are derived from
**Qwen/Qwen3-ASR-0.6B-hf** by the Qwen team at Alibaba Cloud
(https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf), Apache License 2.0.

The `qwen3-asr-0.6b` package is a quantised conversion of that model
(`tools/lmkconv`); the `tiny-<lang>-10m` packages are online knowledge-distilled
students trained against it (`tools/train-tiny`).

## Lexicons

`shared/lexicon/<code>.tsv.gz` (CC BY-SA 4.0) blend:

* **FrequencyWords** — Hermit Dave, https://github.com/hermitdave/FrequencyWords,
  upstream commit `525f9b560de45753a5ea01069454e72e9aa541c6`; counts over
  **OpenSubtitles 2018** (OPUS, https://opus.nlpl.eu/OpenSubtitles2018.php;
  P. Lison, J. Tiedemann and M. Kouylekov, LREC 2018).
* **Leipzig Corpora Collection** — Universität Leipzig / Sächsische Akademie der
  Wissenschaften zu Leipzig / InfAI, https://wortschatz.uni-leipzig.de/en/download/
  (D. Goldhahn, T. Eckart and U. Quasthoff, LREC 2012), CC BY 4.0. Word lists only;
  no sentences are redistributed.
* **English Wiktionary** via **wiktextract / kaikki.org** — https://en.wiktionary.org/,
  https://kaikki.org/dictionary/ (T. Ylonen, LREC 2022), CC BY-SA 4.0 and GFDL.
  Headwords and senses for validity only.

Exact corpus versions, sha256 pins, blend weights and normalisation rules are listed in
`shared/lexicon/CREDITS.md`.

## Emoji

* **Unicode Emoji 16.0** `emoji-test.txt` — © 2024 Unicode, Inc., Unicode License v3
  (https://www.unicode.org/license.txt).
* **Unicode CLDR 46.1** annotations — © 1991-2024 Unicode, Inc., Unicode License v3
  (https://github.com/unicode-org/cldr, tag `release-46-1`).

## Training, calibration and evaluation corpora

These corpora are downloaded by the offline tooling. The bulk training and calibration
corpora are **not** redistributed in this repository or its model packages; two small
verification artefacts from these sources are included in the `models-v1` release
archives (under their respective upstream licenses below):

* **Tatoeba** — https://tatoeba.org, CC BY 2.0 FR. Calibration documents and held-out
  test sentences (`tools/lmkconv/lmkconv/calib.py`, `tools/train-tiny/tiny/data.py`).
  The `qwen3-asr-0.6b.tar.zst` archive includes tokenized Tatoeba test documents in
  `bpb_docs.json` for quantization parity verification.
* **Leipzig Corpora Collection** sentence corpora — CC BY 4.0, see above.
  Distillation training data (`tools/train-tiny`).
* **OpenSubtitles 2018** sentence corpus (OPUS) — CC BY-SA 4.0. Distillation training
  data (`tools/train-tiny`).
* **FLEURS** — Google, CC BY 4.0. ASR parity references (`tools/lmkconv/lmkconv/asr_ref.py`).
  The `tiny-models.tar.zst` archive includes one English FLEURS test clip
  (`models/test-audio/en_sample.wav`) for end-to-end dictation integration tests.

The held-out evaluation corpora in `eval/corpus/` were written for this project; the
`eval/scripts/check_overlap.py` harness verifies they share no sentence or 6-word shingle
with the training/validation splits above.

## Tooling

* Android Gradle wrapper scripts — Copyright the Gradle authors, Apache License 2.0.
* Rust crate dependencies and AndroidX/Jetpack/Compose libraries — see `core/Cargo.lock`
  and `android/gradle/libs.versions.toml` for the pinned versions and their upstream
  licenses.
