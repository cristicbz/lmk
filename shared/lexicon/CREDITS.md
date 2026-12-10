# Lexicon credits

The files `<code>.tsv.gz` in this directory are licensed **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/). They are adapted from the sources below:
the blended languages (`en`, `fr`, `de`, `es`, `it`, `pt`, `ro`, `pl`)
combine all three, the others use FrequencyWords only.

## FrequencyWords (every language)

**FrequencyWords** by Hermit Dave: https://github.com/hermitdave/FrequencyWords

* Upstream commit: `525f9b560de45753a5ea01069454e72e9aa541c6`
  (https://github.com/hermitdave/FrequencyWords/tree/525f9b560de45753a5ea01069454e72e9aa541c6)
* Underlying corpus: OpenSubtitles 2018 (OPUS, https://opus.nlpl.eu/OpenSubtitles2018.php;
  P. Lison, J. Tiedemann and M. Kouylekov, "OpenSubtitles2018: Statistical Rescoring of
  Sentence Alignments in Large, Noisy Parallel Corpora", LREC 2018), subtitles from
  http://www.opensubtitles.org/.
* License: upstream content is licensed **CC BY-SA 4.0**; upstream code is MIT.

| code | upstream file | git blob at the commit |
|------|---------------|------------------------|
| `en` | `content/2018/en/en_full.txt` | `05ccf20cd2e3789ddb849b14f0374aa089d90cc5` |
| `fr` | `content/2018/fr/fr_full.txt` | `285512f0bd3a407d66f6eb9aa667cc02e4bddbda` |
| `de` | `content/2018/de/de_full.txt` | `3cf3e8dab323da161e41d7c13869c839d52e66e8` |
| `es` | `content/2018/es/es_full.txt` | `e0cdaef0ed4ea0e221020712635ec06f4a66896d` |
| `it` | `content/2018/it/it_full.txt` | `51e907a007f20df41048c820bad73e95c44895ca` |
| `pt` | `content/2018/pt/pt_full.txt` | `f3b8f1a4eb85c4b3a88afdb70847471903bbb25c` |
| `ro` | `content/2018/ro/ro_full.txt` | `b25268ef8577e05126d560b1c0f56e7dcbc23656` |
| `pl` | `content/2018/pl/pl_full.txt` | `a4a587c151c789d9f3a0a90e9e5dc4d911d0b1e5` |
| `nl` | `content/2018/nl/nl_full.txt` | `4c07a1d6b15a41d71d2e3932d0bcb776e94c664f` |
| `sv` | `content/2018/sv/sv_full.txt` | `d0a7293acc9755077a1c119ef8c5ba65779fb6a7` |
| `da` | `content/2018/da/da_full.txt` | `a45859616bca27e3478469636d66a2cd374ec829` |
| `no` | `content/2018/no/no_full.txt` | `38edae3328e79c09fe7698203e5abb901557076c` |
| `fi` | `content/2018/fi/fi_full.txt` | `dc8b2d98290bc9949ab961fd4014be7cc2348db7` |
| `cs` | `content/2018/cs/cs_full.txt` | `ec8a1ec2aa6d5562624e7c063da169a1aeaea537` |
| `sk` | `content/2018/sk/sk_full.txt` | `8e696190b54042dd91ffcee5ab71006c9da52c1d` |
| `hu` | `content/2018/hu/hu_full.txt` | `cb1d886265f87324314431a4deddf632ef6dbcd5` |
| `tr` | `content/2018/tr/tr_full.txt` | `a57a6d386ac8cafcd39eca82968877ad222ceac1` |
| `hr` | `content/2018/hr/hr_full.txt` | `ca5c819a451dbee96b09e9346d5f9a7c74e7f8f9` |
| `sl` | `content/2018/sl/sl_full.txt` | `7462fa798c4a6c4112f7200b07f82bb2226cfc02` |
| `et` | `content/2018/et/et_full.txt` | `defc33918ffaf5dbaa7e6b6afdcfec0e4c4f194c` |
| `lt` | `content/2018/lt/lt_full.txt` | `989b2836e6f3c2e1cc8f33d16849c52ca96d580d` |
| `ca` | `content/2018/ca/ca_full.txt` | `6419d64af81a7f0fc4e87f914ddb13e3228c680d` |

Mapping notes: every code maps to the upstream directory of the same name. `no` is
upstream's single Norwegian list; `pt` is European Portuguese (`pt_br` is not used).

## Leipzig Corpora Collection (blended languages)

Word lists (`<corpus>-words.txt`) of the Leipzig Corpora Collection, Universität Leipzig /
Sächsische Akademie der Wissenschaften zu Leipzig / InfAI (https://wortschatz.uni-leipzig.de/en/download/;
D. Goldhahn, T. Eckart and U. Quasthoff, "Building Large Monolingual Dictionaries at the Leipzig
Corpora Collection: From 100 to 200 Languages", LREC 2012). License: **CC BY 4.0**
(https://creativecommons.org/licenses/by/4.0/; the download terms: "The text corpora offered
for download are made available under the Creative Commons licence CC BY"). Only word counts
are used; no sentences are redistributed.

| code | corpus | sha256 of `<corpus>.tar.gz` | bytes |
|------|--------|-----------------------------|-------|
| `en` | `eng_news_2025_1M` | `7cad9136013d27b6230841558d19c5ab39b18c502dce8ccd3a821fdf74b4081b` | 291,283,406 |
| `en` | `eng_wikipedia_2016_1M` | `42cc4e689b93a320151fa4378572db9d6c5a5eee6e13c966fdefe77954d6596d` | 267,337,192 |
| `fr` | `fra_news_2024_1M` | `907eed297ab7b5fbe0ea87105084899158f660890e87f121b2a24eb9853a6467` | 254,354,448 |
| `fr` | `fra_wikipedia_2021_1M` | `73eadebaa2fe3600ebf4e41bac5241e821d7baa4c9906afc11969fb6c8aaec86` | 214,657,396 |
| `de` | `deu_news_2025_1M` | `2c55dbe53158bb06c323bfa30407972c219c70a643bbad50cc6b08221fa34e7a` | 226,204,187 |
| `de` | `deu_wikipedia_2021_1M` | `d5eb95fe71010a88d69ba408a4016f67a3a219e1a63cade652593abf33010aba` | 206,734,187 |
| `es` | `spa_news_2024_1M` | `4666b54caad54cd46cdfea80e7cb727663b220c2ead871b4ccf6285df0599090` | 291,477,587 |
| `es` | `spa_wikipedia_2021_1M` | `d4fc33f8cb079a3a2dc9edaec8cdd062b9fba5a36f7fa5af9488a945a8f629c8` | 251,365,865 |
| `it` | `ita_news_2024_1M` | `90ed9f839c50de9a58a7f1772516891d6721c92f4b863560bd26a480d7717e30` | 261,325,052 |
| `it` | `ita_wikipedia_2021_1M` | `e934b9ad62a4d79a9d48e3d903b5c32d8d279ac8f67938acc17aadb0782c2104` | 245,050,120 |
| `pt` | `por-pt_web_2015_1M` | `362960b9176f6a1185aa86d5ee642b3e644c05df5181c810754be50af70d504a` | 265,546,940 |
| `pt` | `por_wikipedia_2021_1M` | `9668811a0aa0bf5ec64be1156687d33534c437b8e6633c97606e21d076d89bdf` | 233,846,434 |
| `ro` | `ron_news_2024_1M` | `1d1b5ddeecc00d60f573750655ed9befb52ef44fcda58095d02f4dd1ead452d2` | 256,146,022 |
| `ro` | `ron_news_2022_1M` | `17f9fda1b39152bdd637a76485a0065844b5c2f30c22b6358d046e70e2265fe6` | 253,417,065 |
| `ro` | `ron_wikipedia_2021_1M` | `b8a882387128848a3c1273cd1dd3ba644780298686abcab5d8f425a6b82755ea` | 235,481,954 |
| `pl` | `pol_news_2024_1M` | `60f79d00b23afbeb48e9350937cb9c748b73d9a9ff6e7a06ea5197adca58762d` | 196,823,241 |
| `pl` | `pol_wikipedia_2021_1M` | `2dc5ece8c6eb6257ca9a6f591dc4aac7b6945d1d7054c35ff0330bd1da8ae92d` | 193,837,371 |

## Wiktionary via kaikki.org (blended languages)

Word validity only (no frequencies): the English Wiktionary (https://en.wiktionary.org/,
by the Wiktionary contributors) as extracted by wiktextract / kaikki.org (T. Ylonen, "Wiktextract:
Wiktionary as Machine-Readable Structured Data", LREC 2022; https://kaikki.org/dictionary/).
License: **CC BY-SA 4.0** (and GFDL).

| code | kaikki.org language | sha256 of the `.jsonl.gz` | bytes | downloaded |
|------|---------------------|---------------------------|-------|------------|
| `en` | English | `4d03b6cba283744756c57ff661c2c6cbfe34fcf8ff513a966576cf7d97e91a99` | 534,186,395 | 2026-12-07 |
| `fr` | French | `224fce45865bad43c4f43f11d0f6fc84e044ffda8407c549609639cfc7d38cc7` | 59,206,544 | 2026-12-07 |
| `de` | German | `e16ea346863a1d0bc9e0533f83015b3847ec8b0a065ad2620b76a19bb005b520` | 99,294,210 | 2026-12-07 |
| `es` | Spanish | `b25cd18584e510c516e4c9afac42a87e5acfd6bc1a13ea96a94057899521a427` | 102,536,460 | 2026-12-07 |
| `it` | Italian | `edfb787898b80c6ed20db5601741c8d42ad6f59c1c618e396ab34c702a448b63` | 76,647,674 | 2026-12-07 |
| `pt` | Portuguese | `0db87ddd508032c4e986fe818826801c9b167b2ee4f8315763166f0fa4014480` | 60,132,567 | 2026-12-07 |
| `ro` | Romanian | `820a084160beef8856a268ebdc9488ba2a7f2c1aa62d18fb9484a006f0c0b652` | 39,931,394 | 2026-12-07 |
| `pl` | Polish | `c620e7fc1fe4287720cbb72939e5fa0e4cd95797c1719a5c480b16de5d959bd0` | 89,394,855 | 2026-12-07 |

## Transformation (tools/build_lexicon.py)

Common normalisation (every source):

1. Unicode NFC; lowercase (`İ` becomes `i`; Turkish `I` would become `ı`).
2. Romanian only: legacy cedilla `ş ţ Ş Ţ` become comma-below `ș ț Ș Ț`.
3. Keep only words made of letters/marks (Unicode categories L*, M*) plus internal
   apostrophes (`'`, `’`) and hyphens (`-`) that have a letter on both sides. Entries
   with digits, other symbols, or leading/trailing apostrophes or hyphens are dropped
   (for example English `'s`, French `l'`). Merge entries that became identical.

FrequencyWords-only languages: drop counts below `min_count` = the larger of 3 and
0.02 per million of the language's normalised word count; sort by count descending, then
by word; keep the 300,000 most frequent.

Blended languages:

1. Frequency per million words in the subtitles (FrequencyWords) and in the pooled Leipzig
   corpora (apostrophe words split into their parts, as FrequencyWords does: didn't = didn + t).
2. Romanian: a diacritic-free subtitle word (dupa, esti) that is no Wiktionary word and has less
   than 0.1 of its diacritics-folded group in `ron_wikipedia_2021_1M` keeps that share
   of the group's subtitle mass; the rest goes to the other spellings (după, ești).
3. Blend: 0.85 x subtitles + 0.15 x edited text.
4. Validity: a word is kept when the Leipzig corpora have it at least 2 times,
   or Wiktionary has it (a headword with a sense that is not a misspelling, nonstandard, obsolete
   or alternative spelling, or an inflected form of one; proper names excluded), or it is a
   part of such an apostrophe word, a closed compound of two valid words (de), a Romanian
   vocative of a valid word, or a hyphenated word of valid parts that is not a stutter
   (i-i-i, y-you). This drops subtitle artefacts (glued pairs such as thisis, OCR errors such
   as lhr for Ihr, sound tags, stutters, character names) and most misspellings.
5. Keep words of at least 0.02 per million in the Latin script (one-letter words only when
   the subtitles have them); sort by frequency descending, then by word; keep the
   300,000 most frequent. Counts are per million x 1000 (integers).

Every file: `word<TAB>count` lines, UTF-8, gzip with mtime 0 (byte-reproducible).

`manifest.json` lists, per code, the FrequencyWords `source_file`, the `min_count` used, the
number of `entries`, their `total_count`, the `sha256` of the `.tsv.gz` file and, for blended
languages, `blend` (the Leipzig corpora, the Wiktionary extract, the subtitle weight).
