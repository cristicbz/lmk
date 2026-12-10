# Emoji keyword credits

The files `<code>.json` in this directory are derived from Unicode data:

* **CLDR 46.1** (Unicode Common Locale Data
  Repository), the release for Unicode / Emoji 16.0: `common/annotations/<locale>.xml`
  and `common/annotationsDerived/<locale>.xml` for the locales `en`, `fr`, `de`, `es`, `it`, `pt`, `ro`, `pl`, `nl`, `sv`, `da`, `no`, `fi`, `cs`, `sk`, `hu`, `tr`, `hr`, `sl`, `et`, `lt`, `ca`, `zh`.
  Tag `release-46-1`, commit `a9b86e3c64a4e8104a47cfcf80095f030c73ebfe` (https://github.com/unicode-org/cldr/tree/a9b86e3c64a4e8104a47cfcf80095f030c73ebfe).
* **Unicode Emoji 16.0** `emoji-test.txt` (https://unicode.org/Public/emoji/16.0/emoji-test.txt): the base emoji set
  and order.
* License: **Unicode License v3** (SPDX `Unicode-3.0`), reproduced in `LICENSE` (verbatim
  from the CLDR repository at the commit above). Copyright © 1991-2024 Unicode, Inc.

## Transformation (tools/build_emoji_keywords.py)

1. Base emoji: the `fully-qualified` lines of emoji-test.txt, without skin-tone modifiers
   (U+1F3FB..U+1F3FF) and without the Component group; 1906 emoji, in file order. Keys
   are these exact strings (NFC, with U+FE0F where fully qualified).
2. Per locale, parse annotations and annotationsDerived (base annotations win), skipping
   `unconfirmed`/`provisional` drafts and inherit markers (`↑↑↑`). CLDR stores cp values
   without U+FE0F, so lookups drop U+FE0F from the emoji.
3. Per emoji: `name` = the `type="tts"` short name, `keywords` = the `|`-separated keywords
   (whitespace collapsed, de-duplicated, CLDR order). Text is NFC. Emoji without any
   annotation in a locale are omitted from that file.
4. Output: one JSON object per file, one emoji per line, UTF-8 (byte-reproducible).

`manifest.json` lists the pins, the base emoji count, and per language the number of
`entries`, how many have a `name`, and the `sha256` of the output file.
