# Emoji catalog credits

`catalog.json` in this directory is derived from **Unicode Emoji 16.0**
`emoji-test.txt` (UTS #51 keyboard/display test data, file date 2024-08-14, 23:51:54 GMT):

* Source: https://www.unicode.org/Public/emoji/16.0/emoji-test.txt
  (sha256 `24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697`, pinned by `tools/build_emoji_catalog.py`).
* © 2024 Unicode®, Inc. Derived from emoji-test.txt (Unicode Emoji 16.0); distributed under the Unicode License v3.
* License: **Unicode License v3** (SPDX `Unicode-3.0`, https://www.unicode.org/license.txt; terms of use
  https://www.unicode.org/terms_of_use.html), reproduced below. The keyword files in `keywords/` have their own credits.

## Transformation (tools/build_emoji_catalog.py)

1. Keep the `fully-qualified` lines, in file (CLDR) order; drop the Component group.
2. Attach every emoji with skin-tone modifiers (U+1F3FB..U+1F3FF) to its base as `tones`:
   5 tones (light..dark) for one person, 25 for two (row-major: first person's tone x
   second person's). Bases are matched without tones and VS16, else by CLDR name.
3. Groups get short ids and tab icons; `v`/`tv` are the Emoji versions (E-numbers) of the
   emoji and of its newest tone. One emoji per line, UTF-8 (byte-reproducible).

Result: 1906 base emoji in 9 groups, 323 with tones (13 two-person 5x5), 3781 fully-qualified in total.

## Unicode License v3

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 2004-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.

SPDX-License-Identifier: Unicode-3.0
```
