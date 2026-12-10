#!/usr/bin/env python3
"""Build the emoji keyword tables in shared/emoji/keywords/ from CLDR annotations.

Sources (both pinned; every downloaded file is checked against its SHA-256):

* Unicode Emoji 16.0 `emoji-test.txt`: the set of base emoji (fully qualified, no skin-tone
  modifiers, no "Component" group entries) and their standard order.
* CLDR 46.1 (the release for Unicode / Emoji 16.0), `common/annotations/<loc>.xml` and
  `common/annotationsDerived/<loc>.xml`: the short name ("tts") and the keywords.

For every language in shared/languages.json (the 22 lexicon languages plus zh) this writes

    shared/emoji/keywords/<code>.json   {emoji: {"name": str, "keywords": [str, ...]}, ...}
    shared/emoji/keywords/manifest.json versions, per-language counts and output sha256
    shared/emoji/keywords/CREDITS.md    attribution, pins, transformation
    shared/emoji/keywords/LICENSE       the Unicode License v3 (verbatim from CLDR)

Keys are base emoji exactly as in emoji-test.txt (fully qualified, so with U+FE0F where it
belongs; NFC), in emoji-test order. Emoji without any annotation in a language are left out
of that language's file.

Stdlib only. Raw files are downloaded into a scratch directory under `build/` and only parsed
(xml.etree on the pinned, trusted-format CLDR files; plain text for emoji-test.txt). The
output is deterministic: re-running gives identical bytes.

Usage:
    python3 -I tools/build_emoji_keywords.py [--out DIR] [--scratch DIR] [--languages PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

CLDR_REPO = "https://github.com/unicode-org/cldr"
CLDR_TAG = "release-46-1"
CLDR_COMMIT = "a9b86e3c64a4e8104a47cfcf80095f030c73ebfe"
CLDR_RAW = f"https://raw.githubusercontent.com/unicode-org/cldr/{CLDR_COMMIT}/"
EMOJI_VERSION = "16.0"
EMOJI_TEST_URL = f"https://unicode.org/Public/emoji/{EMOJI_VERSION}/emoji-test.txt"
USER_AGENT = "lmk-build-emoji-keywords"
DOWNLOAD_TIMEOUT_S = 60

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "shared" / "emoji" / "keywords"
DEFAULT_LANGUAGES = REPO_ROOT / "shared" / "languages.json"
DEFAULT_SCRATCH = REPO_ROOT / "build" / f"lmk-emoji-src-{CLDR_COMMIT[:12]}"

SKIN_TONES = frozenset(chr(c) for c in range(0x1F3FB, 0x1F400))
VS16 = "\ufe0f"
INHERIT = "↑↑↑"  # CLDR "inherit from parent locale" marker
SKIP_DRAFTS = frozenset({"unconfirmed", "provisional"})

# our language code -> CLDR locale (identity: CLDR uses "no" for Norwegian, like we do)
CLDR_LOCALE: dict[str, str] = {
    c: c for c in "en fr de es it pt ro pl nl sv da no fi cs sk hu tr hr sl et lt ca zh".split()
}

# SHA-256 of every input file (CLDR paths relative to the repository root at CLDR_COMMIT)
PINNED_SHA256: dict[str, str] = {
    "emoji-test.txt": "24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697",
    "LICENSE": "743308f92225393665b0722b73418b4d4061fd2163e8e9c38b3368904acf19d6",
    "common/annotations/ca.xml": "eb92e9b29819eae1d706b4d2a9c546c573eef1462876b6c65666030046cf79bd",
    "common/annotations/cs.xml": "b18398f4ec3a153d5547bcf96dd35e4351969a1882fcf5a0309bc6f452f42b73",
    "common/annotations/da.xml": "6871f8cd22436f845d66d39a789db59825ca0f432b46a2a1c8b71b0fd0956ca8",
    "common/annotations/de.xml": "a36c3d4e0d21457035b4950ad325b678ec9116ca97ac71813eb18d82d696b895",
    "common/annotations/en.xml": "b33e2e88ed2fb8c438c1efa9747b9d845e8d7d74ef0c32342a805c0f46fdd7ec",
    "common/annotations/es.xml": "b703dcc863d7972d4168d680f73981c6fee7925acb583bcf0b266fb88d039776",
    "common/annotations/et.xml": "c6b790321a1112b7a285640355948d3a10dcc8d9b37998d0f973b0fba16df5d6",
    "common/annotations/fi.xml": "c462bb936d84339a5d8441600fb9c55eafd0cf873799dc8fcbdf8ddcc4b1d87f",
    "common/annotations/fr.xml": "1c8215d15275a38197af51198a10a0ce84942da003700885f6f0a8bddb0b8641",
    "common/annotations/hr.xml": "a1ea76a0d94d7b99293873ad5e8d1cf4f36b6244260526611971c0645238bb76",
    "common/annotations/hu.xml": "c53044ecbcd458ef1712a8c0c889376a83e90951dc302eaa41d04737fcc123e8",
    "common/annotations/it.xml": "62a06de8a6f286f8de88ac7fb2e8d674401f2f35f62d64f26538bfeefcc413b5",
    "common/annotations/lt.xml": "f9d8b5369459d278e078175238ff7d16f3239fe497213b015492191709f3f9fa",
    "common/annotations/nl.xml": "ecd68a7d1cebd34b6e5a3e560ddef011b0bcad2a6b8ddbc1cf6cf75c94d4e727",
    "common/annotations/no.xml": "74b4d5d61b6f57bd4f378d5b5171cdca221d565508852f51c6c145d9157460ff",
    "common/annotations/pl.xml": "4716c5d620cc52171aa350af493a0b5f1b3f0ed5ac65d05db0a070f6909f6d4b",
    "common/annotations/pt.xml": "af8077ff0a7837f843a9c9e2b9ef4cfc172a067162e487fa8288c0b311d2d000",
    "common/annotations/ro.xml": "e4b71b92b5f8abe27581b726defb427be3d87a644dfdad0a435a7a3c895129b2",
    "common/annotations/sk.xml": "977f801744f22d014b1f4b00042348ce5a2fe818902e06fd67a73699c76642de",
    "common/annotations/sl.xml": "66a7b81ded083be317bd81dc7f20a828b89f535feea40ebe353c2fd54d8c12ca",
    "common/annotations/sv.xml": "0a8f2248ffc890f8b96e9816e4dde6207ceba254feef9283695d7274bd4a534b",
    "common/annotations/tr.xml": "4d23d685da4b253f1d907f707b9e20abdbe374d212acca544751664be817b0cb",
    "common/annotations/zh.xml": "06b289e1b563199df2e2c51ab93ca8a3780a57a7ee82f4600828936c8323af0d",
    "common/annotationsDerived/ca.xml": (
        "90e4fc7af7a48572b98abbed161d8c7b52a713d9ecb7fd6cf5d70abbd0f81300"
    ),
    "common/annotationsDerived/cs.xml": (
        "88fb921a3bbcbae9addb74a79e3bb881b64d54b7f2b6890f926fed59fb8ef93e"
    ),
    "common/annotationsDerived/da.xml": (
        "a7f236085a38688f49b6590c56f58b13d10b721142ca43ce75f46e79066e2f37"
    ),
    "common/annotationsDerived/de.xml": (
        "d66c8252841ce9f78221738c36ea76661b19306fd7289ccabcb99fdd5f14c42a"
    ),
    "common/annotationsDerived/en.xml": (
        "4f93a6780bcf83f85bf727af80ca18525b290910c378da169d5cb2ce938d765d"
    ),
    "common/annotationsDerived/es.xml": (
        "356f546cb4dde519b017309b4a797369c802230a3ab7a4d826eae5f67c0bb2d5"
    ),
    "common/annotationsDerived/et.xml": (
        "6d4effef8fd019f3ba9c62eff460370273837353b1b546b25641e03fe4950bdf"
    ),
    "common/annotationsDerived/fi.xml": (
        "47b898ae37587f435d8f9546c1d17647b13683f8e396eae2329b24290d093a81"
    ),
    "common/annotationsDerived/fr.xml": (
        "283427cdc765424d3172e390aeabf153d97140e6665af18b240c013db3132c42"
    ),
    "common/annotationsDerived/hr.xml": (
        "171fad0443afd948c12fcbca06dd21167fa8f1f2653a36e6f7c9d92a76c1ee35"
    ),
    "common/annotationsDerived/hu.xml": (
        "df4fa3bb4f83eee4c2fdea038a34b212c017baa9c80f4a8f1c05bd80b5b28463"
    ),
    "common/annotationsDerived/it.xml": (
        "6919d7e7230df62e9b9f6be5f07b0a1abb7b063e5b136cf1c1ea58f4355aac76"
    ),
    "common/annotationsDerived/lt.xml": (
        "fdd1dac269fcadb7ccedc046060f4561c56966268345cab8289182b337d900d3"
    ),
    "common/annotationsDerived/nl.xml": (
        "fc881649601026601e306d8461f2b69390e70ca3d93ede882866e90b9211211e"
    ),
    "common/annotationsDerived/no.xml": (
        "76f060bbb17392b338325c321ca2daf49e9b8b7fd36ddb7d544ec9526bcd401c"
    ),
    "common/annotationsDerived/pl.xml": (
        "b255a85eb2d3d7428e4ede5f0645ed084c957a08c15249f8c1c2e5c651f453ef"
    ),
    "common/annotationsDerived/pt.xml": (
        "f8df3293b5f7d2b5897978951d46858804d0bde13af529720f251c266262bfe1"
    ),
    "common/annotationsDerived/ro.xml": (
        "03c1b82f8417e8b1270f8da1d1b62d49f5b72233e2cf3c455e7ddaf1a6630082"
    ),
    "common/annotationsDerived/sk.xml": (
        "f4d25f9e6a45ebe0eb789ded91f5767b0f227e43626a20393453b10bbd6a9b71"
    ),
    "common/annotationsDerived/sl.xml": (
        "763e1213655c9a1b1237ad1d48f83088fef7dd0cdb04ef84f03d5dc17e7ede47"
    ),
    "common/annotationsDerived/sv.xml": (
        "a565a5fe8844544b55292073e0de4ef1db5bfa4017e4b048decb9f0d990d58dc"
    ),
    "common/annotationsDerived/tr.xml": (
        "21515db7ab1bbbb636707fb572ae158f67700290ba855cbae51dfe8d04fe8d90"
    ),
    "common/annotationsDerived/zh.xml": (
        "ff3f6baa2a6f1a8185b795e982a7712fd9aceed5e6c01cade13bb9f23687840b"
    ),
}

PROBES = ("🍕", "😂", "❤️", "🎂", "👨‍💻", "🇷🇴")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------- emoji-test.txt


@dataclass(frozen=True)
class BaseEmoji:
    emoji: str
    group: str
    subgroup: str
    name: str  # the English name in emoji-test.txt (fallback only)


def parse_emoji_test(text: str) -> list[BaseEmoji]:
    """Fully-qualified emoji without skin-tone modifiers, outside the Component group,
    in file order. Line format: `1F600 ; fully-qualified # 😀 E1.0 grinning face`."""
    out: list[BaseEmoji] = []
    seen: set[str] = set()
    group = subgroup = ""
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("# group:"):
            group = line.split(":", 1)[1].strip()
            continue
        if line.startswith("# subgroup:"):
            subgroup = line.split(":", 1)[1].strip()
            continue
        if not line or line.startswith("#"):
            continue
        data, _, comment = line.partition("#")
        cps, _, status = data.partition(";")
        if status.strip() != "fully-qualified" or group == "Component":
            continue
        emoji = nfc("".join(chr(int(h, 16)) for h in cps.split()))
        if not emoji or any(c in SKIN_TONES for c in emoji) or emoji in seen:
            continue
        # comment: "<emoji> E<version> <name>"
        parts = comment.strip().split(" ", 2)
        name = parts[2].strip() if len(parts) == 3 else ""
        seen.add(emoji)
        out.append(BaseEmoji(emoji, group, subgroup, name))
    return out


# ---------------------------------------------------------------- CLDR annotations


@dataclass
class Annotations:
    names: dict[str, str] = field(default_factory=dict)  # cp -> tts short name
    keywords: dict[str, list[str]] = field(default_factory=dict)  # cp -> keywords


def parse_annotations(data: bytes) -> Annotations:
    """`<annotation cp="…">kw | kw</annotation>` and `<annotation cp="…" type="tts">name`.

    Skips inherit markers and unconfirmed/provisional drafts. CLDR cp values have U+FE0F
    removed (see the file header)."""
    root = ET.fromstring(data)
    ann = Annotations()
    for el in root.iter("annotation"):
        cp = el.get("cp")
        if not cp or el.get("draft") in SKIP_DRAFTS:
            continue
        cp = nfc(cp)
        text = nfc((el.text or "").strip())
        if not text or INHERIT in text:
            continue
        if el.get("type") == "tts":
            ann.names[cp] = " ".join(text.split())
        else:
            kws = [" ".join(k.split()) for k in text.split("|")]
            ann.keywords[cp] = [k for k in kws if k and k != INHERIT]
    return ann


def merge(base: Annotations, derived: Annotations) -> Annotations:
    """Base annotations win; derived ones (sequences, flags, keycaps) fill the gaps."""
    out = Annotations(dict(derived.names), dict(derived.keywords))
    out.names.update(base.names)
    out.keywords.update(base.keywords)
    return out


def cldr_key(emoji: str) -> str:
    return emoji.replace(VS16, "")


def build_language(emojis: Sequence[BaseEmoji], ann: Annotations) -> dict[str, dict[str, object]]:
    """{emoji: {"name", "keywords"}} in emoji order, for emoji with any annotation."""
    out: dict[str, dict[str, object]] = {}
    for be in emojis:
        key = cldr_key(be.emoji)
        name = ann.names.get(key, ann.names.get(be.emoji, ""))
        kws = ann.keywords.get(key, ann.keywords.get(be.emoji, []))
        seen: set[str] = set()
        uniq = []
        for k in kws:
            if k not in seen:
                seen.add(k)
                uniq.append(k)
        if not name and not uniq:
            continue
        out[be.emoji] = {"name": name, "keywords": uniq}
    return out


def to_json_bytes(table: Mapping[str, Mapping[str, object]]) -> bytes:
    """One emoji per line (diff-friendly), UTF-8, deterministic."""
    lines = [
        f"{json.dumps(e, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}"
        for e, v in table.items()
    ]
    return ("{\n" + ",\n".join(lines) + "\n}\n").encode("utf-8")


# ---------------------------------------------------------------- download


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_url(path: str) -> str:
    return EMOJI_TEST_URL if path == "emoji-test.txt" else CLDR_RAW + path


def fetch(path: str, scratch: Path) -> bytes:
    """The pinned file `path`, from the scratch cache or the network (sha256-checked)."""
    want = PINNED_SHA256[path]
    dest = scratch / path
    if dest.is_file():
        cached = dest.read_bytes()
        if sha256(cached) == want:
            return cached
    url = source_url(path)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        data: bytes = response.read(64 << 20)
    if sha256(data) != want:
        raise RuntimeError(f"{url}: sha256 {sha256(data)}, expected {want}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return data


# ---------------------------------------------------------------- outputs


def language_codes(languages: Mapping[str, object]) -> list[str]:
    langs = languages["languages"]
    assert isinstance(langs, list)
    codes = [str(lang["code"]) for lang in langs]
    missing = [c for c in codes if c not in CLDR_LOCALE]
    if missing:
        raise SystemExit(f"no CLDR locale mapped for languages: {missing}")
    return codes


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def credits_markdown(codes: Sequence[str], n_base: int) -> str:
    locales = ", ".join(f"`{CLDR_LOCALE[c]}`" for c in codes)
    return f"""# Emoji keyword credits

The files `<code>.json` in this directory are derived from Unicode data:

* **CLDR {CLDR_TAG.removeprefix("release-").replace("-", ".")}** (Unicode Common Locale Data
  Repository), the release for Unicode / Emoji {EMOJI_VERSION}: `common/annotations/<locale>.xml`
  and `common/annotationsDerived/<locale>.xml` for the locales {locales}.
  Tag `{CLDR_TAG}`, commit `{CLDR_COMMIT}` ({CLDR_REPO}/tree/{CLDR_COMMIT}).
* **Unicode Emoji {EMOJI_VERSION}** `emoji-test.txt` ({EMOJI_TEST_URL}): the base emoji set
  and order.
* License: **Unicode License v3** (SPDX `Unicode-3.0`), reproduced in `LICENSE` (verbatim
  from the CLDR repository at the commit above). Copyright © 1991-2024 Unicode, Inc.

## Transformation (tools/build_emoji_keywords.py)

1. Base emoji: the `fully-qualified` lines of emoji-test.txt, without skin-tone modifiers
   (U+1F3FB..U+1F3FF) and without the Component group; {n_base} emoji, in file order. Keys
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
"""


def build(out: Path, scratch: Path, languages_path: Path) -> dict[str, object]:
    languages = json.loads(languages_path.read_text(encoding="utf-8"))
    codes = language_codes(languages)
    emojis = parse_emoji_test(fetch("emoji-test.txt", scratch).decode("utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    per_lang: dict[str, dict[str, object]] = {}
    report: list[str] = []
    for code in codes:
        loc = CLDR_LOCALE[code]
        base = parse_annotations(fetch(f"common/annotations/{loc}.xml", scratch))
        derived = parse_annotations(fetch(f"common/annotationsDerived/{loc}.xml", scratch))
        table = build_language(emojis, merge(base, derived))
        data = to_json_bytes(table)
        write_atomic(out / f"{code}.json", data)
        named = sum(1 for v in table.values() if v["name"])
        per_lang[code] = {
            "cldr_locale": loc,
            "entries": len(table),
            "with_name": named,
            "sha256": sha256(data),
        }
        probes = " ".join(
            f"{e}={table[e]['name']!r}" if e in table else f"{e}=absent" for e in PROBES
        )
        report.append(f"[{code}] entries={len(table)}/{len(emojis)} named={named} {probes}")
    manifest: dict[str, object] = {
        "emoji_version": EMOJI_VERSION,
        "cldr_tag": CLDR_TAG,
        "cldr_commit": CLDR_COMMIT,
        "base_emoji": len(emojis),
        "languages": per_lang,
    }
    write_atomic(
        out / "manifest.json",
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    write_atomic(out / "CREDITS.md", credits_markdown(codes, len(emojis)).encode("utf-8"))
    write_atomic(out / "LICENSE", fetch("LICENSE", scratch))
    print("\n".join(report))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--languages", type=Path, default=DEFAULT_LANGUAGES)
    args = parser.parse_args(argv)
    build(args.out, args.scratch, args.languages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
