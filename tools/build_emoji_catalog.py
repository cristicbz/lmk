#!/usr/bin/env python3
"""Build shared/emoji/catalog.json (the emoji grid catalog) from emoji-test.txt.

Source: Unicode Emoji 16.0 `emoji-test.txt` (UTS #51 keyboard/display test data), pinned by
URL and sha256. License: Unicode License v3 (SPDX Unicode-3.0). The copyright notice and the
license reference travel inside the catalog (`source`, `license`); shared/emoji/CREDITS.md
(also written by this script) has the attribution, the transformation and the license text.

Output shape (one entry per line, so diffs stay readable):

    {"version": "16.0",
     "source": {"url": ..., "sha256": ..., "date": ...},
     "license": {"name": "Unicode License v3", "url": ..., "notice": ...},
     "groups": [{"id": "smileys", "name": "Smileys & Emotion", "icon": "😀"}, ...],
     "emoji": [{"e": "👋", "g": "people", "n": "waving hand", "v": 0.6,
                "tones": ["👋🏻", "👋🏼", "👋🏽", "👋🏾", "👋🏿"]}, ...]}

* Only fully-qualified emoji, in the file's (CLDR) order; the Component group is dropped.
* Every emoji with skin-tone modifiers (U+1F3FB..U+1F3FF) is attached to its base as `tones`
  and does not appear on its own. Single-person emoji get 5 tones (light .. dark). Two-person
  emoji (handshake, couples, people holding hands, ...) get 25: a 5x5 grid in row-major order,
  first person's tone x second person's tone (the uniform ones on the diagonal; for handshake,
  kiss and couple-with-heart the diagonal is the single-code-point form, e.g. 🤝🏻).
* `v` is the Emoji version that introduced the emoji (E-number of the line); `tv` is the
  newest version among its tones, only when newer than `v`. Clients can hide what the device
  cannot render.
* `n` is the CLDR short name as written in the file (e.g. "flag: Germany").

Stdlib only. The source is downloaded into a scratch directory under `build/`, checked against
its pinned sha256 and only ever parsed as text. The output is deterministic.

Usage:
    python3 -I tools/build_emoji_catalog.py [--out PATH] [--scratch DIR] [--source FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

EMOJI_VERSION = "16.0"
SOURCE_URL = f"https://www.unicode.org/Public/emoji/{EMOJI_VERSION}/emoji-test.txt"
SOURCE_SHA256 = "24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697"
SOURCE_SIZE = 640215
LICENSE_NAME = "Unicode License v3"
LICENSE_URL = "https://www.unicode.org/license.txt"
TERMS_URL = "https://www.unicode.org/terms_of_use.html"
USER_AGENT = "lmk-build-emoji-catalog"
DOWNLOAD_TIMEOUT_S = 60

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "shared" / "emoji" / "catalog.json"
CREDITS_NAME = "CREDITS.md"  # written next to the catalog
DEFAULT_SCRATCH = REPO_ROOT / "build" / f"lmk-emoji-src-{EMOJI_VERSION}"

# upstream group name -> (id, tab icon); the order of the catalog's groups is the file's.
GROUPS: dict[str, tuple[str, str]] = {
    "Smileys & Emotion": ("smileys", "😀"),
    "People & Body": ("people", "👋"),
    "Animals & Nature": ("animals", "🐻"),
    "Food & Drink": ("food", "🍔"),
    "Travel & Places": ("travel", "🚗"),
    "Activities": ("activities", "⚽"),
    "Objects": ("objects", "💡"),
    "Symbols": ("symbols", "🔣"),
    "Flags": ("flags", "🏳️"),
}
DROPPED_GROUPS = frozenset({"Component"})

TONE_FIRST = 0x1F3FB
TONE_LAST = 0x1F3FF
VS16 = 0xFE0F

LINE_RE = re.compile(
    r"^(?P<cps>[0-9A-F]{4,6}(?: [0-9A-F]{4,6})*)\s*;\s*(?P<status>[a-z-]+)\s*#\s*"
    r"(?P<emoji>\S+) E(?P<version>\d+\.\d+) (?P<name>.+)$"
)


@dataclass(frozen=True)
class Line:
    cps: tuple[int, ...]
    status: str
    version: str
    name: str
    group: str
    subgroup: str

    @property
    def emoji(self) -> str:
        return "".join(chr(c) for c in self.cps)

    @property
    def tones(self) -> tuple[int, ...]:
        """Skin-tone indices (0 light .. 4 dark) in code point order."""
        return tuple(c - TONE_FIRST for c in self.cps if TONE_FIRST <= c <= TONE_LAST)


@dataclass
class Entry:
    line: Line
    variants: list[Line] = field(default_factory=list)


def parse(text: str) -> list[Line]:
    """All data lines with their group/subgroup. Raises ValueError on malformed lines."""
    group = subgroup = ""
    out: list[Line] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("# group:"):
                group = line.removeprefix("# group:").strip()
            elif line.startswith("# subgroup:"):
                subgroup = line.removeprefix("# subgroup:").strip()
            continue
        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"line {lineno}: cannot parse {raw!r}")
        cps = tuple(int(h, 16) for h in m["cps"].split())
        if "".join(chr(c) for c in cps) != m["emoji"]:
            raise ValueError(f"line {lineno}: code points do not match the emoji {m['emoji']!r}")
        if not group:
            raise ValueError(f"line {lineno}: data before the first group")
        out.append(Line(cps, m["status"], m["version"], m["name"].strip(), group, subgroup))
    return out


def base_key(cps: Iterable[int]) -> str:
    """Identity of an emoji without skin tones and presentation selectors."""
    return "".join(chr(c) for c in cps if c != VS16 and not TONE_FIRST <= c <= TONE_LAST)


def base_name(name: str) -> str:
    """'handshake: light skin tone, dark skin tone' -> 'handshake';
    'kiss: woman, man, light skin tone' -> 'kiss: woman, man'
    ('kiss: person, person, light skin tone' -> 'kiss: person, person', whose base is 'kiss')."""
    head, sep, tail = name.partition(": ")
    if not sep:
        return name
    rest = [p for p in tail.split(", ") if not p.endswith("skin tone")]
    return f"{head}: {', '.join(rest)}" if rest else head


def tone_order(entry: Entry) -> list[Line]:
    """The variants as 5 (one person) or 25 (5x5, two people, row-major) tones."""
    tones = [v.tones for v in entry.variants]
    two = any(len(t) > 1 for t in tones)
    keyed: dict[tuple[int, ...], Line] = {}
    for v, t in zip(entry.variants, tones, strict=True):
        if two:
            if len(t) == 1:
                t = (t[0], t[0])  # 🤝🏻: the single-code-point uniform form
            if len(t) != 2:
                raise ValueError(f"{v.name}: unexpected tones {t}")
        elif len(t) != 1:
            raise ValueError(f"{v.name}: unexpected tones {t}")
        if t in keyed:
            raise ValueError(f"{entry.line.name}: duplicate tone variant {t}")
        keyed[t] = v
    want = 25 if two else 5
    if len(keyed) != want:
        raise ValueError(f"{entry.line.name}: {len(keyed)} tone variants, expected {want}")
    return [keyed[k] for k in sorted(keyed)]


def version_number(v: str) -> float:
    return float(v)


def build_catalog(lines: Sequence[Line]) -> dict[str, object]:
    unknown = {ln.group for ln in lines} - set(GROUPS) - DROPPED_GROUPS
    if unknown:
        raise ValueError(f"unknown groups: {sorted(unknown)}")
    full = [ln for ln in lines if ln.status == "fully-qualified" and ln.group not in DROPPED_GROUPS]
    entries: list[Entry] = []
    by_key: dict[str, Entry] = {}
    by_name: dict[str, Entry] = {}
    for ln in full:
        if ln.tones:
            continue
        e = Entry(ln)
        entries.append(e)
        key = base_key(ln.cps)
        if key in by_key:
            raise ValueError(f"two base emoji share the key of {ln.name!r}")
        by_key[key] = e
        by_name.setdefault(ln.name, e)
    for ln in full:
        if not ln.tones:
            continue
        # 🫱🏻‍🫲🏼 -> 🤝 and 🧑🏻‍❤️‍💋‍🧑🏼 -> 💏 have no tone-free spelling: match by name
        e = (
            by_key.get(base_key(ln.cps))
            or by_name.get(base_name(ln.name))
            or by_name.get(ln.name.partition(": ")[0])
        )
        if e is None:
            raise ValueError(f"no base emoji for {ln.name!r}")
        if e.line.group != ln.group:
            raise ValueError(f"{ln.name!r} is not in the group of its base {e.line.name!r}")
        e.variants.append(ln)

    groups_seen: list[str] = []
    out_emoji: list[dict[str, object]] = []
    for e in entries:
        gid, _ = GROUPS[e.line.group]
        if gid not in groups_seen:
            groups_seen.append(gid)
        item: dict[str, object] = {
            "e": e.line.emoji,
            "g": gid,
            "n": e.line.name,
            "v": version_number(e.line.version),
        }
        if e.variants:
            ordered = tone_order(e)
            item["tones"] = [v.emoji for v in ordered]
            tv = max(version_number(v.version) for v in ordered)
            if tv > version_number(e.line.version):
                item["tv"] = tv
        out_emoji.append(item)
    groups = []
    for name, (gid, icon) in GROUPS.items():
        if gid in groups_seen:
            groups.append({"id": gid, "name": name, "icon": icon})
    if [g["id"] for g in groups] != groups_seen:
        raise ValueError(f"groups out of order: {groups_seen}")
    icons = {str(it["e"]) for it in out_emoji}
    for g in groups:
        if g["icon"] not in icons:
            raise ValueError(f"group icon {g['icon']!r} is not a catalog emoji")
    return {"version": EMOJI_VERSION, "groups": groups, "emoji": out_emoji}


def source_meta(text: str, sha256: str) -> tuple[dict[str, str], dict[str, str]]:
    date = ""
    notice = ""
    for line in text.splitlines()[:12]:
        if line.startswith("# Date:"):
            date = line.removeprefix("# Date:").strip()
        elif line.startswith(("# ©", "# (c)")):
            notice = line.removeprefix("#").strip()
    source = {"url": SOURCE_URL, "sha256": sha256, "date": date}
    license_ = {
        "name": LICENSE_NAME,
        "url": LICENSE_URL,
        "terms": TERMS_URL,
        "notice": f"{notice} Derived from emoji-test.txt (Unicode Emoji {EMOJI_VERSION}); "
        f"distributed under the {LICENSE_NAME}.".strip(),
    }
    return source, license_


# The Unicode License v3, verbatim (https://www.unicode.org/license.txt).
UNICODE_LICENSE_V3 = """UNICODE LICENSE V3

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
"""


def credits_markdown(source: dict[str, str], license_: dict[str, str], stats: str) -> str:
    return f"""# Emoji catalog credits

`catalog.json` in this directory is derived from **Unicode Emoji {EMOJI_VERSION}**
`emoji-test.txt` (UTS #51 keyboard/display test data, file date {source["date"]}):

* Source: {source["url"]}
  (sha256 `{source["sha256"]}`, pinned by `tools/build_emoji_catalog.py`).
* {license_["notice"]}
* License: **{LICENSE_NAME}** (SPDX `Unicode-3.0`, {LICENSE_URL}; terms of use
  {TERMS_URL}), reproduced below. The keyword files in `keywords/` have their own credits.

## Transformation (tools/build_emoji_catalog.py)

1. Keep the `fully-qualified` lines, in file (CLDR) order; drop the Component group.
2. Attach every emoji with skin-tone modifiers (U+1F3FB..U+1F3FF) to its base as `tones`:
   5 tones (light..dark) for one person, 25 for two (row-major: first person's tone x
   second person's). Bases are matched without tones and VS16, else by CLDR name.
3. Groups get short ids and tab icons; `v`/`tv` are the Emoji versions (E-numbers) of the
   emoji and of its newest tone. One emoji per line, UTF-8 (byte-reproducible).

Result: {stats}

## {LICENSE_NAME}

```
{UNICODE_LICENSE_V3.rstrip()}
```
"""


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def serialise(catalog: dict[str, object]) -> str:
    """Deterministic JSON: scalars and small objects inline, one list item per line."""
    parts: list[str] = []
    for key, value in catalog.items():
        if isinstance(value, list):
            items = ",\n".join(f"  {_dump(v)}" for v in value)
            parts.append(f"{_dump(key)}: [\n{items}\n]")
        else:
            parts.append(f"{_dump(key)}: {_dump(value)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def fetch_source(scratch: Path, url: str = SOURCE_URL) -> bytes:
    """The pinned emoji-test.txt, from the scratch cache or the network."""
    dest = scratch / "emoji-test.txt"
    if dest.is_file():
        cached = dest.read_bytes()
        if hashlib.sha256(cached).hexdigest() == SOURCE_SHA256:
            return cached
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        data: bytes = response.read(SOURCE_SIZE + 1)
    return store_verified(data, dest, url)


def store_verified(data: bytes, dest: Path, what: str) -> bytes:
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCE_SHA256:
        raise RuntimeError(f"{what}: sha256 {digest} ({len(data)} bytes), expected {SOURCE_SHA256}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return data


def build(out: Path, scratch: Path, source: Path | None = None) -> dict[str, object]:
    if source is not None:
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != SOURCE_SHA256:
            raise RuntimeError(f"{source}: sha256 {digest}, expected {SOURCE_SHA256}")
    else:
        data = fetch_source(scratch)
    text = data.decode("utf-8")
    catalog = build_catalog(parse(text))
    src, lic = source_meta(text, SOURCE_SHA256)
    ordered: dict[str, object] = {
        "version": catalog["version"],
        "source": src,
        "license": lic,
        "groups": catalog["groups"],
        "emoji": catalog["emoji"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = serialise(ordered).encode("utf-8")
    write_atomic(out, payload)
    stats = report(ordered, len(payload))
    first = stats.splitlines()[0].rsplit(";", 1)[0]
    credits = credits_markdown(src, lic, first + ".")
    write_atomic(out.with_name(CREDITS_NAME), credits.encode("utf-8"))
    print(stats)
    return ordered


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def report(catalog: dict[str, object], size: int) -> str:
    emoji = catalog["emoji"]
    groups = catalog["groups"]
    assert isinstance(emoji, list) and isinstance(groups, list)
    toned = [e for e in emoji if "tones" in e]
    per_group = {g["id"]: sum(1 for e in emoji if e["g"] == g["id"]) for g in groups}
    n_tones = sum(len(e["tones"]) for e in toned)
    grid = sum(1 for e in toned if len(e["tones"]) == 25)
    return (
        f"{len(emoji)} base emoji in {len(groups)} groups, {len(toned)} with tones "
        f"({grid} two-person 5x5), {len(emoji) + n_tones} fully-qualified in total; {size} bytes\n"
        + "  "
        + " ".join(f"{k}={v}" for k, v in per_group.items())
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument(
        "--source", type=Path, default=None, help="local emoji-test.txt (sha256-checked)"
    )
    args = parser.parse_args(argv)
    build(args.out, args.scratch, args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
