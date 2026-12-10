"""Tests for tools/build_emoji_catalog.py.

Run: python3 -m unittest discover -s tools -p 'test_*.py' -v
No network access: a synthetic emoji-test.txt excerpt, and the download is mocked.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_emoji_catalog as bc

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_JSON = REPO_ROOT / "shared" / "emoji" / "catalog.json"

TONES = [0x1F3FB, 0x1F3FC, 0x1F3FD, 0x1F3FE, 0x1F3FF]
TONE_NAMES = [
    "light skin tone",
    "medium-light skin tone",
    "medium skin tone",
    "medium-dark skin tone",
    "dark skin tone",
]
ZWJ = 0x200D
VS16 = 0xFE0F


def line(cps: list[int], name: str, version: str = "1.0", status: str = "fully-qualified") -> str:
    hexes = " ".join(f"{c:04X}" for c in cps)
    emoji = "".join(chr(c) for c in cps)
    return f"{hexes:<55}; {status:<19} # {emoji} E{version} {name}"


def sample() -> str:
    """A small emoji-test.txt: smileys, one- and two-person tones, Component, other statuses."""
    out = [
        "# emoji-test.txt",
        "# Date: 2024-08-14, 23:51:54 GMT",
        "# © 2024 Unicode®, Inc.",
        "",
        "# group: Smileys & Emotion",
        "",
        "# subgroup: face-smiling",
        line([0x1F600], "grinning face"),
        line([0x263A, VS16], "smiling face", "0.6"),
        line([0x263A], "smiling face", "0.6", "unqualified"),
        "",
        "# group: People & Body",
        "",
        "# subgroup: hand-fingers-open",
        line([0x1F44B], "waving hand", "0.6"),
    ]
    out += [line([0x1F44B, t], f"waving hand: {n}") for t, n in zip(TONES, TONE_NAMES, strict=True)]
    # a base that needs VS16, whose toned forms do not
    out.append(line([0x1F590, VS16], "hand with fingers splayed", "0.7"))
    out.append(line([0x1F590], "hand with fingers splayed", "0.7", "unqualified"))
    toned = zip(TONES, TONE_NAMES, strict=True)
    out += [line([0x1F590, t], f"hand with fingers splayed: {n}") for t, n in toned]
    # two people whose uniform forms are single code points and whose mixed forms are ZWJ
    # sequences of other code points (handshake): matched by name
    out.append("# subgroup: hands")
    out.append(line([0x1F91D], "handshake", "3.0"))
    for i, a in enumerate(TONES):
        for j, b in enumerate(TONES):
            if i == j:
                out.append(line([0x1F91D, a], f"handshake: {TONE_NAMES[i]}", "14.0"))
            else:
                out.append(
                    line(
                        [0x1FAF1, a, ZWJ, 0x1FAF2, b],
                        f"handshake: {TONE_NAMES[i]}, {TONE_NAMES[j]}",
                        "14.0",
                    )
                )
    # "kiss: person, person, ..." belongs to "kiss"; "kiss: woman, man, ..." to "kiss: woman, man"
    out.append("# subgroup: family")
    out.append(line([0x1F48F], "kiss", "0.6"))
    for i, a in enumerate(TONES):
        for j, b in enumerate(TONES):
            if i == j:
                out.append(line([0x1F48F, a], f"kiss: {TONE_NAMES[i]}", "13.1"))
            else:
                cps = [0x1F9D1, a, ZWJ, 0x2764, VS16, ZWJ, 0x1F48B, ZWJ, 0x1F9D1, b]
                out.append(
                    line(cps, f"kiss: person, person, {TONE_NAMES[i]}, {TONE_NAMES[j]}", "13.1")
                )
    wm = [0x1F469, ZWJ, 0x2764, VS16, ZWJ, 0x1F48B, ZWJ, 0x1F468]
    out.append(line(wm, "kiss: woman, man", "2.0"))
    out.append(
        line(
            [0x1F469, ZWJ, 0x2764, ZWJ, 0x1F48B, ZWJ, 0x1F468],
            "kiss: woman, man",
            "2.0",
            "minimally-qualified",
        )
    )
    for i, a in enumerate(TONES):
        for j, b in enumerate(TONES):
            names = TONE_NAMES[i] if i == j else f"{TONE_NAMES[i]}, {TONE_NAMES[j]}"
            cps = [0x1F469, a, ZWJ, 0x2764, VS16, ZWJ, 0x1F48B, ZWJ, 0x1F468, b]
            out.append(line(cps, f"kiss: woman, man, {names}", "13.1"))
    out += [
        "",
        "# group: Component",
        "",
        "# subgroup: skin-tone",
        line([0x1F3FB], "light skin tone", "1.0", "component"),
        "",
        "#EOF",
    ]
    return "\n".join(out) + "\n"


class ParseTest(unittest.TestCase):
    def test_lines_groups_versions(self) -> None:
        lines = bc.parse(sample())
        first = lines[0]
        self.assertEqual(first.emoji, "😀")
        self.assertEqual(
            (first.group, first.subgroup, first.version, first.status),
            ("Smileys & Emotion", "face-smiling", "1.0", "fully-qualified"),
        )
        self.assertEqual(lines[-1].group, "Component")
        self.assertEqual(lines[-1].status, "component")
        hs = [ln for ln in lines if ln.name.startswith("handshake:")]
        self.assertEqual(len(hs), 25)
        self.assertEqual(hs[1].tones, (0, 1))

    def test_malformed_lines_raise(self) -> None:
        with self.assertRaises(ValueError):
            bc.parse("# group: X\n1F600 ; fully-qualified # nonsense\n")
        with self.assertRaises(ValueError):  # comment emoji does not match the code points
            bc.parse("# group: X\n1F600 ; fully-qualified # 😃 E1.0 grinning face\n")
        with self.assertRaises(ValueError):  # data before any group
            bc.parse(line([0x1F600], "grinning face") + "\n")

    def test_base_name(self) -> None:
        self.assertEqual(bc.base_name("handshake: light skin tone, dark skin tone"), "handshake")
        self.assertEqual(bc.base_name("kiss: woman, man, light skin tone"), "kiss: woman, man")
        self.assertEqual(bc.base_name("person: light skin tone, blond hair"), "person: blond hair")
        self.assertEqual(bc.base_name("flag: Germany"), "flag: Germany")
        self.assertEqual(bc.base_name("grinning face"), "grinning face")


class BuildCatalogTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cat = bc.build_catalog(bc.parse(sample()))
        self.by_e = {it["e"]: it for it in self.cat["emoji"]}

    def test_fully_qualified_only_in_order_component_dropped(self) -> None:
        es = [it["e"] for it in self.cat["emoji"]]
        self.assertEqual(es, ["😀", "☺️", "👋", "🖐️", "🤝", "💏", "👩‍❤️‍💋‍👨"])
        self.assertEqual([g["id"] for g in self.cat["groups"]], ["smileys", "people"])
        self.assertEqual(
            self.cat["groups"][0], {"id": "smileys", "name": "Smileys & Emotion", "icon": "😀"}
        )
        self.assertNotIn("🏻", es)

    def test_tones_attached_to_their_base(self) -> None:
        self.assertEqual(self.by_e["👋"]["tones"], [chr(0x1F44B) + chr(t) for t in TONES])
        self.assertEqual(self.by_e["👋"]["v"], 0.6)
        self.assertEqual(self.by_e["👋"]["tv"], 1.0)
        # base with VS16, tones without
        self.assertEqual(self.by_e["🖐️"]["tones"][0], "🖐🏻")
        self.assertNotIn("tones", self.by_e["😀"])
        self.assertNotIn("tv", self.by_e["😀"])

    def test_two_person_5x5_row_major(self) -> None:
        hs = self.by_e["🤝"]["tones"]
        self.assertEqual(len(hs), 25)
        self.assertEqual(hs[0], "🤝🏻")  # diagonal: the single-code-point form
        self.assertEqual(hs[1], "".join(map(chr, [0x1FAF1, TONES[0], ZWJ, 0x1FAF2, TONES[1]])))
        self.assertEqual(hs[5], "".join(map(chr, [0x1FAF1, TONES[1], ZWJ, 0x1FAF2, TONES[0]])))
        self.assertEqual(hs[24], "🤝🏿")
        kiss = self.by_e["💏"]["tones"]
        self.assertEqual(len(kiss), 25)
        self.assertEqual(kiss[6], "💏🏼")
        wm = self.by_e["👩‍❤️‍💋‍👨"]["tones"]
        self.assertEqual(len(wm), 25)
        self.assertTrue(all("👩" in t and "👨" in t for t in wm))

    def test_errors(self) -> None:
        text = sample()
        # a tone variant without a base
        orphan = (
            "# group: People & Body\n"
            + line([0x1F44D, TONES[0]], "thumbs up: light skin tone")
            + "\n"
        )
        with self.assertRaises(ValueError):
            bc.build_catalog(bc.parse(orphan))
        # incomplete tones
        broken = text.replace(line([0x1F44B, TONES[4]], f"waving hand: {TONE_NAMES[4]}") + "\n", "")
        with self.assertRaisesRegex(ValueError, "4 tone variants"):
            bc.build_catalog(bc.parse(broken))
        # unknown upstream group
        with self.assertRaisesRegex(ValueError, "unknown groups"):
            bc.build_catalog(bc.parse("# group: Weird\n" + line([0x1F600], "grinning face") + "\n"))
        # a group whose tab icon is missing
        with self.assertRaisesRegex(ValueError, "icon"):
            bc.build_catalog(
                bc.parse("# group: People & Body\n" + line([0x1F600], "grinning face") + "\n")
            )


class OutputTest(unittest.TestCase):
    def test_serialise_is_valid_deterministic_one_item_per_line(self) -> None:
        cat = bc.build_catalog(bc.parse(sample()))
        a = bc.serialise(cat)
        self.assertEqual(a, bc.serialise(json.loads(a)))
        self.assertEqual(json.loads(a), cat)
        self.assertEqual(
            len(a.splitlines()),
            1 + 1 + (1 + len(cat["groups"]) + 1) + (1 + len(cat["emoji"]) + 1) + 1,
        )
        self.assertIn('"e": "👋"', a)  # not \\u-escaped

    def test_build_writes_file_with_source_and_license(self) -> None:
        text = sample()
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(bc, "SOURCE_SHA256", hashlib.sha256(text.encode()).hexdigest()),
        ):
            src = Path(d) / "emoji-test.txt"
            src.write_text(text, encoding="utf-8")
            out = Path(d) / "out" / "catalog.json"
            bc.build(out, Path(d) / "scratch", source=src)
            first = out.read_bytes()
            got = json.loads(first)
            self.assertEqual(list(got), ["version", "source", "license", "groups", "emoji"])
            self.assertEqual(got["license"]["name"], "Unicode License v3")
            self.assertIn("© 2024 Unicode®, Inc.", got["license"]["notice"])
            self.assertEqual(got["source"]["date"], "2024-08-14, 23:51:54 GMT")
            credits = (out.parent / "CREDITS.md").read_text(encoding="utf-8")
            self.assertIn("UNICODE LICENSE V3", credits)
            self.assertIn("SPDX-License-Identifier: Unicode-3.0", credits)
            self.assertIn(bc.SOURCE_URL, credits)
            self.assertIn("7 base emoji in 2 groups", credits)
            bc.build(out, Path(d) / "scratch", source=src)
            self.assertEqual(out.read_bytes(), first)  # reproducible
            self.assertEqual((out.parent / "CREDITS.md").read_text(encoding="utf-8"), credits)

    def test_source_sha256_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "emoji-test.txt"
            src.write_text(sample(), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "sha256"):
                bc.build(Path(d) / "c.json", Path(d), source=src)
            with self.assertRaisesRegex(RuntimeError, "sha256"):
                bc.store_verified(b"tampered", Path(d) / "x.txt", "test")
            self.assertFalse((Path(d) / "x.txt").exists())

    def test_fetch_uses_the_verified_cache(self) -> None:
        data = sample().encode()
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(bc, "SOURCE_SHA256", hashlib.sha256(data).hexdigest()),
        ):
            scratch = Path(d)
            (scratch / "emoji-test.txt").write_bytes(data)
            with mock.patch.object(bc.urllib.request, "urlopen") as urlopen:
                self.assertEqual(bc.fetch_source(scratch), data)
                urlopen.assert_not_called()
            # a corrupt cache is downloaded again (and verified)
            (scratch / "emoji-test.txt").write_bytes(b"junk")
            resp = mock.MagicMock()
            resp.__enter__.return_value.read.return_value = data
            with mock.patch.object(bc.urllib.request, "urlopen", return_value=resp) as urlopen:
                self.assertEqual(bc.fetch_source(scratch), data)
                urlopen.assert_called_once()
            self.assertEqual((scratch / "emoji-test.txt").read_bytes(), data)


class CommittedCatalogTest(unittest.TestCase):
    """shared/emoji/catalog.json as committed (built from the pinned Emoji 16.0 file)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = CATALOG_JSON.read_text(encoding="utf-8")
        cls.cat = json.loads(cls.raw)

    def test_pinned_source_and_shape(self) -> None:
        cat = self.cat
        self.assertEqual(cat["version"], bc.EMOJI_VERSION)
        self.assertEqual(cat["source"]["sha256"], bc.SOURCE_SHA256)
        self.assertEqual(cat["source"]["url"], bc.SOURCE_URL)
        self.assertEqual([g["id"] for g in cat["groups"]], [gid for gid, _ in bc.GROUPS.values()])
        self.assertEqual(len(cat["emoji"]), 1906)
        variants = sum(len(it.get("tones", [])) for it in cat["emoji"])
        self.assertEqual(len(cat["emoji"]) + variants, 3781)  # every fully-qualified emoji
        self.assertEqual(self.raw, bc.serialise(cat))  # in the generator's format

    def test_credits_next_to_the_catalog(self) -> None:
        credits = (CATALOG_JSON.parent / "CREDITS.md").read_text(encoding="utf-8")
        self.assertIn(bc.SOURCE_SHA256, credits)
        self.assertIn(bc.UNICODE_LICENSE_V3.strip(), credits)

    def test_rebuild_is_identical_when_the_source_is_cached(self) -> None:
        cached = bc.DEFAULT_SCRATCH / "emoji-test.txt"
        if (
            not cached.is_file()
            or hashlib.sha256(cached.read_bytes()).hexdigest() != bc.SOURCE_SHA256
        ):
            self.skipTest(f"pinned source not cached at {cached}")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "catalog.json"
            bc.build(out, bc.DEFAULT_SCRATCH)
            self.assertEqual(out.read_text(encoding="utf-8"), self.raw)
            committed = (CATALOG_JSON.parent / "CREDITS.md").read_text(encoding="utf-8")
            self.assertEqual((Path(d) / "CREDITS.md").read_text(encoding="utf-8"), committed)


if __name__ == "__main__":
    unittest.main()
