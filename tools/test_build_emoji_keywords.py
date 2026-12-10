"""Tests for tools/build_emoji_keywords.py.

Run: python3 -m unittest discover -s tools -p 'test_*.py' -v
No network access: downloads are mocked.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import build_emoji_keywords as bk

REPO_ROOT = Path(__file__).resolve().parent.parent
KEYWORDS_DIR = REPO_ROOT / "shared" / "emoji" / "keywords"
LANGUAGES_JSON = REPO_ROOT / "shared" / "languages.json"

EMOJI_TEST = """\
# emoji-test.txt
# group: Smileys & Emotion

# subgroup: face-smiling
1F600 ; fully-qualified # 😀 E1.0 grinning face
263A FE0F ; fully-qualified # ☺️ E0.6 smiling face
263A ; unqualified # ☺ E0.6 smiling face

# group: People & Body
# subgroup: hand-fingers-open
1F44B ; fully-qualified # 👋 E0.6 waving hand
1F44B 1F3FB ; fully-qualified # 👋🏻 E1.0 waving hand: light skin tone
1F468 200D 1F4BB ; fully-qualified # 👨‍💻 E4.0 man technologist

# group: Component
# subgroup: skin-tone
1F3FB ; component # 🏻 E1.0 light skin tone
# subgroup: hair-style
1F9B0 ; fully-qualified # 🦰 E11.0 red hair
"""

ANN = """<?xml version="1.0" encoding="UTF-8" ?>
<!DOCTYPE ldml SYSTEM "../../common/dtd/ldml.dtd">
<ldml><identity><language type="xx"/></identity><annotations>
  <annotation cp="😀">face | grin |  grinning   face | face</annotation>
  <annotation cp="😀" type="tts">grinning face</annotation>
  <annotation cp="☺">face | smile</annotation>
  <annotation cp="☺" type="tts">smiling face</annotation>
  <annotation cp="👋">↑↑↑</annotation>
  <annotation cp="👋" type="tts" draft="unconfirmed">waving</annotation>
  <annotation cp="{">brace</annotation>
</annotations></ldml>
""".encode()

DERIVED = """<?xml version="1.0" encoding="UTF-8" ?>
<ldml><annotations>
  <annotation cp="👨‍💻">coder | man</annotation>
  <annotation cp="👨‍💻" type="tts">man technologist</annotation>
  <annotation cp="😀" type="tts">derived name loses</annotation>
</annotations></ldml>
""".encode()


class ParseTest(unittest.TestCase):
    def test_emoji_test_base_set(self) -> None:
        es = bk.parse_emoji_test(EMOJI_TEST)
        self.assertEqual([e.emoji for e in es], ["😀", "☺️", "👋", "👨‍💻"])
        self.assertEqual(es[1].group, "Smileys & Emotion")
        self.assertEqual(es[3].name, "man technologist")

    def test_annotations(self) -> None:
        ann = bk.parse_annotations(ANN)
        self.assertEqual(ann.names["😀"], "grinning face")
        self.assertEqual(ann.keywords["😀"], ["face", "grin", "grinning face", "face"])
        self.assertNotIn("👋", ann.keywords)  # inherit marker
        self.assertNotIn("👋", ann.names)  # unconfirmed draft

    def test_merge_and_build_language(self) -> None:
        emojis = bk.parse_emoji_test(EMOJI_TEST)
        ann = bk.merge(bk.parse_annotations(ANN), bk.parse_annotations(DERIVED))
        table = bk.build_language(emojis, ann)
        self.assertEqual(list(table), ["😀", "☺️", "👨‍💻"])  # 👋 has nothing usable
        self.assertEqual(table["😀"]["name"], "grinning face")  # base beats derived
        self.assertEqual(table["😀"]["keywords"], ["face", "grin", "grinning face"])
        self.assertEqual(table["☺️"]["name"], "smiling face")  # CLDR cp has no FE0F
        self.assertEqual(table["👨‍💻"]["keywords"], ["coder", "man"])

    def test_json_one_line_per_emoji(self) -> None:
        data = bk.to_json_bytes(
            {"😀": {"name": "a", "keywords": ["b"]}, "☺️": {"name": "c", "keywords": []}}
        )
        text = data.decode()
        self.assertEqual(json.loads(text)["☺️"]["name"], "c")
        self.assertEqual(len(text.strip().splitlines()), 4)


def fake_fetch(path: str, scratch: Path) -> bytes:
    if path == "emoji-test.txt":
        return EMOJI_TEST.encode()
    if path == "LICENSE":
        return b"UNICODE LICENSE V3\n"
    return DERIVED if "annotationsDerived" in path else ANN


class BuildTest(unittest.TestCase):
    def test_build_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            langs = Path(tmp) / "languages.json"
            langs.write_text(json.dumps({"languages": [{"code": "en"}, {"code": "ro"}]}))
            outs = []
            for run in ("a", "b"):
                out = Path(tmp) / run
                with (
                    mock.patch.object(bk, "fetch", fake_fetch),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    manifest = bk.build(out, Path(tmp) / "scratch", langs)
                outs.append({p.name: p.read_bytes() for p in sorted(out.iterdir())})
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(
                set(outs[0]), {"en.json", "ro.json", "manifest.json", "CREDITS.md", "LICENSE"}
            )
            per_lang = manifest["languages"]
            assert isinstance(per_lang, dict)
            self.assertEqual(
                per_lang["en"]["sha256"], hashlib.sha256(outs[0]["en.json"]).hexdigest()
            )
            self.assertEqual(manifest["base_emoji"], 4)

    def test_fetch_checks_sha256(self) -> None:
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b"tampered"
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("urllib.request.urlopen", return_value=response),
        ):
            with self.assertRaises(RuntimeError):
                bk.fetch("emoji-test.txt", Path(tmp))
            self.assertFalse((Path(tmp) / "emoji-test.txt").exists())

    def test_every_language_is_mapped_and_pinned(self) -> None:
        codes = bk.language_codes(json.loads(LANGUAGES_JSON.read_text(encoding="utf-8")))
        for code in codes:
            loc = bk.CLDR_LOCALE[code]
            self.assertIn(f"common/annotations/{loc}.xml", bk.PINNED_SHA256)
            self.assertIn(f"common/annotationsDerived/{loc}.xml", bk.PINNED_SHA256)


class CheckedInOutputTest(unittest.TestCase):
    """The committed shared/emoji/keywords match their manifest and the format contract."""

    def test_outputs(self) -> None:
        manifest = json.loads((KEYWORDS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["emoji_version"], bk.EMOJI_VERSION)
        self.assertEqual(manifest["cldr_commit"], bk.CLDR_COMMIT)
        codes = bk.language_codes(json.loads(LANGUAGES_JSON.read_text(encoding="utf-8")))
        self.assertEqual(sorted(manifest["languages"]), sorted(codes))
        tones = {chr(c) for c in range(0x1F3FB, 0x1F400)}
        for code, info in manifest["languages"].items():
            raw = (KEYWORDS_DIR / f"{code}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"], code)
            table = json.loads(raw)
            self.assertEqual(len(table), info["entries"])
            for e, v in table.items():
                self.assertEqual(unicodedata.normalize("NFC", e), e)
                self.assertFalse(tones & set(e), e)
                self.assertIsInstance(v["name"], str)
                self.assertIsInstance(v["keywords"], list)
        en = json.loads((KEYWORDS_DIR / "en.json").read_text(encoding="utf-8"))
        self.assertEqual(len(en), manifest["base_emoji"])
        self.assertEqual(en["🍕"]["name"], "pizza")
        self.assertIn("❤️", en)  # fully qualified key
        self.assertTrue((KEYWORDS_DIR / "LICENSE").read_text().startswith("UNICODE LICENSE V3"))


if __name__ == "__main__":
    unittest.main()
