"""Tests for tools/build_lexicon.py.

Run: python3 -m unittest discover -s tools -p 'test_*.py' -v
No network access: downloads are mocked.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import unicodedata
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import build_lexicon as bl

REPO_ROOT = Path(__file__).resolve().parent.parent
LEXICON_DIR = REPO_ROOT / "shared" / "lexicon"
LANGUAGES_JSON = REPO_ROOT / "shared" / "languages.json"


def nfd(s: str) -> str:
    return unicodedata.normalize("NFD", s)


class NormaliseTest(unittest.TestCase):
    def test_nfc(self) -> None:
        self.assertEqual(bl.normalise(nfd("café"), "fr"), "café")
        self.assertEqual(len(bl.normalise(nfd("café"), "fr")), 4)

    def test_romanian_cedilla_to_comma_below(self) -> None:
        self.assertEqual(bl.normalise("şi", "ro"), "și")
        self.assertEqual(bl.normalise("ţară", "ro"), "țară")
        self.assertEqual(bl.normalise("Ştefan", "ro"), "ștefan")
        self.assertEqual(bl.normalise("Ţara", "ro"), "țara")
        # decomposed s + COMBINING CEDILLA, and s + COMBINING COMMA BELOW
        self.assertEqual(bl.normalise("s\u0327i", "ro"), "și")
        self.assertEqual(bl.normalise("s\u0326i", "ro"), "și")

    def test_cedilla_kept_outside_romanian(self) -> None:
        self.assertEqual(bl.normalise("şey", "tr"), "şey")
        self.assertEqual(bl.normalise("garçon", "fr"), "garçon")

    def test_dotted_capital_i(self) -> None:
        self.assertEqual(bl.normalise("İyi", "tr"), "iyi")
        self.assertEqual(bl.normalise("İbrahim", "en"), "ibrahim")
        self.assertNotIn("\u0307", bl.normalise("İbrahim", "de"))

    def test_turkish_dotless_capital(self) -> None:
        self.assertEqual(bl.normalise("IŞIK", "tr"), "ışık")
        self.assertEqual(bl.normalise("Ich", "de"), "ich")


class IsWordTest(unittest.TestCase):
    def test_accepts(self) -> None:
        for w in [
            "word",
            "și",
            "aujourd'hui",
            "rock’n’roll",
            "disse-lhe",
            "peut-être",
            nfd("é") + "t" + nfd("é"),
            "ł",
            "x-y-z",
        ]:
            with self.subTest(w=w):
                self.assertTrue(bl.is_word(w))

    def test_rejects(self) -> None:
        for w in [
            "",
            "'s",
            "l'",
            "’t",
            "-x",
            "x-",
            "a--b",
            "a-'b",
            "a'-b",
            "abc1",
            "a.b",
            "a b",
            "col·legi",
            "a_b",
            "1st",
            "a\u200db",
        ]:
            with self.subTest(w=w):
                self.assertFalse(bl.is_word(w))


class ParseTest(unittest.TestCase):
    def test_parse(self) -> None:
        text = "\ufeffyou 22484400\ni 19975318\n\nthe 17594291\n"
        self.assertEqual(
            bl.parse_frequency_words(text),
            [("you", 22484400), ("i", 19975318), ("the", 17594291)],
        )

    def test_malformed(self) -> None:
        for text in ["you\n", "you 12 3\n", "you x\n", "you -3\n", "you ١٢\n", " 12\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                bl.parse_frequency_words(text)


class BuildEntriesTest(unittest.TestCase):
    def test_merge_filter_sort(self) -> None:
        rows = [
            ("şi", 10),
            ("și", 5),
            ("si", 20),
            ("ţară", 2),
            ("țară", 2),
            ("rar", 2),
            ("abc1", 100),
            ("'s", 50),
            ("bb", 7),
            ("aa", 7),
        ]
        entries, stats = bl.build_entries(rows, "ro")
        self.assertEqual(entries, [("si", 20), ("și", 15), ("aa", 7), ("bb", 7), ("țară", 4)])
        self.assertEqual(
            stats,
            bl.BuildStats(
                upstream_entries=10,
                dropped_chars=2,
                merged=2,
                dropped_low=1,
                min_count=bl.MIN_COUNT,
                dropped_cap=0,
            ),
        )

    def test_no_romanian_merge_elsewhere(self) -> None:
        entries, _ = bl.build_entries([("şi", 10), ("și", 5)], "tr")
        self.assertEqual(entries, [("şi", 10), ("și", 5)])

    def test_min_count(self) -> None:
        entries, stats = bl.build_entries([("a", 3), ("b", 2)], "en")
        self.assertEqual(entries, [("a", 3)])
        self.assertEqual(stats.dropped_low, 1)

    def test_min_ppm_floor(self) -> None:
        # 0.05 per million of 100,000,010 words: count >= 6 (above MIN_COUNT)
        rows = [("a", 100_000_000), ("b", 6), ("c", 4)]
        entries, stats = bl.build_entries(rows, "en", min_ppm=0.05)
        self.assertEqual(entries, [("a", 100_000_000), ("b", 6)])
        self.assertEqual((stats.min_count, stats.dropped_low), (6, 1))
        # a small corpus: MIN_COUNT is the floor
        _, stats = bl.build_entries([("a", 9), ("b", 3)], "en", min_ppm=0.05)
        self.assertEqual(stats.min_count, bl.MIN_COUNT)

    def test_max_entries_keeps_the_most_frequent(self) -> None:
        rows = [("c", 5), ("a", 9), ("b", 9), ("d", 7)]
        entries, stats = bl.build_entries(rows, "en", max_entries=2)
        self.assertEqual(entries, [("a", 9), ("b", 9)])
        self.assertEqual((stats.dropped_low, stats.dropped_cap), (0, 2))


class EncodingTest(unittest.TestCase):
    def test_tsv_and_gzip_deterministic(self) -> None:
        tsv = bl.to_tsv([("și", 15), ("aa", 7)])
        self.assertEqual(tsv, "și\t15\naa\t7\n".encode())
        gz1, gz2 = bl.gzip_deterministic(tsv), bl.gzip_deterministic(tsv)
        self.assertEqual(gz1, gz2)
        self.assertEqual(gzip.decompress(gz1), tsv)
        self.assertEqual(gz1[4:8], b"\0\0\0\0")  # mtime

    def test_git_blob_sha1(self) -> None:
        self.assertEqual(bl.git_blob_sha1(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        self.assertEqual(bl.git_blob_sha1(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")


class FakeResponse(io.BytesIO):
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def source_for(upstream: str, data: bytes) -> bl.Source:
    return bl.Source(upstream, bl.git_blob_sha1(data), len(data))


class FetchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.scratch = Path(self.tmp.name)
        self.data = b"de 9\nnu 8\n"
        self.src = source_for("xx", self.data)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_downloads_pinned_url_and_caches(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(self.data)) as urlopen:
            self.assertEqual(bl.fetch_source(self.src, self.scratch), self.data)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, bl.RAW_BASE + "content/2018/xx/xx_full.txt")
        self.assertIn(bl.UPSTREAM_COMMIT, request.full_url)
        self.assertEqual((self.scratch / self.src.path).read_bytes(), self.data)
        # second call is served from the cache
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError):
            self.assertEqual(bl.fetch_source(self.src, self.scratch), self.data)

    def test_stale_cache_is_refetched(self) -> None:
        dest = self.scratch / self.src.path
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"tampered 1\n")
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(self.data)):
            self.assertEqual(bl.fetch_source(self.src, self.scratch), self.data)
        self.assertEqual(dest.read_bytes(), self.data)

    def test_mismatch_raises_and_is_not_cached(self) -> None:
        bad = b"de 9\nnu 7\n"  # same size, different content
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(bad)):
            with self.assertRaises(RuntimeError):
                bl.fetch_source(self.src, self.scratch)
        self.assertFalse((self.scratch / self.src.path).exists())


def read_tsv_gz(path: Path) -> list[tuple[str, int]]:
    text = gzip.decompress(path.read_bytes()).decode("utf-8")
    return [(w, int(c)) for w, c in (line.split("\t") for line in text.splitlines())]


class BuildIntegrationTest(unittest.TestCase):
    def test_build_end_to_end(self) -> None:
        ro = "şi 10\nși 5\nde 30\n2019 99\nrar 2\n".encode()
        en = b"you 9\ni 9\n's 50\ndon 4\n"
        sources = {"ro": source_for("ro", ro), "en": source_for("en", en)}
        languages = {
            "languages": [
                {"code": "en", "lexicon": True},
                {"code": "zh", "lexicon": False},
                {"code": "ro", "lexicon": True},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch, out = root / "scratch", root / "out"
            for src, data in ((sources["ro"], ro), (sources["en"], en)):
                (scratch / src.path).parent.mkdir(parents=True)
                (scratch / src.path).write_bytes(data)
            lang_path = root / "languages.json"
            lang_path.write_text(json.dumps(languages))
            with (
                mock.patch.dict(bl.SOURCES, sources, clear=True),
                mock.patch.object(bl, "BLEND", ()),
                mock.patch("urllib.request.urlopen", side_effect=AssertionError),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                manifest = bl.build(out, scratch, lang_path)
                first = {p.name: p.read_bytes() for p in out.iterdir()}
                bl.build(out, scratch, lang_path)
                second = {p.name: p.read_bytes() for p in out.iterdir()}

        self.assertEqual(first, second)  # byte-reproducible
        self.assertEqual(sorted(first), ["CREDITS.md", "en.tsv.gz", "manifest.json", "ro.tsv.gz"])
        self.assertEqual(read_tsv_gz_bytes(first["ro.tsv.gz"]), [("de", 30), ("și", 15)])
        self.assertEqual(read_tsv_gz_bytes(first["en.tsv.gz"]), [("i", 9), ("you", 9), ("don", 4)])
        self.assertEqual(list(manifest), ["en", "ro"])
        self.assertEqual(json.loads(first["manifest.json"]), manifest)
        self.assertEqual(
            manifest["ro"],
            {
                "source_file": "content/2018/ro/ro_full.txt",
                "min_count": 3,
                "entries": 2,
                "total_count": 45,
                "sha256": hashlib.sha256(first["ro.tsv.gz"]).hexdigest(),
            },
        )
        credits = first["CREDITS.md"].decode()
        self.assertIn(bl.UPSTREAM_COMMIT, credits)
        self.assertIn("CC BY-SA 4.0", credits)
        self.assertIn(bl.UPSTREAM_REPO, credits)
        self.assertIn("[ro] entries=2 total=45", stdout.getvalue())

    def test_unmapped_language_fails(self) -> None:
        with self.assertRaises(SystemExit):
            bl.lexicon_codes({"languages": [{"code": "xx", "lexicon": True}]})


def read_tsv_gz_bytes(data: bytes) -> list[tuple[str, int]]:
    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        return read_tsv_gz(Path(f.name))


def tarball(name: str, members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, data in members.items():
            info = tarfile.TarInfo(f"{name}/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def corpus_for(name: str, data: bytes) -> bl.LeipzigCorpus:
    return bl.LeipzigCorpus(name, hashlib.sha256(data).hexdigest(), len(data))


class LeipzigTest(unittest.TestCase):
    WORDS = b"1\t,\t500\n2\tThe\t40\n3\tthe\t60\n4\tdidn't\t7\nbroken line\n5\tx\tnotanumber\n"

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.scratch = Path(self.tmp.name)
        self.tgz = tarball(
            "xx_news_2024_1M",
            {
                "xx_news_2024_1M-sentences.txt": b"1\tThe end.\n" * 50,
                "xx_news_2024_1M-words.txt": self.WORDS,
            },
        )
        self.corpus = corpus_for("xx_news_2024_1M", self.tgz)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse(self) -> None:
        self.assertEqual(
            bl.parse_leipzig_words(self.WORDS.decode()),
            [(",", 500), ("The", 40), ("the", 60), ("didn't", 7)],
        )

    def test_reads_the_word_list_and_checks_the_pin(self) -> None:
        self.assertEqual(bl.read_leipzig_tarball(io.BytesIO(self.tgz), self.corpus), self.WORDS)
        bad = bl.LeipzigCorpus(self.corpus.name, "0" * 64, self.corpus.size)
        with self.assertRaises(RuntimeError):
            bl.read_leipzig_tarball(io.BytesIO(self.tgz), bad)
        missing = corpus_for("yy_news_2024_1M", self.tgz)
        with self.assertRaises(RuntimeError):
            bl.read_leipzig_tarball(io.BytesIO(self.tgz), missing)

    def test_fetch_caches_only_the_word_list(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(self.tgz)) as urlopen:
            self.assertEqual(bl.fetch_leipzig(self.corpus, self.scratch), self.WORDS)
        self.assertEqual(
            urlopen.call_args.args[0].full_url, bl.LEIPZIG_BASE + "xx_news_2024_1M.tar.gz"
        )
        self.assertEqual(
            sorted(p.name for p in (self.scratch / "leipzig").iterdir()),
            ["xx_news_2024_1M-words.tar-sha256", "xx_news_2024_1M-words.txt"],
        )
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError):
            self.assertEqual(bl.fetch_leipzig(self.corpus, self.scratch), self.WORDS)
        # a different pin invalidates the cache
        other = bl.LeipzigCorpus(self.corpus.name, "1" * 64, self.corpus.size)
        with (
            mock.patch("urllib.request.urlopen", return_value=FakeResponse(self.tgz)),
            self.assertRaises(RuntimeError),
        ):
            bl.fetch_leipzig(other, self.scratch)


def kaikki_line(
    word: str,
    pos: str = "noun",
    tags: list[list[str]] | None = None,
    forms: list[tuple[str, list[str]]] | None = None,
) -> str:
    return json.dumps(
        {
            "word": word,
            "pos": pos,
            "senses": [{"tags": t, "glosses": ["x"]} for t in (tags if tags is not None else [[]])],
            "forms": [{"form": f, "tags": t} for f, t in (forms or [])],
        }
    )


class WiktionaryTest(unittest.TestCase):
    def test_words(self) -> None:
        lines = [
            kaikki_line(
                "Kayak",
                forms=[
                    ("kayaks", ["plural"]),
                    ("kayakz", ["alternative", "Internet"]),
                    ("kayak-ul", ["table-tags"]),
                    ("two words", ["plural"]),
                ],
            ),
            kaikki_line(
                "wierd",
                "adj",
                [["alt-of", "misspelling"], ["alt-of", "obsolete"]],
                [("wierder", ["comparative"])],
            ),
            kaikki_line("gonna", "verb", [["colloquial"]]),
            kaikki_line("teh", "article", [["Internet", "alt-of", "misspelling"]]),
            kaikki_line("Thier", "name"),
            kaikki_line("ice cream"),
            "not json",
            kaikki_line("şi", "conj"),
        ]
        self.assertEqual(bl.wiktionary_words(lines, "ro"), {"kayak", "kayaks", "gonna", "și"})

    def test_cached_word_set(self) -> None:
        data = gzip.compress(
            ("\n".join([kaikki_line("cat", forms=[("cats", ["plural"])])]) + "\n").encode()
        )
        src = bl.WiktionarySource("Xx", hashlib.sha256(data).hexdigest(), len(data), "2026-12-07")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(bl.WIKTIONARY, {"xx": src}):
            scratch = Path(tmp)
            with mock.patch("urllib.request.urlopen", return_value=FakeResponse(data)) as urlopen:
                self.assertEqual(bl.load_wiktionary("xx", scratch), {"cat", "cats"})
            self.assertIn("kaikki.org-dictionary-Xx.jsonl.gz", urlopen.call_args.args[0].full_url)
            for p in (scratch / "kaikki").glob("*.jsonl.gz"):
                p.unlink()  # the derived word set alone rebuilds
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError):
                self.assertEqual(bl.load_wiktionary("xx", scratch), {"cat", "cats"})

    def test_changed_extract_fails_the_pin(self) -> None:
        src = bl.WiktionarySource("Xx", "0" * 64, 3, "2026-12-07")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(bl.WIKTIONARY, {"xx": src}),
            mock.patch("urllib.request.urlopen", return_value=FakeResponse(b"new")),
            self.assertRaisesRegex(RuntimeError, "re-pin"),
        ):
            bl.load_wiktionary("xx", Path(tmp))


class LatinTest(unittest.TestCase):
    def test_latin(self) -> None:
        self.assertTrue(bl.latin("mulțumesc"))
        self.assertTrue(bl.latin("l'été"))
        self.assertTrue(bl.latin(nfd("café")))
        self.assertFalse(bl.latin("yοu"))  # Greek omicron
        self.assertFalse(bl.latin("таф"))


class ValidityTest(unittest.TestCase):
    def test_evidence(self) -> None:
        v = bl.Validity(
            "en",
            {"the": 900, "rare": 2, "once": 1, "didn't": 5, "brother": 9, "law": 9},
            {"gonna", "in"},
        )
        self.assertEqual(v.why("the"), "edited")
        self.assertEqual(v.why("rare"), "edited")
        self.assertIsNone(v.why("once"))  # one occurrence is no evidence
        self.assertEqual(v.why("gonna"), "wiktionary")
        self.assertEqual(v.why("didn"), "fragment")
        self.assertEqual(v.why("brother-in-law"), "hyphenated")
        self.assertIsNone(v.why("thisis"))
        self.assertIsNone(v.why("the-the"))  # stutters
        self.assertIsNone(v.why("i-in"))
        self.assertIsNone(v.why("in-a"))  # one-letter parts only in clitic languages

    def test_compounds_and_vocatives(self) -> None:
        de = bl.Validity("de", {"kredit": 5, "karte": 5, "betrug": 5, "ich": 9, "bin": 9}, set())
        self.assertEqual(de.why("kreditkarte"), "compound")
        self.assertEqual(de.why("kartenbetrug"), "compound")  # linker n
        self.assertIsNone(de.why("kreditkartenbetrug"))  # one level only
        self.assertIsNone(de.why("ichbin"))  # parts too short: a glued pair
        en = bl.Validity("en", {"credit": 5, "cards": 5}, set())
        self.assertIsNone(en.why("creditcards"))
        ro = bl.Validity(
            "ro",
            {"tip": 5, "locotenent": 5, "târfă": 3, "urmați": 4, "mă": 9, "m": 0, "a": 9},
            set(),
        )
        self.assertEqual(ro.why("tipule"), "vocative")
        self.assertEqual(ro.why("locotenente"), "vocative")
        self.assertEqual(ro.why("târfo"), "vocative")
        self.assertEqual(ro.why("urmați-mă"), "hyphenated")
        self.assertEqual(ro.why("m-a"), "hyphenated")


class BlendTest(unittest.TestCase):
    def test_fix_bare_diacritics(self) -> None:
        sub = {
            "dupa": 30.0,
            "după": 70.0,
            "fata": 50.0,
            "fată": 10.0,
            "sa": 40.0,
            "să": 60.0,
            "unic": 5.0,
        }
        ref = {"dupa": 1, "după": 99, "fata": 1, "fața": 99, "sa": 30, "să": 70, "unic": 9}
        out, fixed = bl.fix_bare_diacritics(sub, ref, protect={"fata"})
        self.assertEqual(fixed, 1)
        self.assertAlmostEqual(out["dupa"], 1.0)
        self.assertAlmostEqual(out["după"], 99.0)
        self.assertEqual((out["fata"], out["sa"], out["să"], out["unic"]), (50.0, 40.0, 60.0, 5.0))
        self.assertAlmostEqual(sum(out.values()), sum(sub.values()))

    def test_blend_entries(self) -> None:
        subtitles = [
            ("you", 600),
            ("the", 300),
            ("thisis", 50),
            ("kayak", 40),
            ("gonna", 10),
            ("rare", 1),
        ]
        news = [
            ("the", 500),
            ("The", 100),
            ("kayak", 2),
            ("senate", 300),
            ("you", 98),
            ("didn't", 0),
            ("таф", 9),
            ("â", 9),
        ]
        wiki = [("the", 400), ("senate", 100), ("thisis", 1)]
        entries, stats = bl.blend_entries(
            subtitles,
            [news, wiki],
            {"gonna"},
            "en",
            subtitle_weight=0.5,
            min_ppm=0.0,
            max_entries=10,
        )
        words = [w for w, _ in entries]
        self.assertEqual(words, ["the", "you", "senate", "kayak", "gonna"])
        self.assertNotIn("thisis", words)  # one edited occurrence, no Wiktionary entry
        self.assertNotIn("rare", words)
        self.assertNotIn("таф", words)  # not Latin
        self.assertNotIn("â", words)  # one letter, not in the subtitles
        # the: 0.5 * 300/1001 + 0.5 * 1000/1519 (The merged) -> per million x COUNT_SCALE
        self.assertEqual(
            entries[0][1], round((0.5 * 300 / 1001 + 0.5 * 1000 / 1519) * 1e6 * bl.COUNT_SCALE)
        )
        self.assertEqual(entries, sorted(entries, key=lambda wc: (-wc[1], wc[0])))
        self.assertEqual(stats.why, {"edited": 4, "wiktionary": 1})
        self.assertEqual(stats.invalid, 4)
        capped, cstats = bl.blend_entries(
            subtitles,
            [news, wiki],
            {"gonna"},
            "en",
            subtitle_weight=0.5,
            min_ppm=0.0,
            max_entries=2,
        )
        self.assertEqual(capped, entries[:2])
        self.assertEqual(cstats.dropped_cap, 3)

    def test_blend_build_end_to_end(self) -> None:
        sub = "dupa 30\ndupă 70\nși 100\nthisis 9\n".encode()
        words = "1\tDupă\t99\n2\tdupa\t1\n3\tși\t300\n4\tşi\t5\n".encode()
        tgz = tarball("ron_wikipedia_2021_1M", {"ron_wikipedia_2021_1M-words.txt": words})
        corpus = corpus_for("ron_wikipedia_2021_1M", tgz)
        kaikki = gzip.compress((kaikki_line("după") + "\n").encode())
        wsrc = bl.WiktionarySource(
            "Romanian", hashlib.sha256(kaikki).hexdigest(), len(kaikki), "2026-12-07"
        )
        languages = {"languages": [{"code": "ro", "lexicon": True}]}

        def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
            return FakeResponse(tgz if "wortschatz" in request.full_url else kaikki)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = source_for("ro", sub)
            (root / "s" / src.path).parent.mkdir(parents=True)
            (root / "s" / src.path).write_bytes(sub)
            (root / "languages.json").write_text(json.dumps(languages))
            with (
                mock.patch.dict(bl.SOURCES, {"ro": src}, clear=True),
                mock.patch.dict(bl.LEIPZIG, {"ro": (corpus,)}, clear=True),
                mock.patch.dict(bl.WIKTIONARY, {"ro": wsrc}, clear=True),
                mock.patch.object(bl, "BLEND", ("ro",)),
                mock.patch.object(bl, "MIN_PPM", 0.0),
                mock.patch("urllib.request.urlopen", side_effect=urlopen),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                manifest = bl.build(root / "out", root / "s", root / "languages.json")
                first = {p.name: p.read_bytes() for p in (root / "out").iterdir()}
                bl.build(root / "out", root / "s", root / "languages.json")
                second = {p.name: p.read_bytes() for p in (root / "out").iterdir()}
        self.assertEqual(first, second)
        entries = read_tsv_gz_bytes(first["ro.tsv.gz"])
        # dupa keeps its 1% share of the group and, once in edited text, is no word; și counts
        # the cedilla şi; thisis is no word
        self.assertEqual([w for w, _ in entries], ["și", "după"])
        self.assertEqual(manifest["ro"]["blend"]["leipzig"], ["ron_wikipedia_2021_1M"])
        self.assertEqual(manifest["ro"]["source_file"], "content/2018/ro/ro_full.txt")
        credits = first["CREDITS.md"].decode()
        for needle in (
            "Leipzig",
            "CC BY 4.0",
            "kaikki.org",
            "ron_wikipedia_2021_1M",
            corpus.sha256,
            wsrc.sha256,
        ):
            self.assertIn(needle, credits)
        self.assertIn("ro diacritics fixed 1", stdout.getvalue())


class RepositoryLexiconTest(unittest.TestCase):
    """Checks the committed shared/lexicon outputs against the manifest and the rules."""

    def setUp(self) -> None:
        manifest_path = LEXICON_DIR / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("shared/lexicon not built")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def test_every_lexicon_language_is_mapped_and_built(self) -> None:
        languages = json.loads(LANGUAGES_JSON.read_text(encoding="utf-8"))
        codes = bl.lexicon_codes(languages)
        self.assertEqual(list(self.manifest), codes)
        self.assertNotIn("zh", codes)
        for code in codes:
            self.assertEqual(self.manifest[code]["source_file"], bl.SOURCES[code].path)

    def test_files_match_manifest_and_rules(self) -> None:
        for code, meta in self.manifest.items():
            with self.subTest(code=code):
                path = LEXICON_DIR / f"{code}.tsv.gz"
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["sha256"])
                entries = read_tsv_gz(path)
                self.assertEqual(len(entries), meta["entries"])
                self.assertEqual(sum(c for _, c in entries), meta["total_count"])
                self.assertEqual(len({w for w, _ in entries}), len(entries))
                self.assertEqual(entries, sorted(entries, key=lambda wc: (-wc[1], wc[0])))
                self.assertLessEqual(len(entries), bl.MAX_ENTRIES)
                for word, count in entries:
                    self.assertGreaterEqual(count, max(bl.MIN_COUNT, meta["min_count"]))
                    self.assertTrue(bl.is_word(word), word)
                    self.assertEqual(bl.normalise(word, code), word)
                if code == "ro":
                    self.assertFalse(any(ch in "şţŞŢ" for w, _ in entries for ch in w))
                if code in bl.BLEND:
                    self.assertEqual(meta["blend"]["leipzig"], [lc.name for lc in bl.LEIPZIG[code]])
                    self.assertEqual(meta["blend"]["wiktionary"], bl.WIKTIONARY[code].sha256)


if __name__ == "__main__":
    unittest.main()
