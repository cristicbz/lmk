#!/usr/bin/env python3
"""Build the word-frequency lexicons in shared/lexicon/ from FrequencyWords, blended with
edited text (Leipzig Corpora Collection) and filtered by validity (Wiktionary via kaikki.org).

Sources:
* Hermit Dave's FrequencyWords (OpenSubtitles 2018 word counts, the `<lang>_full.txt` lists),
  pinned to one upstream commit, CC BY-SA 4.0: every language.
* For the languages in BLEND (en es fr de pt it ro pl): the word lists of Leipzig Corpora
  Collection news / Wikipedia (/ web) corpora (CC BY 4.0), pinned by the sha256 of their
  tarballs, and the Wiktionary extracts of kaikki.org (CC BY-SA 4.0), pinned by sha256.
  See `blend_entries` for the rule. The other languages are FrequencyWords only.
The output is CC BY-SA 4.0 (see shared/lexicon/CREDITS.md).

For every language in shared/languages.json with "lexicon": true this writes

    shared/lexicon/<code>.tsv.gz   lines "word\\tcount\\n", count desc, then word asc
    shared/lexicon/manifest.json   {code: {source_file, min_count, entries, total_count, sha256[, blend]}}
    shared/lexicon/CREDITS.md      attribution, commit, license, transformation

and prints a validation report (per-language stats, top words, probe words).

Stdlib only. Raw upstream files (~340 MB of FrequencyWords, ~4 GB of Leipzig tarballs of which
only the word lists are kept, ~1 GB of kaikki extracts) are downloaded into a scratch directory
under `build/`, checked against their pins, and only ever parsed as text. kaikki.org serves only
its latest extract, so a rebuild after it changed fails the pin: the derived Wiktionary word
sets are cached in the scratch directory (keep them to rebuild), or update WIKTIONARY (the error
gives the new sha256 and size; the output changes).
The output is deterministic (gzip mtime 0), so re-running gives identical bytes.

Usage:
    python3 -I tools/build_lexicon.py [--out DIR] [--scratch DIR] [--languages PATH]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import itertools
import json
import math
import sys
import tarfile
import unicodedata
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

UPSTREAM_REPO = "https://github.com/hermitdave/FrequencyWords"
UPSTREAM_COMMIT = "525f9b560de45753a5ea01069454e72e9aa541c6"
RAW_BASE = f"https://raw.githubusercontent.com/hermitdave/FrequencyWords/{UPSTREAM_COMMIT}/"
USER_AGENT = "lmk-build-lexicon"
MIN_COUNT = 3
# Size: words of at least MIN_PPM per million (of the language's normalised word count), at
# most MAX_ENTRIES per language. 0.02 ppm keeps most of the coverage of the full lists (Tatoeba
# and FLEURS out-of-lexicon rate en 1.2 -> 0.6 %, ro 2.2 -> 0.3 %, vs the old 50k lists) and drops
# their long tail of misspellings and one-off names; the cap bounds the agglutinative languages
# (fi, hu, tr) whose lists reach MIN_COUNT first. The device search proposes only the most
# frequent words (lmk_search::lexcands::SEARCH_WORDS); the rest inform the autocorrect gates.
MIN_PPM = 0.02
MAX_ENTRIES = 300_000
DOWNLOAD_TIMEOUT_S = 60

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "shared" / "lexicon"
DEFAULT_LANGUAGES = REPO_ROOT / "shared" / "languages.json"
DEFAULT_SCRATCH = REPO_ROOT / "build" / f"lmk-lexicon-src-{UPSTREAM_COMMIT[:12]}"


@dataclass(frozen=True)
class Source:
    """One upstream file, pinned by its git blob id at UPSTREAM_COMMIT."""

    upstream: str  # upstream language directory, e.g. "pt" (European) vs "pt_br"
    blob_sha1: str  # `git ls-tree` object id at UPSTREAM_COMMIT
    size: int  # bytes

    @property
    def path(self) -> str:
        return f"content/2018/{self.upstream}/{self.upstream}_full.txt"


# Our language code -> upstream file. Every mapping is the identity at this commit:
# Norwegian is "no" upstream (Bokmål-dominated subtitles; there is no nb/nn split) and
# "pt" is European Portuguese ("pt_br" is the Brazilian list, not used).
SOURCES: dict[str, Source] = {
    "en": Source("en", "05ccf20cd2e3789ddb849b14f0374aa089d90cc5", 19977552),
    "fr": Source("fr", "285512f0bd3a407d66f6eb9aa667cc02e4bddbda", 10161151),
    "de": Source("de", "3cf3e8dab323da161e41d7c13869c839d52e66e8", 17479451),
    "es": Source("es", "e0cdaef0ed4ea0e221020712635ec06f4a66896d", 14547688),
    "it": Source("it", "51e907a007f20df41048c820bad73e95c44895ca", 9677728),
    "pt": Source("pt", "f3b8f1a4eb85c4b3a88afdb70847471903bbb25c", 9531379),
    "ro": Source("ro", "b25268ef8577e05126d560b1c0f56e7dcbc23656", 15199764),
    "pl": Source("pl", "a4a587c151c789d9f3a0a90e9e5dc4d911d0b1e5", 19211289),
    "nl": Source("nl", "4c07a1d6b15a41d71d2e3932d0bcb776e94c664f", 15457399),
    "sv": Source("sv", "d0a7293acc9755077a1c119ef8c5ba65779fb6a7", 12777666),
    "da": Source("da", "a45859616bca27e3478469636d66a2cd374ec829", 9581891),
    "no": Source("no", "38edae3328e79c09fe7698203e5abb901557076c", 7634642),
    "fi": Source("fi", "dc8b2d98290bc9949ab961fd4014be7cc2348db7", 38799181),
    "cs": Source("cs", "ec8a1ec2aa6d5562624e7c063da169a1aeaea537", 21922397),
    "sk": Source("sk", "8e696190b54042dd91ffcee5ab71006c9da52c1d", 9322984),
    "hu": Source("hu", "cb1d886265f87324314431a4deddf632ef6dbcd5", 46693881),
    "tr": Source("tr", "a57a6d386ac8cafcd39eca82968877ad222ceac1", 29715432),
    "hr": Source("hr", "ca5c819a451dbee96b09e9346d5f9a7c74e7f8f9", 18376088),
    "sl": Source("sl", "7462fa798c4a6c4112f7200b07f82bb2226cfc02", 10054783),
    "et": Source("et", "defc33918ffaf5dbaa7e6b6afdcfec0e4c4f194c", 13767884),
    "lt": Source("lt", "989b2836e6f3c2e1cc8f33d16849c52ca96d580d", 4005471),
    "ca": Source("ca", "6419d64af81a7f0fc4e87f914ddb13e3228c680d", 810300),
}

# ---------------------------------------------------------------- blended lexicon sources

LEIPZIG_BASE = "https://downloads.wortschatz-leipzig.de/corpora/"
KAIKKI_BASE = "https://kaikki.org/dictionary/"
# Frequency = SUBTITLE_WEIGHT x the FrequencyWords share + the rest x the edited-text share
# (both per million words). 0.85 keeps the conversational ranking (Tatoeba and the eval corpus's
# messages score the same or better than with subtitles alone) while written words (FLEURS) gain.
SUBTITLE_WEIGHT = 0.85
# A word is valid when edited text has it this many times (pooled corpora), or Wiktionary has it.
EDITED_MIN_COUNT = 2
# Blended counts are written as integer pseudo-counts: per million words x COUNT_SCALE.
COUNT_SCALE = 1000
# Romanian subtitles often drop diacritics (dupa for după): a diacritic-free word that is no
# Wiktionary word and has less than RO_BARE_MAX_SHARE of its diacritics-folded group in Romanian
# Wikipedia (at least RO_BARE_MIN_GROUP occurrences) keeps only that share of the group's
# subtitle mass; the rest goes to the other spellings.
RO_BARE_MAX_SHARE = 0.1
RO_BARE_MIN_GROUP = 5
RO_BARE_REFERENCE = "ron_wikipedia_2021_1M"
RO_FOLD = str.maketrans({"ă": "a", "â": "a", "î": "i", "ș": "s", "ț": "t"})
# Languages that write compounds closed (Kreditkarte): a long word made of two valid words is valid.
CLOSED_COMPOUNDS = frozenset({"de", "nl", "sv", "da", "no"})
COMPOUND_LINKERS = ("", "s", "es", "n", "en", "e", "er")
# Languages whose hyphenated clitics have one-letter parts (pt diz-o, fr va-t-en, ro m-a).
ONE_LETTER_PARTS = frozenset({"pt", "fr", "ro", "es", "it"})
RO_CONSONANTS = frozenset("bcdfghjklmnpqrsștțvwxz")
# kaikki sense tags that make a Wiktionary entry no evidence of a real word, and form tags too.
WIKT_BAD_SENSE = frozenset(
    {
        "misspelling",
        "pronunciation-spelling",
        "eye-dialect",
        "nonstandard",
        "proscribed",
        "obsolete",
        "archaic",
        "dated",
        "abbreviation",
        "initialism",
        "acronym",
        "clipping",
        "alt-of",
    }
)
WIKT_SKIP_FORM = WIKT_BAD_SENSE | {
    "table-tags",
    "inflection-template",
    "class",
    "romanization",
    "error-unknown-tag",
    "alternative",
    "Internet",
}
WIKT_FORMAT = 1  # bump when wiktionary_words changes (invalidates the cached word sets)


@dataclass(frozen=True)
class LeipzigCorpus:
    """One Leipzig Corpora Collection download (`<name>.tar.gz`), pinned by sha256; only its
    `<name>-words.txt` (id, word, count) is used."""

    name: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"{LEIPZIG_BASE}{self.name}.tar.gz"

    @property
    def member(self) -> str:
        return f"{self.name}-words.txt"


@dataclass(frozen=True)
class WiktionarySource:
    """A kaikki.org per-language extract of English Wiktionary (JSON lines, gzip)."""

    language: str  # kaikki.org language name, e.g. "Romanian"
    sha256: str
    size: int
    date: str  # when the pinned extract was downloaded

    @property
    def url(self) -> str:
        return f"{KAIKKI_BASE}{self.language}/kaikki.org-dictionary-{self.language}.jsonl.gz"


def _lc(name: str, sha256: str, size: int) -> LeipzigCorpus:
    return LeipzigCorpus(name, sha256, size)


# Edited text per language: the newest 1M-sentence news corpus and Wikipedia. Portuguese uses the
# European web corpus instead of news (Leipzig's por_news is Brazilian: fato, equipe, ônibus);
# Romanian two news years and no web corpus (ron-ro_web is mostly written without diacritics).
LEIPZIG: dict[str, tuple[LeipzigCorpus, ...]] = {
    "en": (
        _lc(
            "eng_news_2025_1M",
            "7cad9136013d27b6230841558d19c5ab39b18c502dce8ccd3a821fdf74b4081b",
            291283406,
        ),
        _lc(
            "eng_wikipedia_2016_1M",
            "42cc4e689b93a320151fa4378572db9d6c5a5eee6e13c966fdefe77954d6596d",
            267337192,
        ),
    ),
    "es": (
        _lc(
            "spa_news_2024_1M",
            "4666b54caad54cd46cdfea80e7cb727663b220c2ead871b4ccf6285df0599090",
            291477587,
        ),
        _lc(
            "spa_wikipedia_2021_1M",
            "d4fc33f8cb079a3a2dc9edaec8cdd062b9fba5a36f7fa5af9488a945a8f629c8",
            251365865,
        ),
    ),
    "fr": (
        _lc(
            "fra_news_2024_1M",
            "907eed297ab7b5fbe0ea87105084899158f660890e87f121b2a24eb9853a6467",
            254354448,
        ),
        _lc(
            "fra_wikipedia_2021_1M",
            "73eadebaa2fe3600ebf4e41bac5241e821d7baa4c9906afc11969fb6c8aaec86",
            214657396,
        ),
    ),
    "de": (
        _lc(
            "deu_news_2025_1M",
            "2c55dbe53158bb06c323bfa30407972c219c70a643bbad50cc6b08221fa34e7a",
            226204187,
        ),
        _lc(
            "deu_wikipedia_2021_1M",
            "d5eb95fe71010a88d69ba408a4016f67a3a219e1a63cade652593abf33010aba",
            206734187,
        ),
    ),
    "pt": (
        _lc(
            "por-pt_web_2015_1M",
            "362960b9176f6a1185aa86d5ee642b3e644c05df5181c810754be50af70d504a",
            265546940,
        ),
        _lc(
            "por_wikipedia_2021_1M",
            "9668811a0aa0bf5ec64be1156687d33534c437b8e6633c97606e21d076d89bdf",
            233846434,
        ),
    ),
    "it": (
        _lc(
            "ita_news_2024_1M",
            "90ed9f839c50de9a58a7f1772516891d6721c92f4b863560bd26a480d7717e30",
            261325052,
        ),
        _lc(
            "ita_wikipedia_2021_1M",
            "e934b9ad62a4d79a9d48e3d903b5c32d8d279ac8f67938acc17aadb0782c2104",
            245050120,
        ),
    ),
    "ro": (
        _lc(
            "ron_news_2024_1M",
            "1d1b5ddeecc00d60f573750655ed9befb52ef44fcda58095d02f4dd1ead452d2",
            256146022,
        ),
        _lc(
            "ron_news_2022_1M",
            "17f9fda1b39152bdd637a76485a0065844b5c2f30c22b6358d046e70e2265fe6",
            253417065,
        ),
        _lc(
            "ron_wikipedia_2021_1M",
            "b8a882387128848a3c1273cd1dd3ba644780298686abcab5d8f425a6b82755ea",
            235481954,
        ),
    ),
    "pl": (
        _lc(
            "pol_news_2024_1M",
            "60f79d00b23afbeb48e9350937cb9c748b73d9a9ff6e7a06ea5197adca58762d",
            196823241,
        ),
        _lc(
            "pol_wikipedia_2021_1M",
            "2dc5ece8c6eb6257ca9a6f591dc4aac7b6945d1d7054c35ff0330bd1da8ae92d",
            193837371,
        ),
    ),
}

_KAIKKI_DATE = "2026-12-07"
WIKTIONARY: dict[str, WiktionarySource] = {
    "en": WiktionarySource(
        "English",
        "4d03b6cba283744756c57ff661c2c6cbfe34fcf8ff513a966576cf7d97e91a99",
        534186395,
        _KAIKKI_DATE,
    ),
    "es": WiktionarySource(
        "Spanish",
        "b25cd18584e510c516e4c9afac42a87e5acfd6bc1a13ea96a94057899521a427",
        102536460,
        _KAIKKI_DATE,
    ),
    "fr": WiktionarySource(
        "French",
        "224fce45865bad43c4f43f11d0f6fc84e044ffda8407c549609639cfc7d38cc7",
        59206544,
        _KAIKKI_DATE,
    ),
    "de": WiktionarySource(
        "German",
        "e16ea346863a1d0bc9e0533f83015b3847ec8b0a065ad2620b76a19bb005b520",
        99294210,
        _KAIKKI_DATE,
    ),
    "pt": WiktionarySource(
        "Portuguese",
        "0db87ddd508032c4e986fe818826801c9b167b2ee4f8315763166f0fa4014480",
        60132567,
        _KAIKKI_DATE,
    ),
    "it": WiktionarySource(
        "Italian",
        "edfb787898b80c6ed20db5601741c8d42ad6f59c1c618e396ab34c702a448b63",
        76647674,
        _KAIKKI_DATE,
    ),
    "ro": WiktionarySource(
        "Romanian",
        "820a084160beef8856a268ebdc9488ba2a7f2c1aa62d18fb9484a006f0c0b652",
        39931394,
        _KAIKKI_DATE,
    ),
    "pl": WiktionarySource(
        "Polish",
        "c620e7fc1fe4287720cbb72939e5fa0e4cd95797c1719a5c480b16de5d959bd0",
        89394855,
        _KAIKKI_DATE,
    ),
}
# Languages built by the blend (edited text + Wiktionary); the others are FrequencyWords only.
# (All Latin-script languages: blend_entries keeps Latin-script words only.)
BLEND: tuple[str, ...] = tuple(c for c in LEIPZIG if c in WIKTIONARY)

# Words whose rank/count the validation report prints.
PROBES: dict[str, tuple[str, ...]] = {
    "en": (
        # common misspellings
        "wierd",
        "seperate",
        "definately",
        "recieve",
        "occured",
        "untill",
        "beleive",
        "goverment",
        "enviroment",
        "becuase",
        "tommorow",
        "neccessary",
        "alot",
        "thier",
        # real words
        "weird",
        "separate",
        "definitely",
        "receive",
        "occurred",
        "until",
        "kayak",
        "fjord",
        "meat",
        # typos the full lists hold (autocorrect: typo_ppm)
        "teh",
        "jsut",
        "probly",
        "thier",
        # subtitle artefacts: a glued pair, an OCR error, a stutter
        "thisis",
        "iike",
        "y-you",
        # rare real words
        "archipelagos",
        "sandbars",
        "influencers",
    ),
    "ro": (
        "mulțumesc",
        "multumesc",
        "după",
        "dupa",
        "și",
        "si",
        "ești",
        "esti",
        "fata",
        "scumpesc",
        "scopesc",
        "tipule",
    ),
    "it": ("ti",),
    "es": ("voy",),
    "pl": ("może", "moze"),
    "de": ("ich", "hunger", "lhr", "kreditkartenbetrug"),
}

APOSTROPHES = frozenset("'’")  # ' and ’
HYPHENS = frozenset("-")
TURKIC = frozenset({"tr", "az"})
# Legacy Romanian cedilla letters -> correct comma-below letters.
RO_COMMA_BELOW = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})


# ---------------------------------------------------------------- normalisation


def lowercase(word: str, code: str) -> str:
    """Lowercase; upstream is lowercase except for a few dotted capital İ."""
    if code in TURKIC:
        word = word.replace("I", "ı")
    # str.lower() maps İ to "i" + U+0307 COMBINING DOT ABOVE; the plain i is wanted.
    return word.replace("İ", "i").lower()


def normalise(word: str, code: str) -> str:
    """NFC, lowercase, and (Romanian) cedilla -> comma-below."""
    word = lowercase(unicodedata.normalize("NFC", word), code)
    if code == "ro":
        word = word.translate(RO_COMMA_BELOW)
    return unicodedata.normalize("NFC", word)


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM"  # \p{L} or \p{M}


def is_word(word: str) -> bool:
    """Letters/marks plus internal apostrophes and hyphens.

    A separator (' ’ -) must have a letter or mark on both sides, so words cannot
    start or end with one, and runs like "a--b" are rejected.
    """
    if not word or not _is_letter(word[0]) or not _is_letter(word[-1]):
        return False
    for i, ch in enumerate(word):
        if _is_letter(ch):
            continue
        if ch in APOSTROPHES or ch in HYPHENS:
            if _is_letter(word[i - 1]) and _is_letter(word[i + 1]):
                continue
        return False
    return True


# ---------------------------------------------------------------- parsing / building


def parse_frequency_words(text: str) -> list[tuple[str, int]]:
    """Parse upstream "word count" lines. Raises ValueError on malformed lines."""
    text = text.removeprefix("\ufeff")
    rows: list[tuple[str, int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1].isascii() or not parts[1].isdigit():
            raise ValueError(f"line {lineno}: expected 'word count', got {line!r}")
        rows.append((parts[0], int(parts[1])))
    return rows


@dataclass(frozen=True)
class BuildStats:
    upstream_entries: int
    dropped_chars: int  # entries removed by the character filter
    merged: int  # entries folded into another after normalisation
    dropped_low: int  # merged entries below the count floor (min_count)
    min_count: int  # the count floor: max(MIN_COUNT, MIN_PPM of the normalised total)
    dropped_cap: int  # entries above the floor beyond MAX_ENTRIES


def build_entries(
    rows: Iterable[tuple[str, int]],
    code: str,
    min_count: int = MIN_COUNT,
    min_ppm: float = MIN_PPM,
    max_entries: int = MAX_ENTRIES,
) -> tuple[list[tuple[str, int]], BuildStats]:
    """Normalise, filter, merge duplicates, drop rare entries (below `min_count` or `min_ppm`
    per million of the normalised words), sort, keep the `max_entries` most frequent."""
    merged: dict[str, int] = {}
    upstream = dropped_chars = kept = 0
    for raw, count in rows:
        upstream += 1
        word = normalise(raw, code)
        if not is_word(word):
            dropped_chars += 1
            continue
        kept += 1
        merged[word] = merged.get(word, 0) + count
    total = sum(merged.values())
    floor = max(min_count, math.ceil(min_ppm * total / 1e6))
    entries = [(w, c) for w, c in merged.items() if c >= floor]
    entries.sort(key=lambda wc: (-wc[1], wc[0]))
    above = len(entries)
    del entries[max_entries:]
    stats = BuildStats(
        upstream_entries=upstream,
        dropped_chars=dropped_chars,
        merged=kept - len(merged),
        dropped_low=len(merged) - above,
        min_count=floor,
        dropped_cap=above - len(entries),
    )
    return entries, stats


def to_tsv(entries: Sequence[tuple[str, int]]) -> bytes:
    return "".join(f"{w}\t{c}\n" for w, c in entries).encode("utf-8")


def gzip_deterministic(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(data)
    return buf.getvalue()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ---------------------------------------------------------------- download


def fetch_source(src: Source, scratch: Path) -> bytes:
    """Return the pinned upstream file, from the scratch cache or the network."""
    dest = scratch / src.path
    if dest.is_file():
        cached = dest.read_bytes()
        if git_blob_sha1(cached) == src.blob_sha1:
            return cached
    url = RAW_BASE + src.path
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        data: bytes = response.read(src.size + 1)
    if len(data) != src.size or git_blob_sha1(data) != src.blob_sha1:
        raise RuntimeError(
            f"{url}: got {len(data)} bytes, blob {git_blob_sha1(data)}; "
            f"expected {src.size} bytes, blob {src.blob_sha1}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return data


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


class _HashingReader(io.RawIOBase):
    """A read-only stream that hashes and counts what passes through it."""

    def __init__(self, raw: io.BufferedIOBase) -> None:
        self.raw = raw
        self.sha = hashlib.sha256()
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self.raw.read(len(b))
        n = len(data)
        b[:n] = data
        self.sha.update(data)
        self.size += n
        return n


def read_leipzig_tarball(stream: io.BufferedIOBase, corpus: LeipzigCorpus) -> bytes:
    """The `<name>-words.txt` member of a Leipzig tarball streamed from `stream`; checks the
    tarball's sha256 and size against the pin (the whole stream is read)."""
    reader = _HashingReader(stream)
    words: bytes | None = None
    with tarfile.open(fileobj=io.BufferedReader(reader, 1 << 20), mode="r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.rsplit("/", 1)[-1] == corpus.member:
                f = tar.extractfile(member)
                assert f is not None
                words = f.read()
    while reader.readinto(bytearray(1 << 20)):
        pass
    if reader.size != corpus.size or reader.sha.hexdigest() != corpus.sha256:
        raise RuntimeError(
            f"{corpus.url}: got {reader.size} bytes, sha256 {reader.sha.hexdigest()}; "
            f"expected {corpus.size} bytes, sha256 {corpus.sha256}"
        )
    if words is None:
        raise RuntimeError(f"{corpus.url}: no member {corpus.member}")
    return words


def fetch_leipzig(corpus: LeipzigCorpus, scratch: Path) -> bytes:
    """The corpus's word list, from the scratch cache (`<name>-words.txt` next to a marker with
    the tarball's pinned sha256) or streamed from the network (the tarball is not kept)."""
    dest = scratch / "leipzig" / corpus.member
    marker = dest.with_suffix(".tar-sha256")
    if dest.is_file() and marker.is_file() and marker.read_text().strip() == corpus.sha256:
        return dest.read_bytes()
    request = urllib.request.Request(corpus.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        words = read_leipzig_tarball(response, corpus)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(dest, words)
    write_atomic(marker, corpus.sha256.encode() + b"\n")
    return words


def parse_leipzig_words(text: str) -> list[tuple[str, int]]:
    """Parse Leipzig `id<TAB>word<TAB>count` lines (other lines are skipped)."""
    rows: list[tuple[str, int]] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].isascii() and parts[2].isdigit() and parts[1]:
            rows.append((parts[1], int(parts[2])))
    return rows


def fetch_wiktionary(src: WiktionarySource, scratch: Path) -> Path:
    """The pinned kaikki.org extract (gzip), cached in the scratch directory."""
    dest = scratch / "kaikki" / f"{src.language}-{src.sha256[:12]}.jsonl.gz"
    if dest.is_file() and _sha256_file(dest) == (src.sha256, src.size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    request = urllib.request.Request(src.url, headers={"User-Agent": USER_AGENT})
    with (
        urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response,
        open(tmp, "wb") as out,
    ):
        while chunk := response.read(1 << 20):
            out.write(chunk)
    got = _sha256_file(tmp)
    if got != (src.sha256, src.size):
        tmp.unlink()
        raise RuntimeError(
            f"{src.url}: got sha256 {got[0]}, {got[1]} bytes; pinned {src.sha256}, {src.size} bytes "
            "(kaikki.org serves only its latest extract: re-pin WIKTIONARY, which changes the output)"
        )
    tmp.replace(dest)
    return dest


def wiktionary_words(lines: Iterable[str], code: str) -> set[str]:
    """Normalised words of kaikki.org JSON lines that are evidence of a real word: headwords with
    a sense that is no misspelling / nonstandard / obsolete / alternative spelling, and their
    inflected forms (not alternative or nonstandard ones). Proper names (pos "name") are left
    out: a surname such as Thier would vouch for the misspelling thier."""
    out: set[str] = set()

    def add(w: str) -> None:
        k = normalise(w, code)
        if is_word(k):
            out.add(k)

    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("pos") == "name":
            continue
        word = entry.get("word")
        if not isinstance(word, str) or " " in word:
            continue
        senses = entry.get("senses") or []
        if not any(
            isinstance(s, dict) and not (set(s.get("tags") or []) & WIKT_BAD_SENSE) for s in senses
        ):
            continue
        add(word)
        for form in entry.get("forms") or []:
            if not isinstance(form, dict) or set(form.get("tags") or []) & WIKT_SKIP_FORM:
                continue
            f = form.get("form")
            if isinstance(f, str) and f and " " not in f:
                add(f)
    return out


def load_wiktionary(code: str, scratch: Path) -> set[str]:
    """`wiktionary_words` of the pinned extract, cached as a sorted word list in the scratch
    directory (keyed by the extract's sha256 and WIKT_FORMAT)."""
    src = WIKTIONARY[code]
    cache = scratch / "kaikki" / f"{code}-{src.sha256[:12]}-v{WIKT_FORMAT}.words.gz"
    if cache.is_file():
        return set(gzip.decompress(cache.read_bytes()).decode("utf-8").splitlines())
    path = fetch_wiktionary(src, scratch)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        words = wiktionary_words(f, code)
    write_atomic(
        cache, gzip_deterministic("".join(w + "\n" for w in sorted(words)).encode("utf-8"))
    )
    return words


# ---------------------------------------------------------------- blend


def merge_rows(rows: Iterable[tuple[str, int]], code: str) -> dict[str, int]:
    """Normalise, keep words (`is_word`), merge duplicates."""
    merged: dict[str, int] = {}
    for raw, count in rows:
        word = normalise(raw, code)
        if is_word(word):
            merged[word] = merged.get(word, 0) + count
    return merged


def split_apostrophes(counts: Mapping[str, int]) -> dict[str, int]:
    """FrequencyWords' convention: didn't counts as didn + t (the engine joins the parts)."""
    out: dict[str, int] = {}
    for w, n in counts.items():
        parts = [p for p in w.replace("’", "'").split("'") if p] if ("'" in w or "’" in w) else [w]
        for p in parts:
            out[p] = out.get(p, 0) + n
    return out


def per_million(counts: Mapping[str, float]) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {w: n * 1e6 / total for w, n in counts.items()}


def latin(word: str) -> bool:
    """Every letter is of the Latin script (marks and separators aside)."""
    for ch in word:
        if unicodedata.category(ch)[0] == "L" and not unicodedata.name(ch, "").startswith("LATIN"):
            return False
    return True


def _stutter(parts: Sequence[str]) -> bool:
    """Subtitle stutters: i-i-i, and-and, y-you, w-what."""
    return any(
        a == b or (len(a) < len(b) and b.startswith(a)) for a, b in itertools.pairwise(parts)
    )


class Validity:
    """Is a word real? Evidence: `EDITED_MIN_COUNT` occurrences in edited text (whole tokens),
    Wiktionary, a part of an apostrophe word with such evidence (didn of didn't), and structure:
    a closed compound of two valid words (de), a Romanian vocative of a valid word (tipule,
    locotenente, târfo), a hyphenated word of valid parts that is no stutter (urmați-mă,
    brother-in-law; not i-i-i or y-you)."""

    def __init__(self, code: str, edited: Mapping[str, int], wiktionary: set[str]) -> None:
        self.code = code
        self.edited = edited
        self.wiktionary = wiktionary
        self.fragments: set[str] = set()
        for w in [w for w, n in edited.items() if n >= EDITED_MIN_COUNT] + [w for w in wiktionary]:
            if "'" in w or "’" in w:
                self.fragments.update(p for p in w.replace("’", "'").split("'") if p)

    def word(self, w: str) -> bool:
        return self.edited.get(w, 0) >= EDITED_MIN_COUNT or w in self.wiktionary

    def _base(self, w: str) -> str | None:
        if self.edited.get(w, 0) >= EDITED_MIN_COUNT:
            return "edited"
        if w in self.wiktionary:
            return "wiktionary"
        if w in self.fragments:
            return "fragment"
        if self.code in CLOSED_COMPOUNDS and len(w) >= 8:
            for i in range(4, len(w) - 3):
                a, b = w[:i], w[i:]
                if self.word(b) and any(
                    a.endswith(k) and len(a) - len(k) >= 4 and self.word(a[: len(a) - len(k)])
                    for k in COMPOUND_LINKERS
                ):
                    return "compound"
        if self.code == "ro":
            if len(w) >= 6 and w.endswith("ule") and self.word(w[:-3]):
                return "vocative"
            if len(w) >= 5 and w.endswith("e") and w[-2] in RO_CONSONANTS and self.word(w[:-1]):
                return "vocative"
            if len(w) >= 4 and w.endswith("o") and self.word(w[:-1] + "ă"):
                return "vocative"
        return None

    def why(self, w: str) -> str | None:
        """The evidence that `w` is a word, or None."""
        base = self._base(w)
        if base or "-" not in w:
            return base
        parts = w.split("-")
        one = self.code in ONE_LETTER_PARTS
        if (
            all(parts)
            and not _stutter(parts)
            and all(self._base(p) or (one and len(p) == 1) for p in parts)
        ):
            return "hyphenated"
        return None


def fix_bare_diacritics(
    sub_ppm: Mapping[str, float], reference: Mapping[str, int], protect: set[str]
) -> tuple[dict[str, float], int]:
    """Romanian: move the subtitle mass of diacritic-free misspellings (dupa, esti, multumesc) to
    the correctly written words. A group is the words equal after folding the diacritics; its
    diacritic-free member (unless a Wiktionary word, `protect`: fata, peste, pana) keeps the
    share it has in `reference` (edited text) when that share is below RO_BARE_MAX_SHARE; the
    excess goes to the other members in proportion to their subtitle mass (their reference counts
    when the subtitles have none). Returns the new mass and the number of words fixed."""
    groups: dict[str, list[str]] = {}
    for w in sub_ppm:
        groups.setdefault(w.translate(RO_FOLD), []).append(w)
    ref: dict[str, dict[str, int]] = {}
    for w, n in reference.items():
        ref.setdefault(w.translate(RO_FOLD), {})[w] = n
    out = dict(sub_ppm)
    fixed = 0
    for bare in sorted(groups):
        members = groups[bare]
        if bare not in sub_ppm or bare in protect or bare not in ref:
            continue
        r = ref[bare]
        total = sum(r.values())
        others = {w: n for w, n in r.items() if w != bare}
        if total < RO_BARE_MIN_GROUP or not others or r.get(bare, 0) / total >= RO_BARE_MAX_SHARE:
            continue
        keep = sum(sub_ppm[w] for w in members) * r.get(bare, 0) / total
        excess = sub_ppm[bare] - keep
        if excess <= 0:
            continue
        out[bare] = keep
        fixed += 1
        weights: dict[str, float] = {w: sub_ppm.get(w, 0.0) for w in sorted(others)}
        if not sum(weights.values()):
            weights = {w: float(others[w]) for w in sorted(others)}
        z = sum(weights.values())
        for w, v in weights.items():
            out[w] = out.get(w, 0.0) + excess * v / z
    return out, fixed


@dataclass(frozen=True)
class BlendStats:
    subtitle_words: int  # normalised FrequencyWords words
    edited_words: int  # normalised edited-text words (apostrophes split)
    edited_total: int  # edited-text tokens
    candidates: int  # words at or above MIN_PPM before the validity rule
    invalid: int  # of those, dropped by the validity rule
    added: int  # kept words that FrequencyWords alone (MIN_PPM, MIN_COUNT) did not have
    ro_fixed: int  # Romanian diacritic-free words whose mass moved
    dropped_cap: int
    why: dict[str, int]  # kept words by evidence


def blend_entries(
    subtitle_rows: Iterable[tuple[str, int]],
    edited_rows: Sequence[Iterable[tuple[str, int]]],
    wiktionary: set[str],
    code: str,
    reference_rows: Iterable[tuple[str, int]] | None = None,
    subtitle_weight: float = SUBTITLE_WEIGHT,
    min_ppm: float = MIN_PPM,
    max_entries: int = MAX_ENTRIES,
) -> tuple[list[tuple[str, int]], BlendStats]:
    """The blended lexicon of one language.

    1. Frequency per million words of the subtitles (FrequencyWords) and of the pooled edited
       text (apostrophe words split into their parts like FrequencyWords); Romanian: diacritic
       misspellings fixed with `reference_rows` (`fix_bare_diacritics`).
    2. Blend: subtitle_weight x subtitles + (1 - subtitle_weight) x edited text.
    3. Keep the words of at least `min_ppm` in the Latin script (one-letter words only from the
       subtitles) that `Validity` accepts (edited text or Wiktionary or structure); sort by
       frequency, keep `max_entries`; write per million x COUNT_SCALE as integer counts.
    """
    sub_counts = merge_rows(subtitle_rows, code)
    sub_ppm = per_million(sub_counts)
    edited_whole: dict[str, int] = {}
    for rows in edited_rows:
        for w, n in merge_rows(rows, code).items():
            edited_whole[w] = edited_whole.get(w, 0) + n
    edited = split_apostrophes(edited_whole)
    ed_ppm = per_million(edited)
    ro_fixed = 0
    if code == "ro" and reference_rows is not None:
        reference = split_apostrophes(merge_rows(reference_rows, code))
        sub_ppm, ro_fixed = fix_bare_diacritics(sub_ppm, reference, wiktionary)
    validity = Validity(code, edited_whole, wiktionary)
    w_sub, w_ed = subtitle_weight, 1.0 - subtitle_weight
    blended: dict[str, float] = {}
    for w in set(sub_ppm) | {w for w, n in edited.items() if n >= EDITED_MIN_COUNT}:
        f = w_sub * sub_ppm.get(w, 0.0) + w_ed * ed_ppm.get(w, 0.0)
        if f >= min_ppm:
            blended[w] = f
    sub_total = sum(sub_counts.values())
    sub_floor = max(MIN_COUNT, math.ceil(min_ppm * sub_total / 1e6))
    why: dict[str, int] = {}
    kept: list[tuple[str, int]] = []
    for w, f in blended.items():
        # edited text brings encoding debris (â of â€™, таф, α): a word must be in the Latin
        # script, and a one-letter word needs the subtitles
        if not latin(w) or (len(w) == 1 and sub_counts.get(w, 0) < sub_floor):
            continue
        reason = validity.why(w)
        if reason is None:
            continue
        why[reason] = why.get(reason, 0) + 1
        kept.append((w, max(1, round(f * COUNT_SCALE))))
    kept.sort(key=lambda wc: (-wc[1], wc[0]))
    above = len(kept)
    del kept[max_entries:]
    stats = BlendStats(
        subtitle_words=len(sub_counts),
        edited_words=len(edited),
        edited_total=sum(edited.values()),
        candidates=len(blended),
        invalid=len(blended) - above,
        added=sum(1 for w, _ in kept if sub_counts.get(w, 0) < sub_floor),
        ro_fixed=ro_fixed,
        dropped_cap=above - len(kept),
        why=dict(sorted(why.items())),
    )
    return kept, stats


# ---------------------------------------------------------------- outputs


def lexicon_codes(languages: Mapping[str, object]) -> list[str]:
    langs = languages["languages"]
    assert isinstance(langs, list)
    codes = [str(lang["code"]) for lang in langs if lang.get("lexicon")]
    missing = [c for c in codes if c not in SOURCES]
    if missing:
        raise SystemExit(f"no upstream source mapped for lexicon languages: {missing}")
    return codes


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def credits_markdown(codes: Sequence[str]) -> str:
    rows = "\n".join(f"| `{c}` | `{SOURCES[c].path}` | `{SOURCES[c].blob_sha1}` |" for c in codes)
    blend = [c for c in codes if c in BLEND]
    leipzig_rows = "\n".join(
        f"| `{c}` | `{lc.name}` | `{lc.sha256}` | {lc.size:,} |" for c in blend for lc in LEIPZIG[c]
    )
    wikt_rows = "\n".join(
        f"| `{c}` | {WIKTIONARY[c].language} | `{WIKTIONARY[c].sha256}` | {WIKTIONARY[c].size:,} | "
        f"{WIKTIONARY[c].date} |"
        for c in blend
    )
    blend_list = ", ".join(f"`{c}`" for c in blend)
    return f"""# Lexicon credits

The files `<code>.tsv.gz` in this directory are licensed **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/). They are adapted from the sources below:
the blended languages ({blend_list})
combine all three, the others use FrequencyWords only.

## FrequencyWords (every language)

**FrequencyWords** by Hermit Dave: {UPSTREAM_REPO}

* Upstream commit: `{UPSTREAM_COMMIT}`
  ({UPSTREAM_REPO}/tree/{UPSTREAM_COMMIT})
* Underlying corpus: OpenSubtitles 2018 (OPUS, https://opus.nlpl.eu/OpenSubtitles2018.php;
  P. Lison, J. Tiedemann and M. Kouylekov, "OpenSubtitles2018: Statistical Rescoring of
  Sentence Alignments in Large, Noisy Parallel Corpora", LREC 2018), subtitles from
  http://www.opensubtitles.org/.
* License: upstream content is licensed **CC BY-SA 4.0**; upstream code is MIT.

| code | upstream file | git blob at the commit |
|------|---------------|------------------------|
{rows}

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
{leipzig_rows}

## Wiktionary via kaikki.org (blended languages)

Word validity only (no frequencies): the English Wiktionary (https://en.wiktionary.org/,
by the Wiktionary contributors) as extracted by wiktextract / kaikki.org (T. Ylonen, "Wiktextract:
Wiktionary as Machine-Readable Structured Data", LREC 2022; https://kaikki.org/dictionary/).
License: **CC BY-SA 4.0** (and GFDL).

| code | kaikki.org language | sha256 of the `.jsonl.gz` | bytes | downloaded |
|------|---------------------|---------------------------|-------|------------|
{wikt_rows}

## Transformation (tools/build_lexicon.py)

Common normalisation (every source):

1. Unicode NFC; lowercase (`İ` becomes `i`; Turkish `I` would become `ı`).
2. Romanian only: legacy cedilla `ş ţ Ş Ţ` become comma-below `ș ț Ș Ț`.
3. Keep only words made of letters/marks (Unicode categories L*, M*) plus internal
   apostrophes (`'`, `’`) and hyphens (`-`) that have a letter on both sides. Entries
   with digits, other symbols, or leading/trailing apostrophes or hyphens are dropped
   (for example English `'s`, French `l'`). Merge entries that became identical.

FrequencyWords-only languages: drop counts below `min_count` = the larger of {MIN_COUNT} and
{MIN_PPM} per million of the language's normalised word count; sort by count descending, then
by word; keep the {MAX_ENTRIES:,} most frequent.

Blended languages:

1. Frequency per million words in the subtitles (FrequencyWords) and in the pooled Leipzig
   corpora (apostrophe words split into their parts, as FrequencyWords does: didn't = didn + t).
2. Romanian: a diacritic-free subtitle word (dupa, esti) that is no Wiktionary word and has less
   than {RO_BARE_MAX_SHARE:g} of its diacritics-folded group in `{RO_BARE_REFERENCE}` keeps that share
   of the group's subtitle mass; the rest goes to the other spellings (după, ești).
3. Blend: {SUBTITLE_WEIGHT:g} x subtitles + {1 - SUBTITLE_WEIGHT:g} x edited text.
4. Validity: a word is kept when the Leipzig corpora have it at least {EDITED_MIN_COUNT} times,
   or Wiktionary has it (a headword with a sense that is not a misspelling, nonstandard, obsolete
   or alternative spelling, or an inflected form of one; proper names excluded), or it is a
   part of such an apostrophe word, a closed compound of two valid words (de), a Romanian
   vocative of a valid word, or a hyphenated word of valid parts that is not a stutter
   (i-i-i, y-you). This drops subtitle artefacts (glued pairs such as thisis, OCR errors such
   as lhr for Ihr, sound tags, stutters, character names) and most misspellings.
5. Keep words of at least {MIN_PPM} per million in the Latin script (one-letter words only when
   the subtitles have them); sort by frequency descending, then by word; keep the
   {MAX_ENTRIES:,} most frequent. Counts are per million x {COUNT_SCALE} (integers).

Every file: `word<TAB>count` lines, UTF-8, gzip with mtime 0 (byte-reproducible).

`manifest.json` lists, per code, the FrequencyWords `source_file`, the `min_count` used, the
number of `entries`, their `total_count`, the `sha256` of the `.tsv.gz` file and, for blended
languages, `blend` (the Leipzig corpora, the Wiktionary extract, the subtitle weight).
"""


def build(out: Path, scratch: Path, languages_path: Path) -> dict[str, dict[str, object]]:
    languages = json.loads(languages_path.read_text(encoding="utf-8"))
    codes = lexicon_codes(languages)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}
    report: list[str] = []
    for code in codes:
        src = SOURCES[code]
        raw = fetch_source(src, scratch)
        rows = parse_frequency_words(raw.decode("utf-8"))
        meta: dict[str, object] = {"source_file": src.path}
        if code in BLEND:
            edited = {
                lc.name: parse_leipzig_words(fetch_leipzig(lc, scratch).decode("utf-8", "replace"))
                for lc in LEIPZIG[code]
            }
            entries, bstats = blend_entries(
                rows,
                list(edited.values()),
                load_wiktionary(code, scratch),
                code,
                reference_rows=edited.get(RO_BARE_REFERENCE) if code == "ro" else None,
            )
            meta["min_count"] = math.ceil(MIN_PPM * COUNT_SCALE)
            stats_line = format_blend_stats(bstats)
        else:
            entries, stats = build_entries(rows, code)
            meta["min_count"] = stats.min_count
            stats_line = format_stats(stats)
        gz = gzip_deterministic(to_tsv(entries))
        write_atomic(out / f"{code}.tsv.gz", gz)
        meta.update(
            {
                "entries": len(entries),
                "total_count": sum(c for _, c in entries),
                "sha256": hashlib.sha256(gz).hexdigest(),
            }
        )
        if code in BLEND:
            meta["blend"] = {
                "leipzig": [lc.name for lc in LEIPZIG[code]],
                "wiktionary": WIKTIONARY[code].sha256,
                "subtitle_weight": SUBTITLE_WEIGHT,
                "count_scale": COUNT_SCALE,
            }
        manifest[code] = meta
        report.append(format_report(code, entries, stats_line, len(gz)))
    write_atomic(
        out / "manifest.json",
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    write_atomic(out / "CREDITS.md", credits_markdown(codes).encode("utf-8"))
    print("\n".join(report))
    gz_total = sum((out / f"{c}.tsv.gz").stat().st_size for c in codes)
    print(f"\n{len(codes)} lexicons, {gz_total} bytes gzipped ({gz_total / 2**20:.2f} MiB)")
    return manifest


def format_stats(stats: BuildStats) -> str:
    return (
        f"upstream {stats.upstream_entries}, dropped chars {stats.dropped_chars}, "
        f"merged {stats.merged}, dropped <{stats.min_count} {stats.dropped_low}, "
        f"beyond {MAX_ENTRIES} {stats.dropped_cap}"
    )


def format_blend_stats(stats: BlendStats) -> str:
    why = " ".join(f"{k} {v}" for k, v in stats.why.items())
    return (
        f"blend: subtitle words {stats.subtitle_words}, edited words {stats.edited_words} "
        f"({stats.edited_total} tokens), >= {MIN_PPM} ppm {stats.candidates}, invalid {stats.invalid}, "
        f"new vs subtitles {stats.added}, ro diacritics fixed {stats.ro_fixed}, beyond {MAX_ENTRIES} "
        f"{stats.dropped_cap}; kept by {why}"
    )


def format_report(code: str, entries: Sequence[tuple[str, int]], stats: str, gz_size: int) -> str:
    total = sum(c for _, c in entries)
    lines = [
        (
            f"[{code}] entries={len(entries)} total={total} gz={gz_size} "
            f"({stats}; min count {entries[-1][1] if entries else 0})"
        ),
        "  top10: " + " ".join(f"{w}:{c}" for w, c in entries[:10]),
    ]
    probes = PROBES.get(code)
    if probes:
        rank = {w: (i + 1, c) for i, (w, c) in enumerate(entries)}
        cells = []
        for w in probes:
            if w in rank:
                r, c = rank[w]
                cells.append(f"{w}=#{r}:{c}")
            else:
                cells.append(f"{w}=absent")
        lines.append("  probes: " + " ".join(cells))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--languages", type=Path, default=DEFAULT_LANGUAGES)
    args = parser.parse_args(argv)
    build(args.out, args.scratch, args.languages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
