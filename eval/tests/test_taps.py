import math

import numpy as np
import pytest

from lmk_eval.scoring import spatial_score
from lmk_eval.taps import (
    MAX_KEYS,
    MIN_P,
    ROW_HEIGHT,
    TypingModel,
    client_tap,
    exact_tap,
    literal_of,
    load_layout,
    rng_for,
)


@pytest.fixture(scope="module")
def layout():
    return load_layout()


def centre(layout, ch):
    L = layout.letters
    return L.centres[L.index(ch)]


def probs(tap):
    return {k: math.exp(lp) for k, lp in tap["keys"]}


def test_layout_geometry(layout):
    L = layout.letters
    assert sorted(L.chars) == sorted("qwertyuiopasdfghjklzxcvbnm,.")
    assert np.allclose(centre(layout, "q"), [0.5, 0.5 * ROW_HEIGHT])
    assert np.allclose(centre(layout, "p"), [9.5, 0.5 * ROW_HEIGHT])
    assert np.allclose(centre(layout, "a"), [1.0, 1.5 * ROW_HEIGHT])  # 0.5 gap
    assert np.allclose(centre(layout, "z"), [2.0, 2.5 * ROW_HEIGHT])  # 1.5 shift
    assert np.allclose(centre(layout, "m"), [8.0, 2.5 * ROW_HEIGHT])
    assert np.allclose(centre(layout, ","), [2.0, 3.5 * ROW_HEIGHT])
    assert np.allclose(centre(layout, "."), [8.0, 3.5 * ROW_HEIGHT])


@pytest.mark.parametrize("src", ["touch", "mouse"])
@pytest.mark.parametrize("ch", list("qgkpzm"))
def test_tap_shape_and_normalisation(layout, ch, src):
    rng = np.random.default_rng(1)
    for _ in range(50):
        pt = centre(layout, ch) + rng.normal(0, 0.5, size=2)
        tap = client_tap(layout.letters, pt, src=src)
        assert tap["src"] == src
        keys = tap["keys"]
        assert 1 <= len(keys) <= MAX_KEYS
        lps = [lp for _, lp in keys]
        assert lps == sorted(lps, reverse=True)
        assert all(lp <= 0 for lp in lps)
        assert math.isclose(sum(math.exp(lp) for lp in lps), 1.0, rel_tol=1e-9)
        assert all(math.exp(lp) >= MIN_P for lp in lps)
        assert len({k for k, _ in keys}) == len(keys)


def test_tap_matches_gaussian_formula(layout):
    """At the centre of 'g' the kept keys keep their Gaussian ratios exactly."""
    tap = client_tap(layout.letters, centre(layout, "g"), src="touch")
    p = probs(tap)
    assert tap["keys"][0][0] == "g"
    s = 0.42
    assert math.isclose(p["f"] / p["g"], math.exp(-0.5 / s**2), rel_tol=1e-9)
    assert math.isclose(p["h"] / p["g"], math.exp(-0.5 / s**2), rel_tol=1e-9)
    # 't' is 0.5 left and one row (1.35 units) up; y sigma is 0.42 * 1.35
    ratio = math.exp(-0.5 * ((0.5 / s) ** 2 + (1.35 / (s * 1.35)) ** 2))
    if "t" in p:
        assert math.isclose(p["t"] / p["g"], ratio, rel_tol=1e-9)
    # brute force: full softmax over all letter-layer keys, then filter + renormalise
    L = layout.letters
    d = L.centres - centre(layout, "g")
    w = np.exp(-0.5 * ((d[:, 0] / s) ** 2 + (d[:, 1] / (s * ROW_HEIGHT)) ** 2))
    w /= w.sum()
    kept = {L.chars[i]: w[i] for i in np.argsort(-w)[:MAX_KEYS] if w[i] >= MIN_P}
    z = sum(kept.values())
    assert set(kept) == set(p)
    for k, v in kept.items():
        assert math.isclose(p[k], v / z, rel_tol=1e-9)


def test_mouse_is_sharper(layout):
    pt = centre(layout, "g") + np.array([0.3, 0.1])
    assert len(client_tap(layout.letters, pt, src="mouse")["keys"]) <= len(
        client_tap(layout.letters, pt, src="touch")["keys"])
    assert probs(client_tap(layout.letters, pt, src="mouse"))["g"] > probs(
        client_tap(layout.letters, pt, src="touch"))["g"]


def test_max_eight_keys_between_keys(layout):
    # a point between many keys still yields at most 8 keys
    pt = np.array([5.0, 1.0 * ROW_HEIGHT])
    tap = client_tap(layout.letters, pt, src="touch")
    assert len(tap["keys"]) <= MAX_KEYS


def test_uppercase_keys(layout):
    m = TypingModel(layout, sigma_true=0.4, p_longpress=0.0)
    tap, info = m.tap_char("Z", rng_for(0, "x"))
    assert info["how"] == "spatial"
    for k, _ in tap["keys"]:
        assert k in (",", ".") or k.isupper()
    # ',' keys stay ',' under shift (z sits above ',')
    pt = centre(layout, "z") + np.array([0.0, 0.8])
    tap = client_tap(layout.letters, pt, upper=True)
    assert "," in probs(tap)


def test_determinism(layout):
    m = TypingModel(layout, sigma_true=0.55)
    a = m.type_word("Straße", rng_for(7, "de", 1, 2))
    b = m.type_word("Straße", rng_for(7, "de", 1, 2))
    c = m.type_word("Straße", rng_for(8, "de", 1, 2))
    assert a == b
    assert a != c


def test_noise_level_controls_errors(layout):
    def acc(sigma):
        m = TypingModel(layout, sigma_true=sigma)
        rng = rng_for(0, "acc", sigma)
        word = "thequickbrownfoxjumpsoverthelazydog" * 10
        taps, _ = m.type_word(word, rng)
        return np.mean([a == b for a, b in zip(literal_of(taps), word)])

    a0, a3, a55 = acc(1e-6), acc(0.30), acc(0.55)
    assert a0 == 1.0
    assert a0 > a3 > a55 > 0.4


def test_accents_longpress_and_fold(layout):
    always = TypingModel(layout, p_longpress=1.0)
    never = TypingModel(layout, sigma_true=1e-6, p_longpress=0.0)
    rng = rng_for(0, "acc")
    assert always.tap_char("é", rng) == (exact_tap("é"), {"how": "longpress"})
    assert always.tap_char("Ș", rng) == (exact_tap("Ș"), {"how": "longpress"})
    tap, info = never.tap_char("é", rng)
    assert info["how"] == "folded" and tap["src"] == "touch" and tap["keys"][0][0] == "e"
    assert all(k in "qwertyuiopasdfghjklzxcvbnm,." for k, _ in tap["keys"])
    tap, info = never.tap_char("Ł", rng)
    assert info["how"] == "folded" and tap["keys"][0][0] == "L"
    tap, info = never.tap_char("ß", rng)
    assert info["how"] == "folded" and tap["keys"][0][0] == "s"


def test_longpress_probability(layout):
    m = TypingModel(layout, p_longpress=0.5)
    rng = rng_for(3, "lp")
    hows = [m.tap_char("ą", rng)[1]["how"] for _ in range(2000)]
    frac = hows.count("longpress") / len(hows)
    assert 0.45 < frac < 0.55
    assert set(hows) == {"longpress", "folded"}


def test_non_letters_are_exact(layout):
    m = TypingModel(layout)
    rng = rng_for(0)
    for ch in "3'’-@":
        tap, info = m.tap_char(ch, rng)
        assert tap == {"keys": [[ch, 0.0]], "src": "exact"} and info["how"] == "exact"


def test_literal_of(layout):
    taps = [exact_tap("a"), {"keys": [["b", -0.1], ["v", -2.4]], "src": "touch"}]
    assert literal_of(taps) == "ab"


def test_reference_spatial_score():
    t = lambda *kv: {"keys": [list(x) for x in kv], "src": "touch"}  # noqa: E731
    taps = [t(("t", -0.1), ("r", -2.5)), t(("e", -0.2), ("w", -1.8))]
    assert math.isclose(spatial_score("tea", taps), -0.3)  # free tail completion
    assert math.isclose(spatial_score("the", taps), -0.1 - 5.0)  # 't' + extra tap
    assert math.isclose(spatial_score("Te", taps), -0.3 - 2.0)  # case penalty
    assert math.isclose(spatial_score("té", taps), -0.3 - 1.5)  # accent penalty
    assert math.isclose(spatial_score("et", taps), -5.0 - 0.2)  # extra tap + 'e', free 't'
    assert math.isclose(spatial_score("et", taps, {"transpose": -1.0}), -1.0 - 0.1 - 0.2)
    assert math.isclose(spatial_score("rw", taps), -2.5 - 1.8)  # alternative keys
