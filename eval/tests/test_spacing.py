"""Space-bar press generators, touch model v2 (mirrors `lmk-ime/src/taps.rs`), and
spacing metric segmentation / accounting."""

import math

import numpy as np
import pytest

from lmk_eval.spacing import (
    SpaceNoise,
    ThumbSim,
    affected,
    build_sentence,
    lcs_matched,
    segment,
)
from lmk_eval.taps import ROW_HEIGHT, TouchV2, load_layout, on_space_bar, posterior_tap, touch_posterior


@pytest.fixture(scope="module")
def layout():
    return load_layout()


def test_space_bar_geometry(layout):
    b = layout.space_bar
    assert (b.x0, b.x1) == (3.5, 7.5)
    assert b.y0 == pytest.approx(3 * ROW_HEIGHT) and b.y1 == pytest.approx(4 * ROW_HEIGHT)
    assert on_space_bar(layout, np.array([5.0, 3.5 * ROW_HEIGHT]))
    assert on_space_bar(layout, np.array([5.0, 9.0]))  # below the keyboard: still the bar
    assert not on_space_bar(layout, np.array([5.0, 2.9 * ROW_HEIGHT]))
    assert not on_space_bar(layout, np.array([8.0, 3.5 * ROW_HEIGHT]))  # the '.' key


@pytest.mark.parametrize("x,y,ls,best,lb", [
    # TouchV2 + tilt 0.2 reference values
    (6, 3.05, -2.502522393804557, "b", -0.17082794845980476),
    (4.2, 3.3, -0.7462372143435896, "c", -0.8585826295935941),
    (6.5, 2.8, -4.921888412573613, "b", -0.5542083903832626),
    (5, 3.6, -0.10694877137506942, "v", -2.3134013076814552),
])
def test_touch_v2_matches_the_client(layout, x, y, ls, best, lb):
    ll, s = touch_posterior(layout, np.array([x, y * ROW_HEIGHT]), TouchV2(tilt=0.2))
    assert s == pytest.approx(ls, abs=1e-9)
    i = int(np.argmax(ll))
    assert layout.letters.chars[i] == best and ll[i] == pytest.approx(lb, abs=1e-9)
    assert math.exp(s) + np.exp(ll).sum() == pytest.approx(1.0)


def test_posterior_tap_is_letters_given_a_letter(layout):
    tap, ls = posterior_tap(layout, np.array([6.0, 3.05 * ROW_HEIGHT]), TouchV2())
    assert tap["keys"][0][0] == "b"
    assert sum(math.exp(lp) for _, lp in tap["keys"]) == pytest.approx(1.0)
    assert 0.0 < math.exp(ls) < 0.5


@pytest.mark.parametrize("gen", ["iso", "thumbs"])
def test_generators_are_deterministic_and_segment(layout, gen):
    sent = "I was thinking about this and that, then I left."
    a = build_sentence(layout, sent, "sloppy", 3, "en", 0, 0.5, SpaceNoise(), gen, ThumbSim())
    b = build_sentence(layout, sent, "sloppy", 3, "en", 0, 0.5, SpaceNoise(), gen, ThumbSim())
    assert a.words == b.words == ["I", "was", "thinking", "about", "this", "and", "that", "then", "I", "left"]
    for pa, pb in zip(a.presses, b.presses):
        for x, y in zip(pa, pb):
            assert (x.point is None and y.point is None) or np.allclose(x.point, y.point)
    # the oracle reads every press as aimed: one typed word per true word (plus the empty tail)
    typed = segment(a, "oracle", TouchV2(), layout)
    assert [len(t.taps) for t in typed if t.taps] == [len(w) for w in a.words]
    assert typed[6].sep == ", " and typed[-1].sep == "."


def test_space_errors_change_the_segmentation(layout):
    # many sentences: some word gets a space error at sloppy noise; current != oracle there
    seen = 0
    for si in range(40):
        s = build_sentence(layout, "we have been about to leave the cabin", "sloppy", 0, "en", si, 0.5,
                           SpaceNoise(), "thumbs", ThumbSim())
        aff = affected(s, layout)
        cur = [len(t.taps) for t in segment(s, "current", TouchV2(), layout) if t.taps]
        orc = [len(t.taps) for t in segment(s, "oracle", TouchV2(), layout) if t.taps]
        if aff:
            seen += 1
            assert cur != orc or any("merge" in v for v in aff.values())
        else:
            assert cur == orc
    assert seen > 0


def test_lcs_matched():
    assert lcs_matched(["a", "b", "c"], ["a", "x", "c"]) == [True, False, True]
    assert lcs_matched(["about", "it"], ["a", "out", "it"]) == [False, True]
    assert lcs_matched(["this", "is"], ["thisnis"]) == [False, False]
