"""The noisy metric's keystroke mode, the client's autocorrect policy and the clean preset."""

from lmk_eval.client import PredictResult
from lmk_eval.metrics import EvalConfig, client_target, is_completion_of, sim_noisy
from lmk_eval.taps import NOISE_PRESETS, TypingModel, literal_of, load_layout, rng_for


class FakeClient:
    """Answers every request with the literal and a fixed autocorrect; records the requests."""

    def __init__(self, ac: str | None):
        self.ac = ac
        self.calls: list[dict] = []

    def languages_for(self, lang):
        return [lang]

    def predict(self, context, taps, n=3, tag="", lang=None, extra=None):
        self.calls.append({"context": context, "k": len(taps), "tag": tag, "extra": extra})
        lit = literal_of(taps)
        resp = {"suggestions": [{"text": lit}], "literal": {"text": lit},
                "autocorrect": {"text": self.ac, "margin": 1.0} if self.ac else None}
        return PredictResult({}, resp, 1.0)


def test_completion_policy():
    assert is_completion_of("Thanks", "thank")
    assert not is_completion_of("thank", "thank")
    assert client_target("friend", "frien") is None  # a pure completion is not applied
    assert client_target("didn't", "didn") == "didn't"  # adding an apostrophe is a fix
    assert client_target("weird", "wierd") == "weird"
    assert client_target(None, "x") is None


def test_keystroke_mode_sends_every_prefix_then_decides_on_the_last():
    cfg = EvalConfig(langs=["en"], metrics=["noisy"], noises=["clean"], limit=1, keystrokes=True,
                     client_ac=True, explain=8)
    fake = FakeClient(ac=None)
    cases = sim_noisy(fake, cfg, "en", load_layout())
    words = [c["word"] for c in cases]
    assert sum(len(w) for w in words) == len(fake.calls)
    # per word: prefixes 1..L-1 without explain, then the whole word with it
    i = 0
    for w in words:
        ks = [c["k"] for c in fake.calls[i:i + len(w)]]
        assert ks == list(range(1, len(w) + 1))
        assert all(c["extra"] is None for c in fake.calls[i:i + len(w) - 1])
        assert fake.calls[i + len(w) - 1]["extra"] == {"explain": 8}
        i += len(w)
    # clean typing: every literal is right (accents aside)
    assert all(c["literal_ok"] for c in cases if c["word"].isascii())
    assert all(c["languages"] == ["en"] for c in cases)


def test_client_policy_drops_completions():
    cfg = EvalConfig(langs=["en"], metrics=["noisy"], noises=["clean"], limit=1, client_ac=True)
    word_taps_first = None
    fake = FakeClient(ac=None)
    cases = sim_noisy(fake, cfg, "en", load_layout())
    word_taps_first = cases[0]
    # an engine "correction" that completes the literal: kept as typed by the client
    fake.ac = word_taps_first["literal"] + "s"
    again = sim_noisy(fake, cfg, "en", load_layout())
    assert again[0]["autocorrect_raw"] == fake.ac and again[0]["autocorrect"] is None
    assert again[0]["final"] == again[0]["literal"]


def test_clean_preset_taps_the_key_centre():
    assert NOISE_PRESETS["clean"] == 0.0
    model = TypingModel(load_layout(), sigma_true=NOISE_PRESETS["clean"], p_longpress=0.0)
    taps, _ = model.type_word("keyboard", rng_for(0, "x"))
    assert literal_of(taps) == "keyboard"
