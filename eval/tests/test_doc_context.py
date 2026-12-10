"""Document mode (--doc-context): each sentence's context starts with the previous sentences."""

from lmk_eval.corpus import load_corpus
from lmk_eval.metrics import EvalConfig, doc_prefix


def test_doc_prefix_previous_sentences_wrapping():
    sents = load_corpus("en")
    cfg = EvalConfig(langs=["en"], metrics=["next_word"], doc_context=3)
    assert doc_prefix("en", cfg, 5) == f"{sents[2]} {sents[3]} {sents[4]} "
    # sentence 0: the last sentences of the corpus (wrap around)
    assert doc_prefix("en", cfg, 0) == f"{sents[-3]} {sents[-2]} {sents[-1]} "
    # never the sentence itself: at most all the others
    big = EvalConfig(langs=["en"], metrics=["next_word"], doc_context=1000)
    assert doc_prefix("en", big, 1) == "".join(s + " " for s in sents[2:] + sents[:1])
    assert doc_prefix("en", EvalConfig(langs=["en"], metrics=["next_word"]), 4) == ""
