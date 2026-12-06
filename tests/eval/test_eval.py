import pytest

from app.modules.corpus.store import Unit
from app.modules.eval.goldset import sample_units
from app.modules.eval.judge import corpus_hits
from app.modules.eval.metrics import ndcg_at, recall_at, reciprocal_rank, summarize


def test_ranking_metrics():
    ranked, rel = ["a", "b", "c"], {"b"}
    assert recall_at(ranked, rel, 1) == 0 and recall_at(ranked, rel, 2) == 1
    assert reciprocal_rank(ranked, rel) == 0.5
    assert ndcg_at(ranked, rel) == pytest.approx(1 / 1.584962500721156)
    s = summarize([{"ranked": ranked, "relevant": rel, "ms": 5.0},
                   {"ranked": ["b"], "relevant": rel, "ms": 7.0}])
    assert s["mrr@10"] == pytest.approx(0.75)


def test_sample_units_is_stratified_and_reproducible():
    units = [Unit(id=f"{b}/{i}", book=b, chapter="c", title="t", concept="c", category="x",
                  synopsis="", content="w " * 300) for b in ("a", "b") for i in range(50)]
    s1 = sample_units(units, 20, min_per_book=3)
    s2 = sample_units(units, 20, min_per_book=3)
    assert [u.id for u in s1] == [u.id for u in s2]
    assert {u.book for u in s1} == {"a", "b"}


def test_corpus_hits_matches_word_boundaries_and_hyphen_variants():
    blobs = ["the head-and-shoulders top failed", "headless market"]
    assert corpus_hits(blobs, "head and shoulders") == 1
    assert corpus_hits(blobs, "head") == 1                     # not "headless"
    assert corpus_hits(blobs, "ab") == 0
