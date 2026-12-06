import pytest

from app.modules.retrieval.bm25 import BM25, tokenize
from app.modules.retrieval.frame import parse
from app.modules.retrieval.fusion import lens_weights, rrf, top


def test_rrf_rewards_agreement_between_lists():
    scores, best = rrf({"a": [1, 2, 3], "b": [2, 4]}, None, k=60)
    assert top(scores, 1) == [2]                     # ranked by both lists
    assert best[4] == "b"


def test_rrf_weights_scale_each_list():
    scores, _ = rrf({"a": [1], "b": [2]}, {"a": 0.9, "b": 0.1}, k=10)
    assert scores[1] > scores[2]


def test_lens_weights_blend_and_sum_to_one():
    w = lens_weights({"options": 5, "risk": 1}, tilt=0.75)
    assert w["options"] > w["risk"] > 0
    assert sum(w.values()) == pytest.approx(1.0)
    assert lens_weights({"x": 3, "y": 3}, tilt=0.75) == {"x": 0.5, "y": 0.5}


def test_bm25_ranks_term_matches_and_ignores_stopwords():
    bm = BM25(["tulip mania in holland", "dow theory and the primary trend", "the and of"])
    assert bm.top("tulip mania", 1)[0][0] == 0
    assert tokenize("The and OF tulips") == ["tulips"]
    assert bm.scores("unknownword") == {}


def test_frame_parse_drops_unknown_lenses_and_clamps_weights():
    out = parse({"lenses": [
        {"lens": "options", "phrase": " IV crush ", "weight": 9},
        {"lens": "not-a-lens", "phrase": "x", "weight": 3},
        {"lens": "risk", "phrase": "", "weight": 3},
        {"lens": "options", "phrase": "duplicate", "weight": 1}]})
    assert out == {"options": {"phrase": "IV crush", "weight": 5}}
