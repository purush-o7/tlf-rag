import json
import re

import pytest

from app.modules.eval import answer_judge, multifacet as mf, multifacet_harness as mfh, viewer
from app.modules.eval.metrics import alpha_ndcg, facet_stats, graded_ndcg, paired_bootstrap, precision_at
from app.modules.retrieval import frame
from app.modules.retrieval.service import RetrievalService
from tests.conftest import FakeVoyage

GRADES = {"a": [2, 0, 0], "a2": [2, 0, 0], "b": [0, 2, 0], "c": [0, 0, 2], "x": [0, 0, 0]}


def test_alpha_ndcg_prefers_a_list_that_spans_the_facets():
    diverse = alpha_ndcg(["a", "b", "c"], GRADES, 3, k=3)
    redundant = alpha_ndcg(["a", "a2", "x"], GRADES, 3, k=3)
    assert diverse == pytest.approx(1.0)
    assert redundant < diverse
    assert alpha_ndcg(["x"], GRADES, 3) == 0.0


def test_facet_stats():
    s = facet_stats(["x", "a", "a2", "c"], GRADES, 3, k=10)
    assert s["facet_recall"] == pytest.approx(2 / 3)
    assert s["all_facets"] == 0.0
    assert s["facet_rr"] == pytest.approx((1 / 2 + 1 / 4) / 3)
    assert set(s) == {"facet_recall", "all_facets", "facet_rr"}


def test_graded_ndcg_and_precision_use_the_overall_grade():
    rel = {"a": 2, "b": 1, "c": 0, "d": 2}
    assert graded_ndcg(["a", "d", "b"], rel, k=3) == pytest.approx(1.0)
    worse = graded_ndcg(["c", "b", "a"], rel, k=3)
    assert 0 < worse < 1
    assert graded_ndcg(["zzz"], rel) == 0.0                     # unjudged counts 0
    assert precision_at(["a", "b", "c", "zzz"], rel, k=4) == pytest.approx(0.5)
    assert precision_at(["a", "b", "c", "zzz"], rel, k=4, min_grade=2) == pytest.approx(0.25)


def test_grader_agreement():
    same = mf.agreement([0, 1, 2, 2, 0], [0, 1, 2, 2, 0])
    assert same["exact"] == 1.0 and same["kappa"] == pytest.approx(1.0)
    off = mf.agreement([0, 0, 2, 2], [2, 2, 0, 0])
    assert off["kappa"] < 0 and off["within_1"] == 0.0


def test_paired_bootstrap_sign():
    r = paired_bootstrap([1.0, 0.9, 0.8, 1.0], [0.5, 0.4, 0.6, 0.5])
    assert r["diff"] > 0 and r["lo"] > 0 and r["p_better"] == 1.0


def test_trim_drops_light_lenses_and_caps_but_never_empties():
    f = {"a": {"phrase": "p", "weight": 5}, "b": {"phrase": "p", "weight": 1},
         "c": {"phrase": "p", "weight": 3}}
    assert list(frame.trim(f, min_weight=2)) == ["a", "c"]
    assert list(frame.trim(f, max_lenses=1)) == ["a"]
    assert list(frame.trim(f, min_weight=9)) == ["a"]
    assert frame.trim(f) == f


async def test_query_lane_is_off_by_default_and_changes_the_ranking_when_on(index, settings, retrieval):
    fr = {"risk": {"phrase": "stop loss position sizing", "weight": 5}}
    q = "tulip mania crowd euphoria"
    off = await retrieval.search(q, mode="tlf", k=6, framing=fr)
    on_svc = RetrievalService(index, FakeVoyage(), retrieval.llm, settings.model_copy(update={"query_lane": 0.5}))
    on = await on_svc.search(q, mode="tlf", k=6, framing=fr)
    assert all(h.lens != "query" for h in off.hits)
    assert any(h.lens == "query" for h in on.hits)
    assert [h.row for h in on.hits][:2] != [h.row for h in off.hits][:2]


class ScriptedLLM:
    """Answers each eval prompt by its schema, so the whole multi-facet pipeline runs offline."""

    def __init__(self):
        self.calls = 0

    async def json(self, prompt, schema, **_):
        self.calls += 1
        if schema is mf.QUESTION_SCHEMA:
            blocks = re.findall(r"ID: (\S+)\nANGLE: (\S+)", prompt)
            anchor_lens = blocks[0][1]
            picks, seen = [], {anchor_lens}
            for uid, lens in blocks[1:]:
                if lens not in seen:
                    picks.append(uid)
                    seen.add(lens)
            ids = [blocks[0][0]] + picks[:2]
            return {"picks": picks[:2], "situation": f"Situation about {anchor_lens}: what does it mean?",
                    "needs": [{"id": i, "need": f"explain {i}"} for i in ids]}
        if schema is mf.GRADE_SCHEMA:
            n = len(re.findall(r"^\[\d+\] CONCEPT", prompt, re.M))
            return {"grades": [{"n": i, "overall": 1 + i % 2, "f": [1, 0, 0]} for i in range(1, n + 1)]}
        if schema is answer_judge.ANSWER_SCHEMA:
            return {"facets": [2, 1, 0], "grounded": 4, "depth": 3, "note": "ok"}
        if schema is answer_judge.PAIR_SCHEMA:
            return {"winner": "A", "reason": "first"}
        if schema is frame.TAGGED_SCHEMA:
            return {"lenses": [{"lens": "crowd-psychology", "weight": 5, "tags": ["mania", "bubble"],
                                "questions": ["how does a speculative mania form", "why bubbles end in panic"]},
                               {"lens": "risk", "weight": 2, "tags": ["stop-loss"],
                                "questions": ["when to cut a losing position"]}],
                    "not_covered": ["tariff policy"]}
        return {"lenses": [{"lens": "crowd-psychology", "phrase": "crowd mania panic", "weight": 5},
                           {"lens": "risk", "phrase": "stop loss sizing", "weight": 2}]}

    async def text(self, prompt, **_):
        self.calls += 1
        return "An answer [1]."


async def test_run_multifacet_end_to_end_offline_and_resumes_from_cache(index, settings, monkeypatch,
                                                                         tmp_path):
    monkeypatch.setattr(mf, "MIN_LENS_UNITS", 1)
    monkeypatch.setattr(mf, "MIN_ANCHOR_CHARS", 0)
    monkeypatch.setattr(mf, "MIN_CHARS", 0)
    llm = ScriptedLLM()
    svc = RetrievalService(index, FakeVoyage(), llm, settings)
    res = await mfh.run_multifacet(svc, tmp_path, n=3, runs=2, k=4, answer_k=3, log=lambda *_: None)

    qs = json.loads((tmp_path / "questions.json").read_text())
    assert res["n"] == len(qs) == 3
    for q in qs.values():
        lenses = [f["lens"] for f in q["facets"]]
        assert len(lenses) == len(set(lenses)) == 3
    qrels = json.loads((tmp_path / "qrels_v2.json").read_text())
    for q in qs.values():                                   # seeds forced to 2 on their own facet
        for j, f in enumerate(q["facets"]):
            assert qrels[q["id"]][f["seed"]]["f"][j] == 2
    assert res["retrieval"]["tlf"]["runs"] == 2 and res["retrieval"]["dense"]["runs"] == 1
    assert res["retrieval"]["tlf-tags"]["runs"] == 2
    assert res["framing_tags"]["questions_per_lens"] == pytest.approx(1.5)
    assert res["framing_tags"]["not_covered_examples"] == ["tariff policy"]
    assert (tmp_path / "framings_tags_r1.json").exists()
    assert res["answers"]["tlf"]["coverage"] == pytest.approx(0.5)
    assert res["pairwise"]["tlf vs dense"]["score"] == pytest.approx(0.5)    # A wins both orders: split
    md = "\n".join(mfh.report_sections(res))
    assert "Multi-facet questions: retrieval" in md and "redundancy" not in md
    assert res["grader"]["overall"]["n"] > 0 and "ndcg" in res["retrieval"]["tlf-tags"]
    html = viewer.build_html(viewer.viewer_data(index, tmp_path, res, k=4))
    assert "const D = {" in html and "mf-001" in html and "</script>" in html

    before = llm.calls
    await mfh.run_multifacet(svc, tmp_path, n=3, runs=2, k=4, answer_k=3, log=lambda *_: None)
    assert llm.calls == before                              # everything came from the caches
