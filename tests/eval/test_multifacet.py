import json
import re

import pytest

from app.modules.eval import multifacet as mf, multifacet_harness as mfh, viewer
from app.modules.eval.metrics import graded_ndcg, paired_bootstrap, precision_at
from app.modules.retrieval import questions as rq
from app.modules.retrieval.service import RetrievalService
from tests.conftest import FakeVoyage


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
        if schema is rq.SCHEMA:
            return {"questions": [{"question": "how does a speculative mania form", "tags": ["mania", "nope"]},
                                  {"question": "why do bubbles end in panic", "tags": ["bubble", "panic"]},
                                  {"question": "when to cut a losing position", "tags": ["stop-loss"]}],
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
    res = await mfh.run_multifacet(svc, tmp_path, n=3, runs=2, k=4, log=lambda *_: None)

    qs = json.loads((tmp_path / "questions.json").read_text())
    assert res["n"] == len(qs) == 3
    for q in qs.values():
        lenses = [f["lens"] for f in q["facets"]]
        assert len(lenses) == len(set(lenses)) == 3
    qrels = json.loads((tmp_path / "qrels_v2.json").read_text())
    for q in qs.values():                                   # seeds forced to 2 on their own facet
        for j, f in enumerate(q["facets"]):
            assert qrels[q["id"]][f["seed"]]["f"][j] == 2
    assert set(res["retrieval"]) == {v.name for v in mfh.MF_VARIANTS}
    assert res["retrieval"][mfh.METHOD]["runs"] == 2 and res["retrieval"]["dense + rerank"]["runs"] == 1
    assert set(res["retrieval"]["dense + rerank"]) >= {"ndcg", "precision", "ndcg_ci", "precision_ci"}
    assert (tmp_path / "plans_generic_tags_r1.json").exists() and (tmp_path / "plans_generic_r1.json").exists()
    # the offline index has no topics: the topic variant falls back to tags and shares the tag cache
    assert not list(tmp_path.glob("plans_generic_topics_*.json")) and set(res["plans"]) == {"tags", "nomap"}
    assert res["retrieval"][mfh.TAG_MAP]["runs"] == res["retrieval"][mfh.METHOD]["runs"] == 2
    assert res["retrieval"][mfh.TAG_MAP]["ndcg"] == res["retrieval"][mfh.METHOD]["ndcg"]
    pm = res["plans"]["tags"]
    assert pm["questions_per_plan"] == pytest.approx(3) and pm["invalid_tag_share"] == pytest.approx(1 / 5)
    assert pm["not_covered_examples"] == ["tariff policy"]
    assert res["plans"]["nomap"]["tags_per_question"] == 0 and res["plans"]["nomap"]["not_covered_per_plan"] == 0
    md = "\n".join(mfh.report_sections(res))
    assert "Context retrieval" in md and "Decision rule" in md and "α-nDCG" not in md
    assert "beat no-map questions + dense + rerank on nDCG@10" in md
    assert res["grader"]["n"] > 0
    html = viewer.build_html(viewer.viewer_data(index, tmp_path, res, k=4))
    assert "const D = {" in html and "mf-001" in html and "how does a speculative mania form" in html

    before = llm.calls
    await mfh.run_multifacet(svc, tmp_path, n=3, runs=2, k=4, log=lambda *_: None)
    assert llm.calls == before                              # everything came from the caches


def test_report_sections_skip_results_from_the_old_multi_angle_run():
    assert mfh.report_sections({"n": 60, "retrieval": {}}) == []
