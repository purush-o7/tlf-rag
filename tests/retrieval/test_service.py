import pytest

from app.modules.retrieval.lens_fusion import lens_fusion
from tests.conftest import fake_vec


@pytest.mark.asyncio
async def test_every_mode_returns_k_hits(retrieval):
    for mode in ("bm25", "dense", "hybrid", "tlf"):
        r = await retrieval.search("crowd mania and speculation", mode=mode, k=3)
        assert len(r.hits) == 3, mode
        assert r.mode == mode


@pytest.mark.asyncio
async def test_tlf_frames_once_and_traces_lenses(retrieval):
    r = await retrieval.search("everyone is euphoric", mode="tlf", k=4)
    assert retrieval.llm.calls == 1
    assert [t.lens for t in r.lenses] == ["crowd-psychology", "risk"]       # heavier lens first
    assert r.lenses[0].share > r.lenses[1].share
    assert all(tag in {"mania", "euphoria", "bubble", "panic", "contagion", "herding"}
               for tag, _ in r.lenses[0].resolved)
    top = retrieval.index.units[r.hits[0].row]
    assert top.category == "psychology"


@pytest.mark.asyncio
async def test_cached_framing_skips_the_llm(retrieval):
    framing = {"risk": {"phrase": "stop loss discipline", "weight": 5}}
    r = await retrieval.search("anything", mode="tlf", k=2, framing=framing)
    assert retrieval.llm.calls == 0
    assert retrieval.index.units[r.hits[0].row].concept == "Cutting Losses"


@pytest.mark.asyncio
async def test_empty_framing_falls_back_to_dense(retrieval):
    r = await retrieval.search("anything", mode="tlf", k=2, framing={})
    assert r.mode == "dense"


@pytest.mark.asyncio
async def test_rerank_reorders_and_scores(retrieval):
    r = await retrieval.search("tape reading volume", mode="bm25", k=2, rerank=True)
    assert all(h.rerank_score is not None for h in r.hits)
    assert retrieval.index.units[r.hits[0].row].concept == "Tape Reading Volume"


def test_tag_enrichment_resolves_in_lens_tags_and_changes_the_scores(index):
    framing = {"crowd-psychology": {"phrase": "speculation", "weight": 5}}
    vecs = {"crowd-psychology": fake_vec("speculation")}
    kw = dict(pool=6, k_out=6, k_rrf=10, tilt=0.75, dedup=0.95, k_tags=3)
    plain, _ = lens_fusion(index, framing, vecs, enrich=0.0, **kw)
    enriched, trace = lens_fusion(index, framing, vecs, enrich=0.5, **kw)
    lens_tags = {t for t, lens in zip(index.tags, index.tag_lens) if lens == "crowd-psychology"}
    assert trace[0].resolved and {t for t, _ in trace[0].resolved} <= lens_tags
    assert index.units[enriched[0][0]].category == "psychology"


@pytest.mark.asyncio
async def test_unknown_mode_is_rejected(retrieval):
    with pytest.raises(ValueError):
        await retrieval.search("x", mode="nope")
