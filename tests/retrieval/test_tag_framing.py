import pytest

from app.modules.retrieval import frame
from app.modules.retrieval.lens_fusion import tag_lane
from app.modules.retrieval.service import RetrievalService
from tests.conftest import FakeLLM, FakeVoyage, fake_vec

TAGGED = {"lenses": [
    {"lens": "crowd-psychology", "weight": 5, "questions": ["speculative mania euphoria", "bubble panic"],
     "tags": ["Mania", "bubble", "not-a-tag"]},
    {"lens": "risk", "weight": 2, "questions": ["stop loss discipline"], "tags": ["stop loss"]},
    {"lens": "risk", "weight": 4, "questions": ["duplicate lens is ignored"], "tags": []},
    {"lens": "volume", "weight": 3, "questions": [], "tags": ["accumulation"]}],
    "not_covered": ["US tariff policy", " "]}


def test_knowledge_map_lists_every_tag_under_its_lens_with_passage_counts(index):
    m = index.knowledge_map()
    assert "### risk:" in m and "stop-loss (1)" in m and "position-sizing (1)" in m
    assert "### candlestick:" in m and "(no material)" in m
    assert all(t in m for t in index.tags)
    assert "KNOWLEDGE MAP" in frame.tagged_system(index)


def test_parse_tagged_keeps_real_tags_caps_and_skips_empty_lenses(index):
    framing, gaps = frame.parse_tagged(TAGGED, index)
    assert list(framing) == ["crowd-psychology", "risk"]            # duplicate and question-less dropped
    crowd = framing["crowd-psychology"]
    assert crowd["tags"] == ["mania", "bubble"] and crowd["dropped_tags"] == 1
    assert crowd["phrase"] == crowd["questions"][0]
    assert framing["risk"]["tags"] == ["stop-loss"]                    # spaces normalised to hyphens
    assert gaps == ["US tariff policy"]


def test_tag_lane_ranks_units_by_how_many_chosen_tags_they_carry(index):
    rows = tag_lane(index, ["bubble", "panic", "mania"], fake_vec("crowd"), pool=5)
    south_sea = index.by_id["mackay/ch/p000/1"]                       # carries bubble + panic
    assert rows[0] == south_sea and len(rows) == 2


async def test_tag_framing_writes_questions_and_reports_gaps(index, settings):
    llm = FakeLLM(framing=TAGGED)
    svc = RetrievalService(index, FakeVoyage(), llm, settings.model_copy(update={"tag_framing": True}))
    r = await svc.search("everyone is buying, is this a bubble?", mode="tlf", k=4)
    assert r.not_covered == ["US tariff policy"]
    assert [t.lens for t in r.lenses] == ["crowd-psychology", "risk"]
    assert r.lenses[0].questions == ["speculative mania euphoria", "bubble panic"]
    assert r.lenses[0].tags == [("mania", 1), ("bubble", 1)]
    assert index.units[r.hits[0].row].concept in {"Tulip Mania", "South Sea Bubble"}


async def test_tag_lane_lifts_passages_that_carry_the_chosen_tags(index, settings):
    framing = {"risk": {"phrase": "primary trend averages confirm dow theory", "weight": 5,
                        "questions": ["primary trend averages confirm dow theory"], "tags": ["mania"]}}
    on = RetrievalService(index, FakeVoyage(), FakeLLM(), settings)
    off = RetrievalService(index, FakeVoyage(), FakeLLM(), settings.model_copy(update={"tag_lane": False}))
    top_on = index.units[(await on.search("q", mode="tlf", k=1, framing=framing)).hits[0].row].concept
    top_off = index.units[(await off.search("q", mode="tlf", k=1, framing=framing)).hits[0].row].concept
    assert top_off == "Dow Theory Primary Trend"
    assert top_on == "Tulip Mania"                                      # the only unit tagged `mania`


@pytest.mark.parametrize("cache", [True, False])
def test_cached_system_prompt_is_sent_as_a_cache_block(settings, cache):
    from app.integrations.llm.client import _params
    p = _params(settings, prompt="q", system="MAP", effort="low", max_tokens=10, schema=None,
                cache_system=cache)
    if cache:
        assert p["system"] == [{"type": "text", "text": "MAP", "cache_control": {"type": "ephemeral"}}]
    else:
        assert p["system"] == "MAP"
