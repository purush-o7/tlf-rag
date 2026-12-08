import re
from dataclasses import fields

import pytest

from app.modules.retrieval import questions
from app.modules.retrieval.index import CorpusIndex
from app.modules.retrieval.service import RetrievalService
from tests.conftest import FakeLLM, FakeVoyage, make_index

PLAN = {"questions": [
    {"question": "How does a speculative mania and euphoria form?", "tags": ["Mania", "euphoria", "not-a-tag"]},
    {"question": "Why does a bubble end in panic?", "tags": ["bubble", "panic"]},
    {"question": "why does a bubble end in panic?", "tags": []},                  # duplicate: dropped
    {"question": "When should a trader use a stop loss?", "tags": ["stop loss"]},
    {"question": "  ", "tags": ["mania"]}],                                         # empty: dropped
    "not_covered": ["US tariff policy", " "]}


class RecordingLLM(FakeLLM):
    def __init__(self, framing):
        super().__init__(framing=framing)
        self.kwargs = {}

    async def json(self, prompt, schema, **kw):
        self.kwargs = kw
        return await super().json(prompt, schema)


def test_knowledge_map_lists_every_tag_under_its_lens_with_passage_counts(index):
    m = index.knowledge_map()
    assert "### risk:" in m and "stop-loss (1)" in m and "position-sizing (1)" in m
    assert "### candlestick:" in m and "(no material)" in m
    assert all(t in m for t in index.tags)
    assert m in questions.map_system(index) and "KNOWLEDGE MAP" not in questions.BASE_SYSTEM


def test_parse_keeps_distinct_questions_and_only_real_tags(index):
    plan = questions.parse(PLAN, index)
    assert [q["question"] for q in plan["questions"]] == [
        "How does a speculative mania and euphoria form?", "Why does a bubble end in panic?",
        "When should a trader use a stop loss?"]
    assert plan["questions"][0]["tags"] == ["mania", "euphoria"] and plan["dropped_tags"] == 1
    assert plan["questions"][2]["tags"] == ["stop-loss"]                 # spaces normalised to hyphens
    assert plan["not_covered"] == ["US tariff policy"]
    many = {"questions": [{"question": f"q{i}", "tags": []} for i in range(9)], "not_covered": []}
    assert len(questions.parse(many, index)["questions"]) == questions.MAX_QUESTIONS


async def test_map_search_writes_questions_from_the_map_and_reports_gaps(index, settings):
    llm = RecordingLLM(PLAN)
    svc = RetrievalService(index, FakeVoyage(), llm, settings)
    r = await svc.search("everyone is buying, is this a bubble?", mode="map", k=4)
    assert llm.kwargs["cache_system"] is True and index.knowledge_map() in llm.kwargs["system"]
    assert r.not_covered == ["US tariff policy"]
    assert [q["question"] for q in r.questions][:2] == ["How does a speculative mania and euphoria form?",
                                                         "Why does a bubble end in panic?"]
    assert r.questions[0]["tags"] == [("mania", 1), ("euphoria", 1)]
    found = {(index.units[h.row].concept, h.lens) for h in r.hits}       # each question finds its passage
    assert {("Tulip Mania", "q1"), ("South Sea Bubble", "q2")} <= found
    assert index.units[r.hits[0].row].concept == "Tulip Mania"
    assert all(h.lens in {"q1", "q2", "q3"} for h in r.hits)


async def test_without_the_map_the_questions_carry_no_tags_or_gaps(index, settings):
    llm = RecordingLLM(PLAN)
    svc = RetrievalService(index, FakeVoyage(), llm, settings.model_copy(update={"map_guided": False}))
    r = await svc.search("is this a bubble?", mode="map", k=4)
    assert llm.kwargs["system"] == questions.BASE_SYSTEM and llm.kwargs["cache_system"] is False
    assert r.not_covered == [] and all(q["tags"] == [] for q in r.questions)


async def test_a_cached_plan_skips_the_llm_and_dense_or_hybrid_both_work(index, settings):
    plan = questions.parse(PLAN, index)
    for search in ("hybrid", "dense"):
        llm = FakeLLM()
        svc = RetrievalService(index, FakeVoyage(), llm, settings.model_copy(update={"map_search": search}))
        r = await svc.search("q", mode="map", k=3, rerank=True, plan=plan)
        assert llm.calls == 0 and len(r.hits) == 3 and r.hits[0].rerank_score is not None


async def test_no_questions_falls_back_to_hybrid_and_keeps_the_gaps(index, settings):
    svc = RetrievalService(index, FakeVoyage(), FakeLLM(framing={"questions": [], "not_covered": ["forex"]}),
                           settings)
    r = await svc.search("tulip mania", mode="map", k=2)
    assert r.mode == "hybrid" and r.not_covered == ["forex"] and r.hits


@pytest.mark.parametrize("cache", [True, False])
def test_cached_system_prompt_is_sent_as_a_cache_block(settings, cache):
    from app.integrations.llm.client import _params
    p = _params(settings, prompt="q", system="MAP", effort="low", max_tokens=10, schema=None,
                cache_system=cache)
    if cache:
        assert p["system"] == [{"type": "text", "text": "MAP", "cache_control": {"type": "ephemeral"}}]
    else:
        assert p["system"] == "MAP"


TOPICS = {"manias-and-bubbles": {"lens": "crowd-psychology", "tags": ["mania", "bubble", "panic"]},
          "loss-control": {"lens": "risk", "tags": ["stop-loss", "position-sizing"]}}


@pytest.fixture
def topic_index():
    idx = make_index()
    return CorpusIndex(**{**{f.name: getattr(idx, f.name) for f in fields(idx) if f.init}, "topics": TOPICS})


def test_topic_map_lists_topics_with_passage_counts(topic_index):
    m = topic_index.knowledge_map("topics")
    assert "manias-and-bubbles (2)" in m and "loss-control (1)" in m
    assert "### candlestick:" in m and "(no material)" in m and "mania (1)" not in m
    assert topic_index.knowledge_map("tags") == make_index().knowledge_map()
    assert topic_index.map_terms("topics") == {"manias-and-bubbles": 2, "loss-control": 1}


def test_effective_map_falls_back_to_tags_without_topics(index, topic_index):
    assert index.effective_map("topics") == "tags" and topic_index.effective_map("topics") == "topics"
    assert topic_index.effective_map("tags") == "tags"
    assert index.knowledge_map("topics") == index.knowledge_map("tags")
    assert index.map_terms("topics") == index.map_terms("tags")


def test_parse_with_topics_keeps_topic_names_and_drops_tag_names(topic_index):
    data = {"questions": [{"question": "q", "tags": ["manias-and-bubbles", "mania", "loss control"]}],
            "not_covered": []}
    plan = questions.parse(data, topic_index, "topics")
    assert plan["questions"][0]["tags"] == ["manias-and-bubbles", "loss-control"] and plan["dropped_tags"] == 1
    assert "KNOWLEDGE MAP (topic (passages))" in questions.map_system(topic_index, "topics")
    assert "KNOWLEDGE MAP (tag (passages))" in questions.map_system(topic_index, "tags")


async def test_map_search_with_topics_sends_the_topic_map_and_counts(topic_index, settings):
    plan = {"questions": [{"question": "Why does a bubble end in panic?", "tags": ["manias-and-bubbles"]}],
            "not_covered": []}
    llm = RecordingLLM(plan)
    svc = RetrievalService(topic_index, FakeVoyage(), llm, settings.model_copy(update={"map_terms": "topics"}))
    r = await svc.search("is this a bubble?", mode="map", k=3)
    assert topic_index.knowledge_map("topics") in llm.kwargs["system"]
    assert r.questions[0]["tags"] == [("manias-and-bubbles", 2)]


def test_base_prompt_gives_no_clue_about_the_corpus(index):
    """Anything Claude learns about the corpus must come from the map, which is a pure addition."""
    words = set(re.findall(r"[a-z]+", questions.BASE_SYSTEM.lower()))
    assert not words & {"book", "books", "trading", "trader", "market", "markets", "psychology", "investing", "stock"}
    assert questions.map_system(index).startswith(questions.BASE_SYSTEM)
