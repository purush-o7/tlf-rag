from app.modules.corpus.store import Unit
from app.modules.tags.topics import assemble, lens_tags


def unit(i, tags):
    return Unit(id=f"b/c/p/{i}", book="b", chapter="c", title="t", concept="t", category="x",
                synopsis="", content="", tags_raw=tags, tags=tags)


ROWS = {"risk": [("stop-loss", 5), ("sizing", 3), ("hedge", 1)],
        "crowd-psychology": [("mania", 4), ("panic", 2)]}


def test_assemble_first_topic_wins_and_unknown_tags_are_ignored():
    res = {"risk": [{"name": "Stops", "tags": ["stop-loss", "ghost"]},
                    {"name": "Other", "tags": ["stop-loss", "sizing"]}]}
    topics = assemble(res, ROWS)
    assert topics["stops"]["tags"] == ["stop-loss", "hedge"]
    assert topics["other"]["tags"] == ["sizing"] and "hedge" in topics["stops"]["tags"]
    assert all("ghost" not in t["tags"] for t in topics.values())


def test_assemble_leftover_tag_joins_the_largest_topic():
    res = {"risk": [{"name": "a", "tags": ["stop-loss", "sizing"]}, {"name": "b", "tags": []},
                    {"name": "c", "tags": ["hedge"]}]}
    topics = assemble(res, {"risk": ROWS["risk"] + [("late", 1)]})
    assert topics["a"]["tags"] == ["stop-loss", "sizing", "late"] and topics["c"]["tags"] == ["hedge"]
    assert "b" not in topics


def test_assemble_name_used_by_another_lens_gets_a_suffix():
    res = {"risk": [{"name": "Panic Selling", "tags": ["stop-loss"]}],
           "crowd-psychology": [{"name": "panic selling", "tags": ["mania"]}]}
    topics = assemble(res, ROWS)                     # crowd-psychology comes first in LENSES
    assert topics["panic-selling"]["lens"] == "crowd-psychology"
    assert topics["panic-selling-risk"]["lens"] == "risk"


def test_lens_tags_counts_passages_per_lens_most_used_first():
    units = [unit(0, ["mania", "mania", "stop-loss"]), unit(1, ["mania"]), unit(2, ["sizing", "x"])]
    out = lens_tags(units, {"mania": "crowd-psychology", "stop-loss": "risk", "sizing": "risk"})
    assert out == {"crowd-psychology": [("mania", 2)], "risk": [("sizing", 1), ("stop-loss", 1)]}
