import numpy as np

from app.modules.corpus.store import Unit
from app.modules.tags.normalize import lex, normalize
from app.modules.tags.vocab import Vocabulary, tag_index
from tests.conftest import fake_vec


def test_lex_unifies_separators_and_case():
    assert lex(" Head & Shoulders ") == "head-and-shoulders"
    assert lex("stop_loss/") == "stop-loss"


def test_normalize_merges_plurals_drops_stopwords_and_keeps_specialisations():
    units = [(["Oscillators", "oscillator", "oscillator", "bullish"], "indicator"),
             (["reversal", "reversal", "reversal", "climax-reversal"], "reversal"),
             (["climax-reversal", "climax-reversal"], "reversal")]
    raw_to_canon, vocab = normalize(units, lambda live: np.stack([fake_vec(t) for t in live]))
    assert raw_to_canon["Oscillators"] == "oscillator"
    assert raw_to_canon["bullish"] is None
    assert raw_to_canon["climax-reversal"] != "reversal"      # specialisation is not merged away
    assert vocab["oscillator"]["freq"] == 3


def test_tag_index_uses_taxonomy_lens_then_category_fallback():
    units = [Unit(id=str(i), book="b", chapter="c", title="t", concept="c", category="reversal",
                  synopsis="", content="x", tags=tags)
             for i, tags in enumerate([["double-top", "fear"], ["double-top", "fear"], ["rare"]])]
    vocab = Vocabulary(tag_map={}, tag_lens={"fear": "trader-psychology"}, source="test")
    tags, lenses = tag_index(vocab, units, min_freq=2)
    assert tags == ["double-top", "fear"]                    # "rare" is below min_freq
    assert dict(zip(tags, lenses)) == {"double-top": "chart-pattern", "fear": "trader-psychology"}


def test_vocabulary_canonical_dedupes_and_drops_unmapped():
    v = Vocabulary(tag_map={"H&S": "head-and-shoulders", "hns": "head-and-shoulders", "x": None},
                   tag_lens={}, source="t")
    assert v.canonical(["H&S", "hns", "x", "unknown"]) == ["head-and-shoulders"]
