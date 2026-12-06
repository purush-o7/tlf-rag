from app.core.settings import DATA_DIR
from app.modules.corpus.store import load_books, load_units


def test_open_corpus_loads_with_unique_ids():
    units = load_units(DATA_DIR)
    assert len(units) == 1576
    assert len({u.id for u in units}) == len(units)
    books = load_books(DATA_DIR, units)
    assert len(books) == 11
    assert {b.license for b in books.values()} == {"public-domain", "official-free"}
