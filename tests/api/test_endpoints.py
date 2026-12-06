import pytest
from fastapi.testclient import TestClient

from app.core import rate_limit
from app.main import create_app
from app.modules.answer.service import AnswerService


@pytest.fixture
def client(retrieval, settings):
    app = create_app(settings, load_index=False)
    app.state.retrieval = retrieval
    app.state.answers = AnswerService(retrieval, retrieval.llm, settings)
    app.state.books = retrieval.index.books
    app.state.units_by_id = {u.id: u for u in retrieval.index.units}
    rate_limit.reset()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["index"]["units"] == 6


def test_books_envelope(client):
    body = client.get("/api/books").json()
    assert body["success"] is True
    assert body["data"]["total_units"] == 6


def test_unit_found_and_not_found(client):
    assert client.get("/api/units/mackay/ch/p000/0").json()["data"]["concept"] == "Tulip Mania"
    r = client.get("/api/units/nope")
    assert r.status_code == 404
    assert r.json() == {"success": False, "message": "No unit 'nope'", "code": "not_found"}


def test_search_returns_hits_and_lens_trace(client):
    body = client.post("/api/search", json={"query": "crowd mania", "mode": "tlf", "k": 3}).json()
    assert body["success"]
    d = body["data"]
    assert len(d["hits"]) == 3 and d["hits"][0]["rank"] == 1
    assert d["lenses"][0]["lens"] == "crowd-psychology"


def test_search_validation_error_uses_envelope(client):
    r = client.post("/api/search", json={"query": "x", "mode": "tlf"})
    assert r.status_code == 422
    assert r.json()["code"] == "validation_error"
    r = client.post("/api/search", json={"query": "valid query", "mode": "nope"})
    assert r.status_code == 422


def test_ask_returns_answer_and_citations(client):
    d = client.post("/api/ask", json={"question": "how do manias end?", "k": 3}).json()["data"]
    assert d["answer"].startswith("Manias end")
    assert d["cited"] == [1]


def test_lenses(client):
    d = client.get("/api/lenses").json()["data"]
    assert len(d["lenses"]) == 15


def test_rate_limit(retrieval, settings):
    app = create_app(settings.model_copy(update={"rate_limit_per_minute": 2}), load_index=False)
    app.state.retrieval = retrieval
    rate_limit.reset()
    with TestClient(app) as c:
        codes = [c.post("/api/search", json={"query": "crowd mania", "mode": "bm25"}).status_code
                 for _ in range(3)]
    assert codes == [200, 200, 429]


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "TLF-RAG" in r.text
