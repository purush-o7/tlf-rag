"""FastAPI app: builds the in-memory index at startup, mounts the module routers and the web page."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core import exceptions
from app.core.logging import configure
from app.core.middleware import RequestContextMiddleware
from app.core.settings import ROOT, Settings, get_settings
from app.integrations.embeddings import Voyage
from app.integrations.llm import AsyncLLM
from app.modules.answer.router import router as answer_router
from app.modules.answer.service import AnswerService
from app.modules.corpus.router import router as corpus_router
from app.modules.retrieval.index import build_index
from app.modules.retrieval.router import router as retrieval_router
from app.modules.retrieval.service import RetrievalService

logger = logging.getLogger("tlf")
WEB = ROOT / "app" / "web"


async def load_state(app: FastAPI, settings: Settings) -> None:
    voyage = Voyage(settings)
    llm = AsyncLLM(settings)
    app.state.voyage = voyage
    try:
        index = await build_index(settings, voyage)
    except Exception as exc:  # noqa: BLE001 — serve /health and the page even without an index
        logger.error("index build failed: %s", exc)
        app.state.index_error = str(exc)
        return
    retrieval = RetrievalService(index, voyage, llm, settings)
    app.state.retrieval = retrieval
    app.state.answers = AnswerService(retrieval, llm, settings)
    app.state.books = index.books
    app.state.units_by_id = {u.id: u for u in index.units}


def create_app(settings: Settings | None = None, *, load_index: bool = True) -> FastAPI:
    settings = settings or get_settings()
    configure()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started = time.time()
        if load_index:
            await load_state(app, settings)
        yield
        voyage = getattr(app.state, "voyage", None)
        if voyage is not None:
            await voyage.aclose()

    app = FastAPI(title="TLF-RAG", version="1.0.0", lifespan=lifespan,
                  description="Tag-guided Lens Fusion for retrieval-augmented generation")
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                           allow_methods=["GET", "POST"], allow_headers=["*"])
    exceptions.install(app)

    api = APIRouter(prefix="/api")
    api.include_router(corpus_router)
    api.include_router(retrieval_router)
    api.include_router(answer_router)
    app.include_router(api)

    @app.get("/health", include_in_schema=False)
    async def health():
        svc = getattr(app.state, "retrieval", None)
        return {
            "status": "healthy" if svc else "degraded",
            "timestamp": int(time.time()),
            "environment": settings.environment,
            "index": ({"units": len(svc.index.units), "tags": len(svc.index.tags),
                       "books": len(svc.index.books)} if svc
                      else {"error": getattr(app.state, "index_error", "loading")}),
        }

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page():
        return FileResponse(WEB / "index.html")

    return app


app = create_app()
