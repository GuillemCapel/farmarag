"""HTTP API + minimal web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from importlib import resources

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from farmarag import __version__
from farmarag.config import Settings, get_settings
from farmarag.models import Answer, RetrievalResult
from farmarag.pipeline import FarmaRAG


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)


def create_app(rag: FarmaRAG | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.rag is None:
            app.state.rag = FarmaRAG.from_settings(settings or get_settings())
        yield

    app = FastAPI(
        title="FarmaRAG",
        version=__version__,
        description="Grounded, cited Q&A over Spanish drug labels (AEMPS CIMA).",
        lifespan=lifespan,
    )
    app.state.rag = rag

    def _rag() -> FarmaRAG:
        if app.state.rag is None:  # pragma: no cover - only before startup
            raise HTTPException(503, "Index not loaded")
        return app.state.rag

    @app.get("/health")
    def health() -> dict:
        r = _rag()
        return {
            "status": "ok",
            "version": __version__,
            "index": r.index.meta,
            "retrieval": r.retrieval_config.__dict__,
            "reranker": getattr(r.retriever.reranker, "name", None),
            "llm": getattr(r.llm, "name", "extractive"),
        }

    @app.get("/api/drugs")
    def drugs() -> list[dict]:
        seen: dict[str, dict] = {}
        for c in _rag().index.chunks:
            seen.setdefault(
                c.drug_key, {"drug_key": c.drug_key, "name": c.drug_name, "nregistro": c.nregistro}
            )
        return sorted(seen.values(), key=lambda d: d["drug_key"])

    @app.post("/api/ask", response_model=Answer)
    def ask(req: AskRequest) -> Answer:
        return _rag().ask(req.question, req.top_k)

    @app.post("/api/retrieve", response_model=RetrievalResult)
    def retrieve(req: AskRequest) -> RetrievalResult:
        return _rag().retrieve(req.question, req.top_k)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return resources.files("farmarag.web").joinpath("index.html").read_text("utf-8")

    return app
