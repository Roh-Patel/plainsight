"""FastAPI app (T23 D069, T24 D070, T27 D073). Run from the repo root:

    python -m app.main            serves on 127.0.0.1:8000 (needs Qdrant, the models and .env)

PLAINSIGHT_HOST sets the bind address (the Docker image uses 0.0.0.0; compose publishes the port
on 127.0.0.1 only, D074). QDRANT_URL and PLAINSIGHT_DEVICE are read by the retrieval code.

GET / is the learning page (app/ui.py); it posts to /ui/ask, which returns an HTML fragment.

POST /ask {"question": "...", "level": "layperson|undergrad|grad"} returns the short answer,
what the papers say, a glossary, the citations and the reranked top 10.
GET /health reports whether the models are loaded.
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.pipeline import DEFAULT_LEVEL, MAX_QUESTION_CHARS


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    level: Literal["layperson", "undergrad", "grad"] = DEFAULT_LEVEL


def create_app(pipeline=None):
    """pipeline: an AskPipeline, or None to load the real one at startup."""

    @asynccontextmanager
    async def lifespan(app):
        if app.state.pipeline is None:
            from app.pipeline import AskPipeline
            pipeline = AskPipeline.load()
            retrieve_ms, rerank_ms = pipeline.warm_up()
            print(f"warm-up: retrieve {retrieve_ms:.0f} ms, rerank {rerank_ms:.0f} ms", flush=True)
            app.state.pipeline = pipeline
        yield

    app = FastAPI(title="Plainsight", lifespan=lifespan)
    app.state.pipeline = pipeline

    @app.get("/health")
    def health():
        p = app.state.pipeline
        if p is None:
            return {"status": "loading"}
        return {"status": "ok", "corpus": getattr(p, "corpus", "unknown")}

    @app.post("/ask")
    def ask(req: AskRequest):  # sync: runs in the threadpool, GPU work is locked inside
        q = " ".join(req.question.split())
        if not q:
            raise HTTPException(422, "question is empty")
        return app.state.pipeline.ask(q, req.level)

    from app.ui import STATIC_DIR, build_router
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(build_router(lambda: app.state.pipeline))
    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host=os.environ.get("PLAINSIGHT_HOST", "127.0.0.1"), port=8000)
