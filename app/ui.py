"""T27 frontend (D073): one server-rendered page plus an HTML fragment endpoint for HTMX.

GET /        the page (question box, level picker, results region)
POST /ui/ask form fields question, level -> result fragment from the same AskPipeline.ask

All model and passage text is escaped by Jinja2 autoescape. Citation markers [n] become
links only after escaping, and only for n that survived the D069 citation check.
"""
import logging
import re
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from app.pipeline import DEFAULT_LEVEL, LEVELS, MAX_QUESTION_CHARS

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
templates = Jinja2Templates(directory=HERE / "templates")
log = logging.getLogger("plainsight.ui")

LEVEL_LABELS = {"layperson": "Curious beginner", "undergrad": "Undergraduate", "grad": "Graduate"}
CITE_MARK = re.compile(r"\[(\d+)\]")
ERROR_TEXT = {
    "refused": "The answer model declined to answer this question.",
    "truncated": "The answer was cut off before it finished.",
    "parse_error": "The answer came back in an unexpected format.",
    "other": "Something went wrong while writing the answer.",
}


def cite_links(text, cited):
    """Escape text, then turn [n] into a link to source n for each n in cited."""
    def link(m):
        n = int(m.group(1))
        if n not in cited:
            return m.group(0)
        return f'<a class="cite" href="#src-{n}" aria-label="source {n}">[{n}]</a>'
    return Markup(CITE_MARK.sub(link, str(escape(text))))


def paragraphs(text, cited):
    """Split on blank lines; each paragraph escaped and citation-linked."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [cite_links(" ".join(p.split()), cited) for p in parts]


def view_model(out):
    """Turn an AskPipeline.ask result into what result.html needs."""
    cited = {c["n"] for c in out["citations"]}
    return {
        "status": out["status"],
        "question": out["question"],
        "level_label": LEVEL_LABELS.get(out["level"], out["level"]),
        "short_answer": cite_links(out["short_answer"], cited),
        "papers_say": paragraphs(out["papers_say"], cited),
        "no_citations": out["citation_check"]["no_citations"],
        "glossary": out["glossary"],
        "citations": out["citations"],
        "go_deeper": out["go_deeper"],
        "error_text": ERROR_TEXT.get(out["status"]),
    }


def parse_form(body):
    """URL-encoded form body -> (question, level, error). No python-multipart needed."""
    try:
        form = parse_qs(body.decode("utf-8"), keep_blank_values=True)
    except UnicodeDecodeError:
        return None, None, "The request could not be read."
    question = " ".join(form.get("question", [""])[0].split())
    level = form.get("level", [DEFAULT_LEVEL])[0]
    if not question:
        return None, None, "Please type a question."
    if len(question) > MAX_QUESTION_CHARS:
        return None, None, f"Please keep the question under {MAX_QUESTION_CHARS:,} characters."
    if level not in LEVELS:
        return None, None, "Unknown reading level."
    return question, level, None


def build_router(get_pipeline):
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {
            "levels": [(lv, LEVEL_LABELS[lv]) for lv in LEVELS], "default_level": DEFAULT_LEVEL,
            "max_chars": MAX_QUESTION_CHARS})

    @router.post("/ui/ask", response_class=HTMLResponse)
    async def ui_ask(request: Request):
        question, level, error = parse_form(await request.body())
        if error:
            return templates.TemplateResponse(request, "message.html",
                                              {"kind": "error", "text": error}, status_code=422)
        pipeline = get_pipeline()
        if pipeline is None:
            return templates.TemplateResponse(request, "message.html", {
                "kind": "error", "text": "The models are still loading. Try again in a minute."},
                status_code=503)
        from starlette.concurrency import run_in_threadpool
        try:
            out = await run_in_threadpool(pipeline.ask, question, level)
        except Exception:  # API or GPU failure: log it, show a generic message, never a traceback
            log.exception("ui_ask failed")
            return templates.TemplateResponse(request, "message.html", {
                "kind": "error", "text": "Something went wrong. Please try again."},
                status_code=500)
        return templates.TemplateResponse(request, "result.html", view_model(out))

    return router
