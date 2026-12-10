"""T27 frontend (D073): page, fragment rendering, citation links, escaping, statuses and
form validation, with a fake pipeline (no GPU, Qdrant or API calls)."""
import hashlib

from fastapi.testclient import TestClient

from app.main import create_app
from app.ui import STATIC_DIR, cite_links, paragraphs, parse_form

HTMX_SHA256 = "d6fdc75f204e6bdefa99b69bf1e6d4ac69b8a364f77929f45c13476b4000f717"   # 2.0.11


def ask_out(status="ok", short="Hot Jupiters migrate [1].", papers="Disc migration [1][2].\n\nOr not [3].",
            citations=None, glossary=None, go_deeper=None, no_citations=False, level="layperson"):
    if citations is None:
        citations = [{"n": n, "passage_id": f"p{n}", "paper_id": f"2401.0000{n}", "title": f"Paper {n}",
                      "section_title": "Intro", "url": f"https://arxiv.org/abs/2401.0000{n}",
                      "snippet": f"Snippet {n}"} for n in (1, 2)]
    return {"question": "q", "level": level, "short_answer": short, "papers_say": papers,
            "glossary": glossary if glossary is not None else
            [{"term": "migration", "definition": "Moving inwards.", "n": 1}],
            "status": status, "citations": citations,
            "citation_check": {"removed_out_of_range": 0, "no_citations": no_citations},
            "go_deeper": go_deeper if go_deeper is not None else
            [{"rank": 7, "title": "A review", "section_title": "", "url": "https://arxiv.org/abs/2402.00001",
              "snippet": "Review snippet", "is_review": True}]}


class FakePipeline:
    def __init__(self, out=None, exc=None):
        self.out, self.exc, self.calls = out or ask_out(), exc, []

    def ask(self, question, level):
        self.calls.append((question, level))
        if self.exc:
            raise self.exc
        return {**self.out, "question": question, "level": level}


def client(pipe):
    return TestClient(create_app(pipe), raise_server_exceptions=False)


def post(c, body):
    return c.post("/ui/ask", content=body, headers={"Content-Type": "application/x-www-form-urlencoded"})


def test_page_loads_with_form_and_local_htmx():
    c = client(FakePipeline())
    r = c.get("/")
    assert r.status_code == 200 and 'hx-post="/ui/ask"' in r.text
    assert 'src="/static/htmx.min.js"' in r.text and "https://" not in r.text.split("<body>")[0]
    for v in ("layperson", "undergrad", "grad"):
        assert f'value="{v}"' in r.text
    assert 'value="layperson" checked' in r.text and 'maxlength="1000"' in r.text
    js = c.get("/static/htmx.min.js")
    assert js.status_code == 200 and hashlib.sha256(js.content).hexdigest() == HTMX_SHA256
    assert hashlib.sha256((STATIC_DIR / "htmx.min.js").read_bytes()).hexdigest() == HTMX_SHA256
    assert c.get("/static/style.css").status_code == 200


def test_cite_links_escape_first_and_only_cited():
    out = str(cite_links("<b>x</b> [1] [2] [9]", {1, 2}))
    assert out.startswith("&lt;b&gt;x&lt;/b&gt; ")
    assert '<a class="cite" href="#src-1"' in out and 'href="#src-2"' in out
    assert "[9]" in out and "#src-9" not in out
    assert [str(p) for p in paragraphs("a [1]\n\n  b\n c ", {1})] == [
        'a <a class="cite" href="#src-1" aria-label="source 1">[1]</a>', "b c"]


def test_ok_fragment():
    pipe = FakePipeline()
    r = post(client(pipe), "question=why+%20hot++jupiters%3F&level=grad")
    assert r.status_code == 200 and pipe.calls == [("why hot jupiters?", "grad")]
    t = r.text
    assert "Short answer" in t and "What the papers say" in t and t.count("<p>") >= 2
    assert 'id="src-1"' in t and 'id="src-2"' in t and 'href="#src-2"' in t
    assert "[3]" in t and "#src-3" not in t            # [3] not in citations: no link
    assert "General definitions, not from the papers" in t and "migration" in t
    assert "Go deeper" in t and ">review<" in t and "https://arxiv.org/abs/2402.00001" in t
    assert 'rel="noopener noreferrer"' in t and "Explained for: Graduate" in t
    assert "cites no sources" not in t


def test_injected_html_is_escaped():
    evil = '<script>alert(1)</script> [1]'
    out = ask_out(short=evil, papers='<img src=x onerror=alert(2)>',
                  glossary=[{"term": "<i>t</i>", "definition": "<b>d</b>", "n": 1}])
    out["citations"][0]["title"] = "<svg onload=alert(3)>"
    out["citations"][0]["snippet"] = "</blockquote><script>x</script>"
    t = post(client(FakePipeline(out)), "question=q+q+q").text
    assert "<script>" not in t and "<img" not in t and "<svg" not in t and "<i>t" not in t
    assert "&lt;script&gt;" in t and "&lt;img" in t and "&lt;svg" in t
    assert 'href="#src-1"' in t


def test_not_covered_and_errors():
    t = post(client(FakePipeline(ask_out(status="not_covered", citations=[], glossary=[],
                                         go_deeper=[], short="", papers=""))), "question=bread").text
    assert "don't seem to cover this" in t and "Sources" not in t and "Go deeper" not in t
    for status, words in (("refused", "declined"), ("truncated", "cut off"),
                          ("parse_error", "unexpected format"), ("other", "went wrong")):
        t = post(client(FakePipeline(ask_out(status=status, citations=[], glossary=[], go_deeper=[],
                                             short="", papers=""))), "question=x").text
        assert words in t and "Short answer" not in t
    t = post(client(FakePipeline(ask_out(no_citations=True, citations=[]))), "question=x").text
    assert "cites no sources" in t


def test_pipeline_failure_and_loading():
    r = post(client(FakePipeline(exc=RuntimeError("secret detail"))), "question=x")
    assert r.status_code == 500 and "Something went wrong" in r.text and "secret" not in r.text

    class Loading(FakePipeline):
        pass
    app = create_app(Loading())
    app.state.pipeline = None   # lifespan not run by a plain TestClient call path
    r = TestClient(app).post("/ui/ask", content="question=x",
                             headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 503 and "still loading" in r.text


def test_form_validation():
    pipe = FakePipeline()
    c = client(pipe)
    for body, words in (("question=", "type a question"), ("question=+%20+", "type a question"),
                        ("level=grad", "type a question"),
                        ("question=" + "x" * 1001, "under 1,000"),
                        ("question=hi&level=expert", "Unknown reading level")):
        r = post(c, body)
        assert r.status_code == 422 and words in r.text, body
    assert post(c, b"question=\xff\xfe").status_code == 422      # raw bytes that are not UTF-8
    assert pipe.calls == []
    assert parse_form(b"question=a++b&level=undergrad") == ("a b", "undergrad", None)
    assert parse_form(b"question=a")[1] == "layperson"
