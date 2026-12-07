"""T23 /ask: citation check, snippets, prompt and the API, with fake retrieval and LLM
(no GPU, Qdrant or API calls)."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline import (SNIPPET_CHARS, AskPipeline, Generator, build_user_message,
                          check_citations, snippet)

PASSAGES = [
    {"passage_id": f"2401.0000{i}::001::000", "paper_id": f"2401.0000{i}",
     "section_title": "Intro" if i % 2 else "", "text": f"Passage {i} text. " * 40}
    for i in range(8)
]
TITLES = {p["paper_id"]: f"Paper {i}" for i, p in enumerate(PASSAGES)}


class FakeRetriever:
    def __init__(self, ranked):
        self.ranked = ranked

    def search(self, question):
        return self.ranked, 1.0, 2.0


class FakeGenerator:
    def __init__(self, text="Hot Jupiters migrate [1]. Also [2, 9] and [7].", stop="end_turn"):
        self.text, self.stop, self.calls = text, stop, []

    def generate(self, question, passages):
        self.calls.append((question, passages))
        return self.text, self.stop, "claude-sonnet-5-5"


RANKED = [(3, 5.0), (0, 4.0), (6, 3.5), (1, 1.0), (2, 0.5), (4, 0.1), (5, -1.0), (7, -2.0)]


def make(gen=None, ranked=RANKED):
    return AskPipeline(FakeRetriever(ranked), gen or FakeGenerator(), PASSAGES, TITLES)


def test_check_citations():
    clean, cited, removed = check_citations("A [1]. B [2, 6] and [6]. C [3][0].", 5)
    assert clean == "A [1]. B [2] and. C [3]."
    assert cited == [1, 2, 3]
    assert removed == 3
    assert check_citations("no cites", 5) == ("no cites", [], 0)


def test_snippet():
    assert snippet("short  text\n") == "short text"
    s = snippet("word " * 200)
    assert len(s) <= SNIPPET_CHARS and s.endswith("…") and not s.endswith(" …")


def test_user_message_numbers_passages():
    msg = build_user_message("Why?", [
        {"title": "T1", "section_title": "S", "text": "x"},
        {"title": "T2", "section_title": "", "text": "y"}])
    assert '<passage n="1">\nT1 | S\nx' in msg
    assert '<passage n="2">\nT2\ny' in msg
    assert msg.endswith("<question>\nWhy?\n</question>")


def test_ask_uses_top_k_and_maps_citations():
    gen = FakeGenerator()
    out = make(gen).ask("q")
    _, ctx = gen.calls[0]
    assert [c["passage_id"] for c in ctx] == [PASSAGES[i]["passage_id"] for i in (3, 0, 6, 1, 2)]
    assert out["status"] == "ok"
    assert out["answer"] == "Hot Jupiters migrate [1]. Also [2] and."
    assert [(c["n"], c["passage_id"]) for c in out["citations"]] == [
        (1, PASSAGES[3]["passage_id"]), (2, PASSAGES[0]["passage_id"])]
    assert out["citations"][0]["url"] == "https://arxiv.org/abs/2401.00003"
    assert len(out["citations"][0]["snippet"]) <= SNIPPET_CHARS
    assert out["citation_check"] == {"removed_out_of_range": 2, "no_citations": False}
    assert out["top_rerank_score"] == 5.0
    assert [r["rank"] for r in out["results"]] == list(range(1, 9))
    assert out["results"][0]["title"] == "Paper 3"


def test_ask_no_citations_and_refusal():
    out = make(FakeGenerator("Not covered.")).ask("q")
    assert out["citation_check"]["no_citations"] is True
    out = make(FakeGenerator("partial [1]", stop="refusal")).ask("q")
    assert out["status"] == "refused" and out["answer"] == "" and out["citations"] == []


def test_ask_no_passages_skips_generation():
    gen = FakeGenerator()
    out = make(gen, ranked=[]).ask("q")
    assert out["status"] == "no_passages" and gen.calls == [] and out["top_rerank_score"] is None


def test_generator_request_shape():
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="thinking"),
                                        SimpleNamespace(type="text", text=" Answer [1] ")],
                               stop_reason="end_turn", model="claude-sonnet-5-5")

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    text, stop, model = Generator(client).generate("q", [{"title": "T", "section_title": "", "text": "x"}])
    assert (text, stop, model) == ("Answer [1]", "end_turn", "claude-sonnet-5-5")
    assert sent["model"] == "claude-sonnet-5-5" and sent["fallbacks"] == "default"
    assert sent["max_tokens"] >= 16000


def test_api():
    client = TestClient(create_app(make()))
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"question": "  why   hot jupiters? "})
    assert r.status_code == 200 and r.json()["question"] == "why hot jupiters?"
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
