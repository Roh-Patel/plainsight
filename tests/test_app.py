"""T23 to T26 /ask: citation and glossary checks, snippets, prompt, levels, go-deeper, abstention and the API, with
fake retrieval and LLM (no GPU, Qdrant or API calls)."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline import (LEVEL_PROMPTS, LEVELS, SNIPPET_CHARS, AskPipeline, Generator,
                          abstains, build_user_message, check_citations, check_glossary,
                          go_deeper, load_threshold, parse_answer, snippet)

PASSAGES = [
    {"passage_id": f"2401.0000{i}::001::000", "paper_id": f"2401.0000{i}",
     "section_title": "Intro" if i % 2 else "", "text": f"Passage {i} on transit  Photometry. " * 40}
    for i in range(8)
]
PAPERS = {p["paper_id"]: (f"Paper {i}", i == 7) for i, p in enumerate(PASSAGES)}  # paper 7 is a review
RANKED = [(3, 5.0), (0, 4.0), (6, 3.5), (1, 1.0), (2, 0.5), (4, 0.1), (5, -1.0), (7, -2.0)]


def answer_json(short="Hot Jupiters migrate [1].", papers="Also [2, 9] and [7].", glossary=None):
    if glossary is None:
        glossary = [{"term": "transit photometry", "definition": " Measuring dimming. ", "n": 2}]
    return json.dumps({"short_answer": short, "papers_say": papers, "glossary": glossary})


class FakeRetriever:
    def __init__(self, ranked):
        self.ranked = ranked

    def search(self, question):
        return self.ranked, 1.0, 2.0


class FakeGenerator:
    def __init__(self, text=None, stop="end_turn"):
        self.text = answer_json() if text is None else text
        self.stop, self.calls = stop, []

    def generate(self, question, passages, level):
        self.calls.append((question, passages, level))
        return self.text, self.stop, "claude-sonnet-5-5"


def make(gen=None, ranked=RANKED):
    return AskPipeline(FakeRetriever(ranked), gen or FakeGenerator(), PASSAGES, PAPERS)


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


def test_parse_answer():
    assert parse_answer(answer_json())["short_answer"] == "Hot Jupiters migrate [1]."
    assert parse_answer("not json") is None
    assert parse_answer(json.dumps({"short_answer": "a", "papers_say": "b"})) is None
    assert parse_answer(answer_json(glossary=[{"term": "x", "definition": "y", "n": "1"}])) is None
    assert parse_answer(answer_json(glossary=[{"term": "x", "definition": "y", "n": True}])) is None


def test_check_glossary():
    texts = ["The Rossiter-McLaughlin  effect was seen.", "Radial velocity data."]
    entries = [
        {"term": "rossiter-mclaughlin effect", "definition": "d", "n": 1},   # case/space-insensitive
        {"term": "radial velocity", "definition": "d", "n": 1},              # wrong passage
        {"term": "radial velocity", "definition": "d", "n": 3},              # out of range
        {"term": "  ", "definition": "d", "n": 2},                           # empty term
        {"term": "Radial velocity", "definition": "d", "n": 2},
    ]
    kept, drops = check_glossary(entries, texts, cap=1)
    assert [g["term"] for g in kept] == ["rossiter-mclaughlin effect"]
    assert drops == {"bad_n": 1, "term_not_in_passage": 2, "over_cap": 1}


def test_ask_uses_top_k_and_maps_citations():
    gen = FakeGenerator()
    out = make(gen).ask("q", "undergrad")
    _, ctx, level = gen.calls[0]
    assert level == "undergrad" and out["level"] == "undergrad"
    assert [c["passage_id"] for c in ctx] == [PASSAGES[i]["passage_id"] for i in (3, 0, 6, 1, 2)]
    assert out["status"] == "ok"
    assert out["short_answer"] == "Hot Jupiters migrate [1]."
    assert out["papers_say"] == "Also [2] and."
    assert [(c["n"], c["passage_id"]) for c in out["citations"]] == [
        (1, PASSAGES[3]["passage_id"]), (2, PASSAGES[0]["passage_id"])]
    assert out["citations"][0]["url"] == "https://arxiv.org/abs/2401.00003"
    assert len(out["citations"][0]["snippet"]) <= SNIPPET_CHARS
    assert out["citation_check"] == {"removed_out_of_range": 2, "no_citations": False}
    assert out["glossary"] == [{"term": "transit photometry", "definition": "Measuring dimming.",
                                "n": 2, "passage_id": PASSAGES[0]["passage_id"],
                                "definition_source": "background"}]
    assert out["glossary_check"] == {"dropped_bad_n": 0, "dropped_term_not_in_passage": 0,
                                     "dropped_over_cap": 0}
    assert out["top_rerank_score"] == 5.0
    assert [r["rank"] for r in out["results"]] == list(range(1, 9))
    assert out["results"][0]["title"] == "Paper 3"


def test_ask_statuses():
    out = make(FakeGenerator(answer_json("Not covered.", "Nothing here.", []))).ask("q")
    assert out["level"] == "layperson" and out["citation_check"]["no_citations"] is True
    out = make(FakeGenerator(answer_json(), stop="refusal")).ask("q")
    assert out["status"] == "refused" and out["short_answer"] == "" and out["citations"] == []
    out = make(FakeGenerator("{broken")).ask("q")
    assert out["status"] == "parse_error" and out["glossary"] == [] and out["papers_say"] == ""
    assert out["citation_check"]["no_citations"] is False
    with pytest.raises(ValueError):
        make().ask("q", "expert")


def test_ask_no_passages_abstains():
    gen = FakeGenerator()
    out = make(gen, ranked=[]).ask("q")
    assert out["status"] == "not_covered" and gen.calls == [] and out["top_rerank_score"] is None
    assert out["go_deeper"] == [] and out["context_passage_ids"] == []


def test_abstains():
    assert abstains(None, None) and abstains(None, 1.0)
    assert not abstains(-50.0, None)          # not calibrated: never abstain on score
    assert abstains(0.99, 1.0) and not abstains(1.0, 1.0) and not abstains(2.0, 1.0)


def test_load_threshold(tmp_path):
    assert load_threshold(tmp_path / "missing.json") is None
    f = tmp_path / "abstain.json"
    f.write_text(json.dumps({"threshold": -1.25, "decision": "D072"}), encoding="utf-8")
    assert load_threshold(f) == -1.25


def test_ask_abstains_below_threshold():
    gen = FakeGenerator()
    pipe = AskPipeline(FakeRetriever(RANKED), gen, PASSAGES, PAPERS, threshold=5.5)
    out = pipe.ask("q", "layperson")
    assert out["status"] == "not_covered" and out["stop_reason"] == "not_covered"
    assert gen.calls == [] and out["model"] is None
    assert out["short_answer"] == out["papers_say"] == "" and out["glossary"] == []
    assert out["citations"] == [] and out["go_deeper"] == [] and out["context_passage_ids"] == []
    assert out["citation_check"]["no_citations"] is False
    assert out["top_rerank_score"] == 5.0 and out["abstain_threshold"] == 5.5
    assert [r["rank"] for r in out["results"]] == list(range(1, 9))   # top 10 still shown
    ok = AskPipeline(FakeRetriever(RANKED), gen, PASSAGES, PAPERS, threshold=5.0).ask("q")
    assert ok["status"] == "ok" and len(gen.calls) == 1 and ok["abstain_threshold"] == 5.0
    assert make().ask("q")["abstain_threshold"] is None


def test_generator_request_shape():
    sent = []

    def create(**kw):
        sent.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="thinking"),
                                        SimpleNamespace(type="text", text=" {} ")],
                               stop_reason="end_turn", model="claude-sonnet-5-5")

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    gen = Generator(client)
    ctx = [{"title": "T", "section_title": "", "text": "x"}]
    assert gen.generate("q", ctx, "grad") == ("{}", "end_turn", "claude-sonnet-5-5")
    for level in LEVELS:
        gen.generate("q", ctx, level)
    kw = sent[0]
    assert kw["model"] == "claude-sonnet-5-5" and kw["fallbacks"] == "default"
    assert kw["max_tokens"] >= 16000
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["system"].endswith(LEVEL_PROMPTS["grad"])
    assert len({k["system"] for k in sent[1:]}) == 3


def test_api():
    gen = FakeGenerator()
    client = TestClient(create_app(make(gen)))
    assert client.get("/health").json() == {"status": "ok", "corpus": "unknown"}
    r = client.post("/ask", json={"question": "  why   hot jupiters? "})
    assert r.status_code == 200 and r.json()["question"] == "why hot jupiters?"
    assert r.json()["level"] == "layperson"
    assert client.post("/ask", json={"question": "q", "level": "grad"}).json()["level"] == "grad"
    assert [c[2] for c in gen.calls] == ["layperson", "grad"]
    assert client.post("/ask", json={"question": "q", "level": "expert"}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422


def test_go_deeper():
    # point_id -> paper; papers A (pids 0, 5), B (1), C (2), D (3), E (4), R review (6, 7), F (8)
    paper = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "A", 6: "R", 7: "R", 8: "F"}
    ranked = [(0, 9.0), (1, 8.0), (2, 7.0), (5, 6.0), (3, 5.0), (6, 4.0), (8, 3.0), (7, 2.0), (4, 1.0)]
    rev = lambda pid: paper[pid] == "R"
    grad = go_deeper(ranked, 2, paper.get, rev, "grad")
    assert grad == [(3, 2, 7.0), (5, 3, 5.0), (6, 6, 4.0)]  # A skipped (in context), one per paper
    lay = go_deeper(ranked, 2, paper.get, rev, "layperson")
    assert lay == [(6, 6, 4.0), (3, 2, 7.0), (5, 3, 5.0)]
    assert go_deeper(ranked, 2, paper.get, rev, "layperson", window=5) == grad  # review beyond window
    assert go_deeper(ranked, 8, paper.get, rev, "undergrad") == [(9, 4, 1.0)]
    assert go_deeper([], 5, paper.get, rev, "grad") == []


def test_ask_go_deeper_fields():
    out = make().ask("q", "undergrad")
    # context = pids 3, 0, 6, 1, 2; remaining 4, 5, 7 (all distinct papers); 7 is a review at rank 8
    assert [(g["rank"], g["passage_id"], g["is_review"]) for g in out["go_deeper"]] == [
        (8, PASSAGES[7]["passage_id"], True), (6, PASSAGES[4]["passage_id"], False),
        (7, PASSAGES[5]["passage_id"], False)]
    g = out["go_deeper"][0]
    assert g["url"] == "https://arxiv.org/abs/2401.00007" and len(g["snippet"]) <= SNIPPET_CHARS
    assert [g["rank"] for g in make().ask("q", "grad")["go_deeper"]] == [6, 7, 8]
