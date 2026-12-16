"""T30 failure analysis and case sheet (D077). Made-up inputs only."""
import pytest

from app.calibrate_abstain import wilson as app_wilson
from eval.ablation import SYSTEMS
from eval.failure_analysis import (BASE, FT, REFUSAL_RE, analyse, failure_stage, lost_passages,
                                   mean, paper_coverage, rate, to_markdown, token_loss, wilson)
from eval.failure_cases import CODES, block, read_codes

FILL = [f"X::000::{i:03d}" for i in range(50)]


def ranked(*at):
    """50 results with the given passages at the given 1-based ranks."""
    r = list(FILL)
    for pid, rank in at:
        r[rank - 1] = pid
    return r


def test_failure_stage():
    assert failure_stage(ranked(("g", 10)), {"g"}) is None
    assert failure_stage(ranked(("g", 11)), {"g"}) == "reranker"
    assert failure_stage(ranked(), {"g"}) == "first_stage"


def test_lost_passages():
    base = ranked(("a", 1), ("b", 2), ("c", 3), ("d", 20))
    ft = ranked(("a", 5), ("b", 30))
    # a kept, b ranked out, c absent, d was never in the base top 10
    assert lost_passages(base, ft, {"a", "b", "c", "d"}) == {"absent": 1, "ranked_out": 1}


def test_token_loss():
    # tokens: k2, 18b, 3, 5, what (s removed), star, g; "a", "i" and "the" are excluded
    got = token_loss("The K2-18b 3.5 what's a star, I g", {"the"})
    assert got == {"tokens": 7, "lost": 3, "split": 2}
    assert token_loss("close-in planets", set()) == {"tokens": 3, "lost": 0, "split": 0}


def test_token_loss_agrees_with_bm25_tokeniser():
    import bm25s
    toks = bm25s.tokenize(["K2 3.5 g star"], stopwords=None, return_ids=False,
                          show_progress=False)[0]
    assert toks == ["k2", "star"]


def test_rate_mean_and_wilson():
    assert wilson(3, 20) == pytest.approx(app_wilson(3, 20))
    assert rate([True, False])["ci95"] is None and rate([])["rate"] is None
    assert rate([1, 0, 0, 0, 0])["rate"] == 0.2
    assert mean([1.0, 2.0]) == {"n": 2, "mean": 1.5, "ci95": None}


def test_paper_coverage_and_refusal_regex():
    gold = {"A::0::0", "A::0::1", "B::0::0"}
    assert paper_coverage(["A::0::0", "A::0::1"], gold) == 0.5
    assert REFUSAL_RE.search("Dust-settling speeds") and not REFUSAL_RE.search("dust particles")


def test_analyse_toy():
    kept = ["q1", "q2", "q3"]
    qs = {"q1": {"style": "layperson", "tags": ["acronym"]},
          "q2": {"style": "layperson", "tags": []},
          "q3": {"style": "confused_undergrad", "tags": ["numeric", "acronym"]}}
    gold = {"q1": {"A::0::0"}, "q2": {"B::0::0", "C::0::0"}, "q3": {"D::0::0"}}
    good = {"q1": ranked(("A::0::0", 1)), "q2": ranked(("B::0::0", 1)), "q3": ranked()}
    runs = {s: good for s in SYSTEMS}
    runs[FT] = {"q1": ranked(("A::0::0", 12)), "q2": ranked(("B::0::0", 1), ("C::0::0", 2)),
                "q3": ranked()}
    ndcg = {BASE: {"q1": 1.0, "q2": 0.5, "q3": 0.0}, FT: {"q1": 0.0, "q2": 1.0, "q3": 0.0}}
    loss = {q: {"tokens": 4, "lost": int(q == "q3"), "split": 0} for q in kept}
    res = analyse(kept, qs, gold, runs, ndcg, loss, dict(zip(kept, ("low", "mid", "high"))),
                  {"q2"}, n_boot=50)
    assert res["rates"]["all"]["failure"][FT]["k"] == 2
    assert res["rates"]["all"]["failure"][BASE]["k"] == 1
    assert res["rates"]["tag=acronym"]["n"] == 2 and res["rates"]["all"]["regression"]["k"] == 1
    assert res["stage"]["failures"][FT]["all"] == {"first_stage": 1, "reranker": 1}
    assert res["stage"]["regressions"]["all"]["lost_ranked_out"] == 1
    assert res["stage"]["failure_overlap"] == {"both": 1, "only_system_4": 0, "only_system_6": 1}
    assert res["tokeniser"]["failure"]["affected"][FT]["k"] == 1
    assert res["multi_paper"]["tag=untagged"]["coverage@10"][BASE]["mean"] == 0.5
    assert res["gold_count"]["few"]["all"]["n"] == 3 and res["gold_count"]["many"]["all"]["n"] == 0
    assert res["refusal_cluster"]["matched"]["headline_gain"]["mean"] == 0.5
    res.update({"experiment": "x", "date": "d", "n_questions": 3, "excluded": []})
    assert "only system 6: 1" in to_markdown(res)


def test_case_block_and_codes():
    text = {p: {"embed_text": f"Title {p} | S | t", "section_title": "", "text": f"body {p}"}
            for p in ("g", "r")}
    b = block("q1", "why?", {"g"}, ["r"], {"g": 2}, text)
    assert "Question: why?" in b and "[gold 1] Title g" in b and "rank 1, grade unjudged" in b
    tsv = "qid\tcause\tnote\nq1\tAcronym\tprivate\nq2\t\t\n"
    assert read_codes(tsv, ["q1", "q2"]) == {"q1": "acronym", "q2": ""}
    assert list(CODES)[0] == "number" and list(CODES)[-1] == "other"
    for bad in ("qid\tcause\nq1\tnonsense\n", "qid\tcause\nq9\tother\n", "qid\tcause\n"):
        with pytest.raises(ValueError):
            read_codes(bad, ["q1"])
