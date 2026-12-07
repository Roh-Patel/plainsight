import pytest

from eval.ablation import SYSTEMS
from eval.t22_analysis import (analyse, overlap, restricted_recall, stems, tertiles,
                               to_markdown)


def test_stems_match_bm25_tokeniser():
    q, p = stems(["Why are hot Jupiters puffy?", "Hot Jupiter radii are inflated."])
    assert "jupit" in q and "jupit" in p and "are" not in q  # stemmed, stopword dropped
    assert overlap(q, p) == pytest.approx(len(q & p) / len(q))
    with pytest.raises(ValueError):
        overlap(set(), p)


def test_tertiles_sorted_with_qid_ties():
    vals = {f"q{i}": v for i, v in enumerate([0.5, 0.1, 0.5, 0.9, 0.1, 0.3])}
    t = tertiles(vals)
    assert t == {"low": ["q1", "q4"], "mid": ["q5", "q0"], "high": ["q2", "q3"]}
    with pytest.raises(ValueError):
        tertiles({"a": 1.0})


def test_restricted_recall():
    assert restricted_recall(["a", "b", "c"], {"b", "z"}, 2) == 0.5
    assert restricted_recall(["a", "b", "c"], {"c"}, 2) == 0.0
    with pytest.raises(ValueError):
        restricted_recall(["a"], set(), 10)


def test_analyse_toy():
    kept = [f"q{i}" for i in range(6)]
    qs = {q: {"style": "layperson", "tags": ["numeric"] if i % 2 else []}
          for i, q in enumerate(kept)}
    ndcg = {s: {q: 0.1 * k + 0.05 * i for i, q in enumerate(kept)}
            for k, s in enumerate(SYSTEMS)}
    ov = {q: i / 10 for i, q in enumerate(kept)}
    gbs = {q: {"train": {"p1"}, "val": set(), "test": {"p2"} if i < 4 else set()}
           for i, q in enumerate(kept)}
    runs = {s: {q: ["p2", "x"] if k > 3 else ["x", "p1"] for q in kept}
            for k, s in enumerate(SYSTEMS)}
    res = analyse(kept, ndcg, ov, qs, {q: 2 for q in kept}, gbs, runs, {"q0"}, 200, 200, 0)
    assert [res["buckets"][b]["n"] for b in ("low", "mid", "high")] == [2, 2, 2]
    assert res["held_out"]["n_both"] == 4 and res["held_out"]["n_test_gold"] == 4
    hb = res["held_out"]["pairs"]["headline"]["recall@10"]
    assert hb["gain_test_gold"]["mean"] == pytest.approx(1.0)  # system 3 -> 5 finds p2
    assert hb["gain_train_gold"]["mean"] == pytest.approx(-1.0)
    assert res["exposure"]["exposed"]["n"] == 1
    assert set(res["gap_tests"]) == {"headline", "embedder"}
    res.update({"experiment": "x", "date": "d", "n_questions": 6, "excluded": [],
                "refusal_cluster": {"n": 0, "qids": []}})
    assert "Pre-declared test" in to_markdown(res)
