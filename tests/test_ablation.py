import pytest

from eval.ablation import COMPARISONS, METRICS, SYSTEMS, analyse, to_markdown


def _toy():
    kept = [f"q{i}" for i in range(8)]
    questions = {q: {"topic": "t1" if i < 4 else "t2",
                     "style": ["layperson", "confused_undergrad", "half_remembered_term"][i % 3],
                     "tags": (["numeric"] if i % 2 else []) + (["acronym"] if i == 1 else []) + (["multi_paper"] if i == 3 else [])} for i, q in enumerate(kept)}
    families = {"t1": "f1", "t2": "f2"}
    per = {s: {q: {m: (0.1 * k + 0.01 * i) % 1 for m in METRICS}
               for i, q in enumerate(kept)} for k, s in enumerate(SYSTEMS)}
    return per, kept, questions, families


def test_analyse_structure_and_markdown():
    per, kept, questions, families = _toy()
    res = analyse(per, per, kept, questions, families, 200, 200, 0)
    assert set(res["comparisons"]) == {f"{a} -> {b}" for a, b in COMPARISONS}
    assert len(COMPARISONS) == 7 and res["n_families"] == 2
    c = res["comparisons"]["bm25 -> dense_base"]
    assert c["diff"]["ndcg@10"]["mean"] == pytest.approx(0.1)
    assert c["wins_ties_losses"] == [8, 0, 0]
    assert res["breakdowns"]["tag=numeric"]["n"] == 4
    assert res["breakdowns"]["tag=untagged"]["n"] == 4
    res.update({"experiment": "x", "date": "d", "n_questions": 8, "excluded": []})
    md = to_markdown(res)
    assert "| bm25 -> dense_base |" in md and "Holm over seven" in md
