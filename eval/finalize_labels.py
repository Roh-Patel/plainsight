"""T20: merge human review grades with the Sonnet 5.5 grades into final labels (D066).

  python -m eval.finalize_labels          dry run: print agreement and exclusions, write nothing
  python -m eval.finalize_labels --write  write label_audit.jsonl, qrels.tsv, label_agreement.json
                                          (refuses to overwrite)

Final grade: the human reviewer's where one exists, otherwise the shared P1/P2 grade.
Agreement is computed on the 250-pair random sample; the headline is unweighted kappa between
the reviewer and the LLM on sample pairs where P1 = P2. Stop rule: headline kappa < 0.60.
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from eval.agreement import agreement, bootstrap_ci, confusion, kappa
from eval.review_sheet import KEY, read_tsv

POOL = Path("data/eval/pool.jsonl")
GRADES = Path("data/eval/raw/main.jsonl")
AUDIT = Path("data/eval/label_audit.jsonl")
QRELS = Path("data/eval/qrels.tsv")
AGREE = Path("data/eval/label_agreement.json")
KAPPA_FLOOR = 0.60


def compare(a, b):
    lin = lambda x, y: kappa(x, y, "linear")
    return {"n": len(a), "agreement": agreement(a, b),
            "kappa": kappa(a, b), "kappa_ci95": bootstrap_ci(a, b, kappa),
            "kappa_linear": lin(a, b), "kappa_linear_ci95": bootstrap_ci(a, b, lin),
            "confusion_rows_first_cols_second": confusion(a, b).tolist()}


def build():
    pool = [json.loads(l) for l in POOL.read_text(encoding="utf-8").splitlines() if l.strip()]
    llm = {}
    for line in GRADES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            llm.setdefault((r["qid"], r["passage_id"]), {})[r["version"]] = r["grade"]
    key = json.loads(KEY.read_text(encoding="utf-8"))["items"]
    human = {}
    for item, (g, _) in read_tsv().items():
        if g is None:
            sys.exit(f"{item} is ungraded; finish the review first")
        human[(key[item]["qid"], key[item]["passage_id"])] = g
    rows = []
    for r in pool:
        k = (r["qid"], r["passage_id"])
        p1, p2 = llm[k]["p1"], llm[k]["p2"]
        disagree = p1 is None or p2 is None or p1 != p2
        rev = human.get(k)
        if (r["in_sample"] or disagree) != (rev is not None):
            sys.exit(f"{k}: review set membership does not match the human grades")
        final = rev if rev is not None else p1
        rows.append({"qid": r["qid"], "passage_id": r["passage_id"], "p1": p1, "p2": p2, "reviewer": rev,
                     "in_sample": r["in_sample"], "disagree": disagree, "final": final,
                     "source": "reviewer" if rev is not None else "llm"})
    return rows


def stats(rows):
    s = [r for r in rows if r["in_sample"]]
    s_agree = [r for r in s if not r["disagree"]]
    d = [r for r in rows if r["disagree"]]
    out = {
        "headline_reviewer_vs_llm_sample_p1_eq_p2": compare([r["reviewer"] for r in s_agree], [r["p1"] for r in s_agree]),
        "reviewer_vs_p1_sample": compare([r["reviewer"] for r in s], [r["p1"] for r in s]),
        "reviewer_vs_p2_sample": compare([r["reviewer"] for r in s], [r["p2"] for r in s]),
        "p1_vs_p2_pool": compare([r["p1"] for r in rows], [r["p2"] for r in rows]),
        "disagreements_reviewer_sided_with": dict(Counter(
            "p1" if r["reviewer"] == r["p1"] else "p2" if r["reviewer"] == r["p2"] else "neither" for r in d)),
        "n_pool": len(rows), "n_sample": len(s), "n_sample_p1_eq_p2": len(s_agree), "n_disagree": len(d),
        "n_reviewed": sum(r["reviewer"] is not None for r in rows),
        "final_grade_counts": {str(g): c for g, c in sorted(Counter(r["final"] for r in rows).items())},
    }
    best = {}
    for r in rows:
        best[r["qid"]] = max(best.get(r["qid"], 0), r["final"])
    out["excluded_no_grade2"] = sorted(q for q, g in best.items() if g < 2)
    out["excluded_no_grade1"] = sorted(q for q, g in best.items() if g < 1)
    out["n_questions_kept"] = sum(g == 2 for g in best.values())
    return out


def show(st):
    for name in ("headline_reviewer_vs_llm_sample_p1_eq_p2", "reviewer_vs_p1_sample", "reviewer_vs_p2_sample", "p1_vs_p2_pool"):
        c = st[name]
        print(f"{name}: n {c['n']}, agreement {c['agreement']:.3f}, kappa {c['kappa']:.3f} "
              f"[{c['kappa_ci95'][0]:.3f}, {c['kappa_ci95'][1]:.3f}], linear {c['kappa_linear']:.3f} "
              f"[{c['kappa_linear_ci95'][0]:.3f}, {c['kappa_linear_ci95'][1]:.3f}]")
        print(f"   confusion (rows first rater, cols second): {c['confusion_rows_first_cols_second']}")
    print("disagreements, reviewer sided with:", st["disagreements_reviewer_sided_with"])
    print("final grade counts:", st["final_grade_counts"])
    print(f"questions kept {st['n_questions_kept']}; excluded (no grade 2) {len(st['excluded_no_grade2'])}: "
          f"{st['excluded_no_grade2']}")
    h = st["headline_reviewer_vs_llm_sample_p1_eq_p2"]["kappa"]
    print(f"stop rule: headline kappa {h:.3f} {'< 0.60, STOP before T21' if h < KAPPA_FLOOR else '>= 0.60, passes'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rows = build()
    st = stats(rows)
    show(st)
    if not args.write:
        print("dry run, nothing written (use --write)")
        return
    if any(p.exists() for p in (AUDIT, QRELS, AGREE)):
        sys.exit("label files exist; refusing to overwrite")
    with AUDIT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with QRELS.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(f"{r['qid']}\t0\t{r['passage_id']}\t{r['final']}\n")
    st["created"] = datetime.now().isoformat(timespec="seconds")
    st["bootstrap"] = {"n": 10000, "seed": 0, "method": "percentile, items resampled with replacement"}
    AGREE.write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {AUDIT}, {QRELS}, {AGREE}")


if __name__ == "__main__":
    main()
