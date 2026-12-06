"""T21 ablation: per-query metrics, bootstrap CIs, paired tests with Holm (D028, D029, D066, D067).

Writes results/per_query/{system}.jsonl (min_grade 2 and 1), results/{experiment}.json
and results/{experiment}.md. Refuses to overwrite the summary.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from eval.evaluate import evaluate_run
from eval.loaders import load_passage_ids, load_qrels, load_run
from eval.stats import (bootstrap_indices, cluster_bootstrap_indices, holm, mean_ci,
                        paired_randomization)

SYSTEMS = ["bm25", "dense_base", "hybrid_base", "hybrid_base_rerank_base",
           "hybrid_ft_embed", "hybrid_ft_embed_rerank_ft", "dense_ft"]
COMPARISONS = [  # (baseline, treatment), D060 + D067
    ("bm25", "dense_base"),
    ("dense_base", "hybrid_base"),
    ("hybrid_base", "hybrid_base_rerank_base"),
    ("hybrid_base_rerank_base", "hybrid_ft_embed"),
    ("hybrid_ft_embed", "hybrid_ft_embed_rerank_ft"),
    ("dense_base", "dense_ft"),
    ("hybrid_base_rerank_base", "hybrid_ft_embed_rerank_ft"),
]
METRICS = ["ndcg@10", "recall@10", "recall@20", "mrr@10", "paper_hit@10",
           "judged@10", "judged@20"]
PRIMARY = "ndcg@10"
STYLES = ["layperson", "confused_undergrad", "half_remembered_term"]
TAGS = ["numeric", "multi_paper", "acronym", "untagged"]
# D066 exclusion, recorded at T20. The runner recomputes it and refuses to go on if it differs.
EXCLUDED_D066 = sorted(f"eval-{n:04d}" for n in (
    6, 18, 28, 29, 34, 41, 52, 58, 72, 82, 84, 85, 94, 104, 108, 110, 114, 115,
    118, 119, 121, 122))


def cname(a: str, b: str) -> str:
    return f"{a} -> {b}"


def load_questions(path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {q["qid"]: q for q in map(json.loads, f)}


def load_families(path) -> dict[str, str]:
    fam = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                topic, family, _ = (x.strip() for x in line.split("|"))
                fam[topic] = family
    return fam


def kept_questions(qrels, questions) -> tuple[list[str], list[str]]:
    if set(qrels) != set(questions):
        raise ValueError("qrels and questions cover different qids")
    kept = sorted(q for q, j in qrels.items() if any(g >= 2 for g in j.values()))
    excluded = sorted(set(questions) - set(kept))
    if excluded != EXCLUDED_D066:
        raise ValueError(f"exclusion differs from D066 record: {excluded}")
    return kept, excluded


def summarise(per, qids, idx) -> dict:
    """per: system -> qid -> metric -> value. Mean and CI per system and metric."""
    return {s: {m: mean_ci([per[s][q][m] for q in qids], idx) for m in METRICS}
            for s in SYSTEMS}


def analyse(per2, per1, kept, questions, families, n_boot, n_perm, seed) -> dict:
    n = len(kept)
    idx = bootstrap_indices(n, n_boot, seed)
    col = lambda per, s, m: np.array([per[s][q][m] for q in kept])

    out = {"systems": summarise(per2, kept, idx),
           "systems_grade1": summarise(per1, kept, idx)}

    clusters = [families[questions[q]["topic"]] for q in kept]
    cidx = cluster_bootstrap_indices(clusters, n_boot, seed)
    pvals, comps = {}, {}
    for a, b in COMPARISONS:
        k = cname(a, b)
        d = col(per2, b, PRIMARY) - col(per2, a, PRIMARY)
        pvals[k] = paired_randomization(d, n_perm, seed)
        comps[k] = {"baseline": a, "treatment": b,
                    "diff": {m: mean_ci(col(per2, b, m) - col(per2, a, m), idx)
                             for m in METRICS},
                    "diff_grade1": {m: mean_ci(col(per1, b, m) - col(per1, a, m), idx)
                                    for m in METRICS},
                    "cluster_ci95_ndcg@10": mean_ci(d, cidx)["ci95"],
                    "wins_ties_losses": [int((d > 0).sum()), int((d == 0).sum()),
                                         int((d < 0).sum())]}
    for k, h in holm(pvals).items():
        comps[k]["test"] = h
    out["comparisons"] = comps

    groups = {f"style={s}": [q for q in kept if questions[q]["style"] == s] for s in STYLES}
    for t in TAGS:
        groups[f"tag={t}"] = [q for q in kept if (t in questions[q]["tags"]) or
                              (t == "untagged" and not questions[q]["tags"])]
    out["breakdowns"] = {}
    for g, qs in groups.items():
        gidx = bootstrap_indices(len(qs), n_boot, seed)
        pos = {q: i for i, q in enumerate(kept)}
        sel = [pos[q] for q in qs]
        out["breakdowns"][g] = {
            "n": len(qs),
            "systems": {s: mean_ci(col(per2, s, PRIMARY)[sel], gidx) for s in SYSTEMS},
            "comparisons": {cname(a, b): mean_ci((col(per2, b, PRIMARY) -
                                                  col(per2, a, PRIMARY))[sel], gidx)
                            for a, b in COMPARISONS}}
    out["n_families"] = len(set(clusters))
    return out


def fmt(r: dict, signed: bool = False) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    lo, hi = r["ci95"]
    return f"{f.format(r['mean'])} [{f.format(lo)}, {f.format(hi)}]"


def to_markdown(res: dict) -> str:
    L = [f"# {res['experiment']} ({res['date']})", "",
         f"{res['n_questions']} questions scored; {len(res['excluded'])} excluded by D066 "
         f"(no grade-2 passage): {', '.join(res['excluded'])}.", "",
         "Means with 95% percentile bootstrap CIs (10,000 resamples, seed 0). "
         "Recall is pooled recall against judged passages.", "",
         "## Systems (relevance grade >= 2)", "",
         "| System | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for s in SYSTEMS:
        L.append(f"| {s} | " + " | ".join(fmt(res["systems"][s][m]) for m in METRICS) + " |")
    L += ["", "## Pre-declared comparisons, nDCG@10 (D067)", "",
          "Two-sided paired randomization test (10,000 sign flips, seed 0), Holm over seven, "
          "family-wise alpha 0.05. Cluster CI resamples the 12 topic families (sensitivity only).",
          "", "| Comparison | Diff [95% CI] | Cluster CI | W/T/L | p | p (Holm) | Reject |",
          "|---|---|---|---|---|---|---|"]
    for k, c in res["comparisons"].items():
        t, cl = c["test"], c["cluster_ci95_ndcg@10"]
        L.append(f"| {k} | {fmt(c['diff'][PRIMARY], True)} | [{cl[0]:+.3f}, {cl[1]:+.3f}] | "
                 f"{'/'.join(map(str, c['wins_ties_losses']))} | {t['p']:.4f} | "
                 f"{t['p_holm']:.4f} | {'yes' if t['reject'] else 'no'} |")
    sec = [m for m in METRICS if m != PRIMARY and not m.startswith("judged")]
    L += ["", "## Comparisons, secondary metrics (CIs only, no tests)", "",
          "| Comparison | " + " | ".join(sec) + " |", "|---" * (len(sec) + 1) + "|"]
    for k, c in res["comparisons"].items():
        L.append(f"| {k} | " + " | ".join(fmt(c["diff"][m], True) for m in sec) + " |")
    L += ["", "## Breakdowns, nDCG@10 (descriptive only)", "",
          "| Group | n | " + " | ".join(SYSTEMS) + " |", "|---" * (len(SYSTEMS) + 2) + "|"]
    for g, b in res["breakdowns"].items():
        L.append(f"| {g} | {b['n']} | " + " | ".join(fmt(b["systems"][s]) for s in SYSTEMS)
                 + " |")
    L += ["", "| Group | n | " + " | ".join(cname(a, b) for a, b in COMPARISONS) + " |",
          "|---" * (len(COMPARISONS) + 2) + "|"]
    for g, b in res["breakdowns"].items():
        L.append(f"| {g} | {b['n']} | " + " | ".join(
            fmt(b["comparisons"][cname(a, c)], True) for a, c in COMPARISONS) + " |")
    L += ["", "## Appendix: relevance grade >= 1", "",
          "nDCG@10 and judged@k do not depend on the threshold.", "",
          "| System | " + " | ".join(sec) + " |", "|---" * (len(sec) + 1) + "|"]
    for s in SYSTEMS:
        L.append(f"| {s} | " + " | ".join(fmt(res["systems_grade1"][s][m]) for m in sec)
                 + " |")
    L += ["", f"Excluded (D066): {', '.join(res['excluded'])}.", ""]
    return "\n".join(L)


def write_per_query(path: Path, system: str, per2, per1, kept) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for mg, per in ((2, per2), (1, per1)):
            for q in kept:
                f.write(json.dumps({"qid": q, "system": system, "min_grade": mg,
                                    **per[q]}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="ablation-v1")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--qrels", default="data/eval/qrels.tsv")
    ap.add_argument("--questions", default="data/eval/questions.jsonl")
    ap.add_argument("--topics", default="data/eval/topics.txt")
    ap.add_argument("--passages", default="data/processed/passages.jsonl")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    jpath, mpath = out_dir / f"{a.experiment}.json", out_dir / f"{a.experiment}.md"
    if jpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")

    valid = load_passage_ids(a.passages)
    qrels = load_qrels(a.qrels, valid)
    questions = load_questions(a.questions)
    families = load_families(a.topics)
    kept, excluded = kept_questions(qrels, questions)
    qk = {q: qrels[q] for q in kept}

    per2, per1 = {}, {}
    for s in SYSTEMS:
        run = load_run(Path(a.runs_dir) / f"{s}.jsonl", valid, s)
        if set(run) != set(questions):
            raise ValueError(f"{s}: run covers different qids")
        run = {q: run[q] for q in kept}
        per2[s], per1[s] = evaluate_run(run, qk, 2), evaluate_run(run, qk, 1)
        write_per_query(out_dir / "per_query" / f"{s}.jsonl", s, per2[s], per1[s], kept)

    res = {"experiment": a.experiment, "date": dt.date.today().isoformat(),
           "n_questions": len(kept), "excluded": excluded,
           "n_boot": 10_000, "n_perm": 10_000, "seed": 0, "alpha": 0.05,
           "primary": PRIMARY, "wandb_run": None}
    res.update(analyse(per2, per1, kept, questions, families, 10_000, 10_000, 0))

    if a.wandb:
        import wandb
        run = wandb.init(project="plainsight", name=a.experiment, job_type="eval",
                         config={k: res[k] for k in ("n_questions", "excluded", "n_boot",
                                                     "n_perm", "seed", "alpha", "primary")})
        res["wandb_run"] = run.id
        for s in SYSTEMS:
            for m in METRICS:
                r = res["systems"][s][m]
                run.summary[f"{s}/{m}"] = r["mean"]
                run.summary[f"{s}/{m}_ci_lo"], run.summary[f"{s}/{m}_ci_hi"] = r["ci95"]
        for k, c in res["comparisons"].items():
            run.summary[f"cmp/{k}/diff"] = c["diff"][PRIMARY]["mean"]
            run.summary[f"cmp/{k}/p_holm"] = c["test"]["p_holm"]
        tbl = wandb.Table(columns=["system"] + METRICS,
                          data=[[s] + [res["systems"][s][m]["mean"] for m in METRICS]
                                for s in SYSTEMS])
        run.log({"ablation": tbl})
        run.finish()

    with open(jpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(res))
    print(f"wrote {jpath} and {mpath} ({len(kept)} questions, wandb {res['wandb_run']})")


if __name__ == "__main__":
    main()
