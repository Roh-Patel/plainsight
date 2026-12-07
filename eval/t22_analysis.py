"""T22: vocabulary-gap buckets, held-out vs train gold, exposure split, charts (D068).

Reads results/per_query/{system}.jsonl (T21), runs/, qrels, questions, passages.
Writes results/{experiment}.json|.md and results/charts/*.png|svg. IDs and numbers
only: no question or passage text leaves this script. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from eval.ablation import COMPARISONS, SYSTEMS, cname, kept_questions, load_questions
from eval.loaders import load_passage_ids, load_qrels, load_run
from eval.stats import (bootstrap_indices, holm, mean_ci, two_group_permutation)

PRIMARY = "ndcg@10"
HEADLINE = ("hybrid_base_rerank_base", "hybrid_ft_embed_rerank_ft")
EMBEDDER = ("dense_base", "dense_ft")
CONTRASTS = {"headline": HEADLINE, "embedder": EMBEDDER}
BUCKETS = ["low", "mid", "high"]
EXPOSURE_SIM = 0.85
REFUSAL_RE = re.compile(r"aerosol|particle|granular", re.IGNORECASE)
STYLES = ["layperson", "confused_undergrad", "half_remembered_term"]
TAGS = ["numeric", "multi_paper", "acronym"]
GAP_CHART_SYSTEMS = ["bm25", "dense_base", "dense_ft", "hybrid_base_rerank_base",
                     "hybrid_ft_embed_rerank_ft"]


# ---------- pure helpers ----------

def stems(texts: list[str]) -> list[set[str]]:
    """Unique stems per text, tokenised exactly as the BM25 index (D020)."""
    import bm25s
    import Stemmer
    toks = bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"),
                          return_ids=False, show_progress=False)
    return [set(t) for t in toks]


def overlap(q: set[str], p: set[str]) -> float:
    if not q:
        raise ValueError("question has no stems")
    return len(q & p) / len(q)


def tertiles(values: dict[str, float]) -> dict[str, list[str]]:
    """Split ids sorted by (value, id) into three equal buckets. Needs len % 3 == 0."""
    order = sorted(values, key=lambda k: (values[k], k))
    if len(order) % 3:
        raise ValueError(f"{len(order)} items do not split into equal tertiles")
    n = len(order) // 3
    return {"low": order[:n], "mid": order[n:2 * n], "high": order[2 * n:]}


def restricted_recall(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        raise ValueError("empty gold set")
    return len(gold & set(ranked[:k])) / len(gold)


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


# ---------- analysis ----------

def group_report(qids, ndcg, n_boot, seed) -> dict:
    idx = bootstrap_indices(len(qids), n_boot, seed)
    col = lambda s: np.array([ndcg[s][q] for q in qids])
    return {"n": len(qids),
            "systems": {s: mean_ci(col(s), idx) for s in SYSTEMS},
            "comparisons": {cname(a, b): mean_ci(col(b) - col(a), idx)
                            for a, b in COMPARISONS}}


def composition(qids, questions, n_gold) -> dict:
    return {"style": {s: sum(questions[q]["style"] == s for q in qids) for s in STYLES},
            "tag": {t: sum(t in questions[q]["tags"] for q in qids) for t in TAGS}
            | {"untagged": sum(not questions[q]["tags"] for q in qids)},
            "mean_grade2": float(np.mean([n_gold[q] for q in qids]))}


def analyse(kept, ndcg, ov, questions, n_gold, gold_by_split, runs, exposed,
            n_boot=10_000, n_perm=10_000, seed=0) -> dict:
    out: dict = {}
    # vocabulary gap
    buckets = tertiles({q: ov[q] for q in kept})
    out["buckets"] = {
        b: {"range": [ov[qs[0]], ov[qs[-1]]], **composition(qs, questions, n_gold),
            **group_report(qs, ndcg, n_boot, seed)} for b, qs in buckets.items()}
    gain = {name: {q: ndcg[t][q] - ndcg[a][q] for q in kept}
            for name, (a, t) in CONTRASTS.items()}
    pvals, tests = {}, {}
    for name in CONTRASTS:
        lo = [gain[name][q] for q in buckets["low"]]
        hi = [gain[name][q] for q in buckets["high"]]
        pvals[name] = two_group_permutation(lo, hi, n_perm, seed)
        tests[name] = {"pair": cname(*CONTRASTS[name]),
                       "gain_low": float(np.mean(lo)), "gain_high": float(np.mean(hi)),
                       "low_minus_high": float(np.mean(lo) - np.mean(hi)),
                       "spearman_gain_vs_overlap": spearman(
                           [ov[q] for q in kept], [gain[name][q] for q in kept])}
    for name, h in holm(pvals).items():
        tests[name]["test"] = h
    out["gap_tests"] = tests
    out["spearman_overlap_vs_grade2"] = spearman([ov[q] for q in kept],
                                                 [n_gold[q] for q in kept])

    # held-out vs train gold (D034)
    both = [q for q in kept if gold_by_split[q]["test"] and gold_by_split[q]["train"]]
    test_any = [q for q in kept if gold_by_split[q]["test"]]
    rec = {(s, sp, k, q): restricted_recall(runs[s][q], gold_by_split[q][sp], k)
           for s in SYSTEMS for k in (10, 20)
           for sp, qs in (("test", test_any), ("train", both)) for q in qs}
    bidx = bootstrap_indices(len(both), n_boot, seed)
    tidx = bootstrap_indices(len(test_any), n_boot, seed)
    arr = lambda s, sp, k, qs: np.array([rec[(s, sp, k, q)] for q in qs])
    held = {"n_both": len(both), "n_test_gold": len(test_any), "systems": {},
            "pairs": {}}
    for s in SYSTEMS:
        held["systems"][s] = {}
        for k in (10, 20):
            t, r = arr(s, "test", k, both), arr(s, "train", k, both)
            held["systems"][s][f"recall@{k}"] = {
                "test_gold": mean_ci(t, bidx), "train_gold": mean_ci(r, bidx),
                "test_minus_train": mean_ci(t - r, bidx),
                "test_gold_all": mean_ci(arr(s, "test", k, test_any), tidx)}
    for name, (a, b) in CONTRASTS.items():
        held["pairs"][name] = {"pair": cname(a, b)}
        for k in (10, 20):
            gt = arr(b, "test", k, both) - arr(a, "test", k, both)
            gr = arr(b, "train", k, both) - arr(a, "train", k, both)
            held["pairs"][name][f"recall@{k}"] = {
                "gain_test_gold": mean_ci(gt, bidx), "gain_train_gold": mean_ci(gr, bidx),
                "gain_test_minus_train": mean_ci(gt - gr, bidx)}
    out["held_out"] = held

    # exposure (D047)
    exp_q = [q for q in kept if q in exposed]
    rest = [q for q in kept if q not in exposed]
    out["exposure"] = {"exposed": group_report(exp_q, ndcg, n_boot, seed),
                       "not_exposed": group_report(rest, ndcg, n_boot, seed)}
    out["per_question"] = [{"qid": q, "overlap": ov[q], "n_grade2": n_gold[q],
                            "bucket": next(b for b, qs in buckets.items() if q in qs),
                            "exposed": q in exposed} for q in kept]
    return out


# ---------- output ----------

def fmt(r, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(r['mean'])} [{f.format(r['ci95'][0])}, {f.format(r['ci95'][1])}]"


def to_markdown(res) -> str:
    L = [f"# {res['experiment']} ({res['date']})", "",
         f"{res['n_questions']} questions (D066); excluded: {', '.join(res['excluded'])}.",
         "Means with 95% percentile bootstrap CIs (10,000, seed 0). Rules: D068.", "",
         "## Vocabulary gap: lexical-overlap tertiles", "",
         "Overlap = share of question stems (BM25 tokeniser) found in the best-matching "
         "grade-2 passage.", "",
         "| Bucket | n | Overlap range | Mean grade-2 count | Styles (lay/undergrad/half) "
         "| Tags (num/multi/acr/none) |", "|---|---|---|---|---|---|"]
    for b in BUCKETS:
        x = res["buckets"][b]
        L.append(f"| {b} | {x['n']} | {x['range'][0]:.3f} to {x['range'][1]:.3f} | "
                 f"{x['mean_grade2']:.1f} | {'/'.join(str(x['style'][s]) for s in STYLES)} | "
                 f"{'/'.join(str(x['tag'][t]) for t in TAGS + ['untagged'])} |")
    L.append(f"\nSpearman of overlap with grade-2 count: "
             f"{res['spearman_overlap_vs_grade2']:+.3f}.\n")
    L += ["| System | " + " | ".join(BUCKETS) + " |", "|---" * 4 + "|"]
    for s in SYSTEMS:
        L.append(f"| {s} | " + " | ".join(fmt(res["buckets"][b]["systems"][s])
                                          for b in BUCKETS) + " |")
    L += ["", "| Comparison | " + " | ".join(BUCKETS) + " |", "|---" * 4 + "|"]
    for a, c in COMPARISONS:
        k = cname(a, c)
        L.append(f"| {k} | " + " | ".join(fmt(res["buckets"][b]["comparisons"][k], True)
                                          for b in BUCKETS) + " |")
    L += ["", "### Pre-declared test: gain in low minus gain in high (D068)", "",
          "Two-sided permutation test over the 74 low and high questions (10,000, seed 0), "
          "Holm over two, alpha 0.05.", "",
          "| Contrast | Gain low | Gain high | Low - high | p | p (Holm) | Reject "
          "| Spearman (gain, overlap), n = 111 |", "|---|---|---|---|---|---|---|---|"]
    for name, t in res["gap_tests"].items():
        L.append(f"| {name}: {t['pair']} | {t['gain_low']:+.3f} | {t['gain_high']:+.3f} | "
                 f"{t['low_minus_high']:+.3f} | {t['test']['p']:.4f} | "
                 f"{t['test']['p_holm']:.4f} | {'yes' if t['test']['reject'] else 'no'} | "
                 f"{t['spearman_gain_vs_overlap']:+.3f} |")
    h = res["held_out"]
    L += ["", "## Held-out (test-paper) vs train-paper gold (D034)", "",
          f"{h['n_both']} questions have grade-2 passages in both test and train papers; "
          f"{h['n_test_gold']} have any in test papers. Restricted recall: share of that "
          "split's grade-2 passages in the top k. Descriptive.", ""]
    for k in (10, 20):
        L += [f"| System | test gold r@{k} | train gold r@{k} | test - train | "
              f"test gold r@{k} (n = {h['n_test_gold']}) |", "|---|---|---|---|---|"]
        for s in SYSTEMS:
            x = h["systems"][s][f"recall@{k}"]
            L.append(f"| {s} | {fmt(x['test_gold'])} | {fmt(x['train_gold'])} | "
                     f"{fmt(x['test_minus_train'], True)} | {fmt(x['test_gold_all'])} |")
        L.append("")
    L += ["| Contrast | k | Gain on test gold | Gain on train gold | Test - train |",
          "|---|---|---|---|---|"]
    for name, p in h["pairs"].items():
        for k in (10, 20):
            x = p[f"recall@{k}"]
            L.append(f"| {name}: {p['pair']} | {k} | {fmt(x['gain_test_gold'], True)} | "
                     f"{fmt(x['gain_train_gold'], True)} | "
                     f"{fmt(x['gain_test_minus_train'], True)} |")
    e = res["exposure"]
    L += ["", f"## Exposure (D047): synthetic query at max_sim >= {EXPOSURE_SIM}", "",
          f"| | exposed (n = {e['exposed']['n']}) | not exposed (n = {e['not_exposed']['n']}) |",
          "|---|---|---|"]
    for s in SYSTEMS:
        L.append(f"| {s} | {fmt(e['exposed']['systems'][s])} | "
                 f"{fmt(e['not_exposed']['systems'][s])} |")
    for a, c in COMPARISONS:
        k = cname(a, c)
        L.append(f"| {k} | {fmt(e['exposed']['comparisons'][k], True)} | "
                 f"{fmt(e['not_exposed']['comparisons'][k], True)} |")
    r = res["refusal_cluster"]
    L += ["", f"## Refusal cluster (`{REFUSAL_RE.pattern}`)", "",
          f"{r['n']} of {res['n_questions']} questions match in their text or a grade-2 "
          f"passage: {', '.join(r['qids']) or 'none'}. Count only; analysis at T30.", "",
          "Charts: `results/charts/`.", ""]
    return "\n".join(L)


INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # reference slots 1-5


def _axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_charts(res, out_dir: Path, ablation: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2})
    paths = []

    def save(fig, name):
        for ext in ("png", "svg"):
            p = out_dir / f"{name}.{ext}"
            fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
            paths.append(p)
        plt.close(fig)

    # 1. nDCG@10 per system
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = list(reversed(SYSTEMS))
    for i, s in enumerate(order):
        r = ablation["systems"][s][PRIMARY]
        ax.plot(r["ci95"], [i, i], color=SERIES[0], linewidth=2, solid_capstyle="round")
        ax.plot(r["mean"], i, "o", color=SERIES[0], markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(r["ci95"][1] + 0.008, i, f"{r['mean']:.3f}", va="center", color=INK2,
                fontsize=8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("nDCG@10 (mean, 95% bootstrap CI)")
    ax.set_title(f"nDCG@10 by system, {ablation['n_questions']} questions",
                 loc="left", fontsize=10, color=INK)
    _axes(ax)
    save(fig, "ndcg_by_system")

    # 2. vocabulary-gap chart
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    n = len(GAP_CHART_SYSTEMS)
    for j, s in enumerate(GAP_CHART_SYSTEMS):
        xs = np.arange(3) + (j - (n - 1) / 2) * 0.09
        ms = [res["buckets"][b]["systems"][s]["mean"] for b in BUCKETS]
        for x, b in zip(xs, BUCKETS):
            lo, hi = res["buckets"][b]["systems"][s]["ci95"]
            ax.plot([x, x], [lo, hi], color=SERIES[j], linewidth=2, alpha=0.55,
                    solid_capstyle="round")
        ax.plot(xs, ms, "-o", color=SERIES[j], linewidth=2, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=s)
    labels = [f"{b} overlap\n{res['buckets'][b]['range'][0]:.2f}–"
              f"{res['buckets'][b]['range'][1]:.2f}, n = {res['buckets'][b]['n']}"
              for b in BUCKETS]
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("nDCG@10 (mean, 95% CI)")
    ax.set_title("nDCG@10 by question–gold lexical overlap (tertiles)", loc="left",
                 fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _axes(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    save(fig, "vocab_gap")

    # 3. held-out vs train gold recall@20
    h = res["held_out"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, (key, lab) in enumerate((("test_gold", "test-paper gold"),
                                    ("train_gold", "train-paper gold"))):
        for i, s in enumerate(order):
            r = h["systems"][s]["recall@20"][key]
            y = i + (0.15 if j == 0 else -0.15)
            ax.plot(r["ci95"], [y, y], color=SERIES[j], linewidth=2, solid_capstyle="round")
            ax.plot(r["mean"], y, "o", color=SERIES[j], markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2,
                    label=lab if i == 0 else None)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Recall@20 restricted to that split's grade-2 passages (mean, 95% CI)")
    ax.set_title(f"Held-out vs train gold, {h['n_both']} questions with both",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _axes(ax)
    save(fig, "heldout_recall20")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="analysis-v1")
    ap.add_argument("--ablation", default="results/ablation-v1.json")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--per-query-dir", default="results/per_query")
    ap.add_argument("--qrels", default="data/eval/qrels.tsv")
    ap.add_argument("--questions", default="data/eval/questions.jsonl")
    ap.add_argument("--passages", default="data/processed/passages.jsonl")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--overlap", default="data/synthetic/eval_overlap.jsonl")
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
    kept, excluded = kept_questions(qrels, questions)
    gold = {q: {p for p, g in qrels[q].items() if g >= 2} for q in kept}
    need = set().union(*gold.values())
    text = {}
    with open(a.passages, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["passage_id"] in need:
                text[r["passage_id"]] = r["embed_text"]
    splits = json.load(open(a.splits, encoding="utf-8"))
    split_of = {p: s for s in ("train", "val", "test") for p in splits[s]}
    gold_by_split = {q: {sp: {p for p in gold[q] if split_of[p.split("::")[0]] == sp}
                         for sp in ("train", "val", "test")} for q in kept}
    n_gold = {q: len(gold[q]) for q in kept}

    pids = sorted(need)
    pst = dict(zip(pids, stems([text[p] for p in pids])))
    qst = dict(zip(kept, stems([questions[q]["question"] for q in kept])))
    ov = {q: max(overlap(qst[q], pst[p]) for p in gold[q]) for q in kept}

    ndcg = {}
    for s in SYSTEMS:
        with open(Path(a.per_query_dir) / f"{s}.jsonl", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        ndcg[s] = {r["qid"]: r[PRIMARY] for r in rows if r["min_grade"] == 2}
        if set(ndcg[s]) != set(kept):
            raise ValueError(f"{s}: per-query file does not cover the kept questions")
    runs = {s: load_run(Path(a.runs_dir) / f"{s}.jsonl", valid, s) for s in SYSTEMS}
    with open(a.overlap, encoding="utf-8") as f:
        exposed = {r["qid"] for r in map(json.loads, f) if r["max_sim"] >= EXPOSURE_SIM}

    refusal = sorted(q for q in kept if REFUSAL_RE.search(questions[q]["question"])
                     or any(REFUSAL_RE.search(text[p]) for p in gold[q]))

    res = {"experiment": a.experiment, "date": dt.date.today().isoformat(),
           "n_questions": len(kept), "excluded": excluded, "n_boot": 10_000,
           "n_perm": 10_000, "seed": 0, "alpha": 0.05, "wandb_run": None,
           "refusal_cluster": {"n": len(refusal), "qids": refusal}}
    res.update(analyse(kept, ndcg, ov, questions, n_gold, gold_by_split, runs, exposed))

    ablation = json.load(open(a.ablation, encoding="utf-8"))
    charts = make_charts(res, out_dir / "charts", ablation)

    if a.wandb:
        import wandb
        run = wandb.init(project="plainsight", name=a.experiment, job_type="eval",
                         config={"n_questions": len(kept), "seed": 0, "decision": "D068"})
        res["wandb_run"] = run.id
        for name, t in res["gap_tests"].items():
            run.summary[f"gap/{name}/low_minus_high"] = t["low_minus_high"]
            run.summary[f"gap/{name}/p_holm"] = t["test"]["p_holm"]
        run.log({p.stem: wandb.Image(str(p)) for p in charts if p.suffix == ".png"})
        run.finish()

    with open(jpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(res))
    print(f"wrote {jpath}, {mpath}, {len(charts)} chart files (wandb {res['wandb_run']})")


if __name__ == "__main__":
    main()
