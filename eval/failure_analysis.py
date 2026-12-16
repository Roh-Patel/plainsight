"""T30 failure analysis, parts 1 to 5 of D077. Descriptive only, no tests.

Reads results/per_query/, results/analysis-v1.json (D068 tertiles), runs/, qrels, questions
and passages. Writes results/{experiment}.json|.md. IDs and numbers only: no question or
passage text leaves this script. Refuses to overwrite. Case reading is eval.failure_cases.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

from eval.ablation import STYLES, SYSTEMS, TAGS, kept_questions, load_questions
from eval.loaders import load_passage_ids, load_qrels, load_run
from eval.metrics import paper_of
from eval.stats import bootstrap_indices, mean_ci

PRIMARY = "ndcg@10"
BASE, FT = "hybrid_base_rerank_base", "hybrid_ft_embed_rerank_ft"  # systems 4 and 6
RERANK_DEPTH = 50
MIN_CI_N = 5
FEW_GOLD = 3
BUCKETS = ["low", "mid", "high"]
REFUSAL_RE = re.compile(r"aerosol|condensing[- ]particle|dust[- ]settling|granular[- ]flow"
                        r"|liposome", re.IGNORECASE)
Z95 = 1.959963984540054


# ---------- pure helpers ----------

def wilson(k: int, n: int) -> list[float]:
    p, z = k / n, Z95
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def rate(hits) -> dict:
    hits = list(hits)
    n, k = len(hits), sum(map(bool, hits))
    return {"k": k, "n": n, "rate": k / n if n else None,
            "ci95": wilson(k, n) if n >= MIN_CI_N else None}


def mean(values, n_boot: int = 10_000, seed: int = 0) -> dict:
    v = list(values)
    if not v:
        return {"n": 0, "mean": None, "ci95": None}
    if len(v) < MIN_CI_N:
        return {"n": len(v), "mean": float(np.mean(v)), "ci95": None}
    return {"n": len(v), **mean_ci(v, bootstrap_indices(len(v), n_boot, seed))}


def failed(ranked: list[str], gold: set[str], k: int = 10) -> bool:
    return not gold & set(ranked[:k])


def failure_stage(ranked: list[str], gold: set[str]) -> str | None:
    """None if not a failure. `ranked` is a reranked run holding all its candidates."""
    if not failed(ranked, gold):
        return None
    return "reranker" if gold & set(ranked) else "first_stage"


def lost_passages(base: list[str], ft: list[str], gold: set[str]) -> dict[str, int]:
    """Gold in base's top 10 but not in ft's: absent from ft's candidates, or ranked out."""
    lost = (gold & set(base[:10])) - set(ft[:10])
    return {"absent": len(lost - set(ft)), "ranked_out": len(lost & set(ft))}


def token_loss(question: str, stopwords: set[str]) -> dict[str, int]:
    """Tokens the BM25 regex drops, and digit-bearing terms it splits (D077 part 3)."""
    q = re.sub(r"['’]\w+", "", question.lower())
    toks = [t for t in re.findall(r"\w+", q) if t not in stopwords | {"a", "i"}]
    split = [w for w in q.split() if re.search(r"\d", w) and len(re.findall(r"\w+", w)) > 1]
    return {"tokens": len(toks), "lost": sum(len(t) == 1 for t in toks), "split": len(split)}


def paper_coverage(ranked: list[str], gold: set[str], k: int = 10) -> float:
    papers = {paper_of(p) for p in gold}
    return len({paper_of(p) for p in gold & set(ranked[:k])}) / len(papers)


# ---------- analysis ----------

def analyse(kept, questions, gold, runs, ndcg, loss, bucket, refusal, n_boot=10_000) -> dict:
    avg = lambda values: mean(values, n_boot)
    fail = {s: {q: failed(runs[s][q], gold[q]) for q in kept} for s in SYSTEMS}
    gain = {q: ndcg[FT][q] - ndcg[BASE][q] for q in kept}
    regress = {q: gain[q] < -1e-12 for q in kept}
    by_tag = {f"tag={t}": [q for q in kept if t in questions[q]["tags"]
                           or (t == "untagged" and not questions[q]["tags"])] for t in TAGS}
    by_style = {f"style={s}": [q for q in kept if questions[q]["style"] == s] for s in STYLES}
    groups = {"all": list(kept), **by_tag, **by_style}
    out: dict = {}

    out["rates"] = {g: {"n": len(qs),
                        "failure": {s: rate(fail[s][q] for q in qs) for s in SYSTEMS},
                        "regression": rate(regress[q] for q in qs)}
                    for g, qs in groups.items()}

    stage = {s: {q: failure_stage(runs[s][q], gold[q]) for q in kept} for s in (BASE, FT)}
    lost = {q: lost_passages(runs[BASE][q], runs[FT][q], gold[q]) for q in kept if regress[q]}
    out["stage"] = {
        "failures": {s: {g: {k: sum(stage[s][q] == k for q in qs)
                             for k in ("first_stage", "reranker")}
                         for g, qs in groups.items()} for s in (BASE, FT)},
        "regressions": {g: {"n": sum(q in lost for q in qs),
                            "with_lost_passage": sum(sum(lost[q].values()) > 0
                                                     for q in qs if q in lost),
                            "reordered_only": sum(sum(lost[q].values()) == 0
                                                  for q in qs if q in lost),
                            "lost_absent": sum(lost[q]["absent"] for q in qs if q in lost),
                            "lost_ranked_out": sum(lost[q]["ranked_out"]
                                                   for q in qs if q in lost)}
                        for g, qs in groups.items()},
        "failure_overlap": {"both": sum(fail[BASE][q] and fail[FT][q] for q in kept),
                            "only_system_4": sum(fail[BASE][q] and not fail[FT][q] for q in kept),
                            "only_system_6": sum(fail[FT][q] and not fail[BASE][q] for q in kept)}}

    hit = {q: loss[q]["lost"] > 0 or loss[q]["split"] > 0 for q in kept}
    out["tokeniser"] = {"by_group": {
        g: {"n": len(qs), "tokens": sum(loss[q]["tokens"] for q in qs),
            "lost": sum(loss[q]["lost"] for q in qs),
            "questions_lost": rate(loss[q]["lost"] > 0 for q in qs),
            "questions_split": rate(loss[q]["split"] > 0 for q in qs)}
        for g, qs in {"all": list(kept), **by_tag}.items()},
        "failure": {name: {s: rate(fail[s][q] for q in kept if hit[q] == flag)
                           for s in ("bm25", BASE, FT)}
                    for name, flag in (("affected", True), ("unaffected", False))}}

    out["multi_paper"] = {
        g: {"n": len(qs), "gold_papers": avg(len({paper_of(p) for p in gold[q]}) for q in qs),
            "coverage@10": {s: avg(paper_coverage(runs[s][q], gold[q]) for q in qs)
                            for s in (BASE, FT)}}
        for g, qs in {"all": list(kept), **by_tag}.items()}

    few = {q: len(gold[q]) <= FEW_GOLD for q in kept}
    cell = lambda qs: {"n": len(qs), "failure": {s: rate(fail[s][q] for q in qs)
                                                for s in (BASE, FT)},
                       "headline_gain": avg(gain[q] for q in qs)}
    out["gold_count"] = {
        name: {"all": cell([q for q in kept if few[q] == flag]),
               **{b: cell([q for q in kept if few[q] == flag and bucket[q] == b])
                  for b in BUCKETS}} for name, flag in (("few", True), ("many", False))}

    part = lambda qs: {"n": len(qs), "ndcg": {s: avg(ndcg[s][q] for q in qs)
                                             for s in (BASE, FT)},
                       "headline_gain": avg(gain[q] for q in qs)}
    out["refusal_cluster"] = {"regex": REFUSAL_RE.pattern,
                              "matched": part([q for q in kept if q in refusal]),
                              "rest": part([q for q in kept if q not in refusal])}

    out["per_question"] = [{"qid": q, "n_grade2": len(gold[q]),
                            "gold_papers": len({paper_of(p) for p in gold[q]}),
                            "fail_system_4": stage[BASE][q], "fail_system_6": stage[FT][q],
                            "gain": gain[q], "regression": regress[q], **loss[q],
                            "refusal_cluster": q in refusal} for q in kept]
    return out


# ---------- output ----------

def fr(r) -> str:
    if not r["n"]:
        return "n/a"
    ci = f" [{r['ci95'][0]:.0%}, {r['ci95'][1]:.0%}]" if r["ci95"] else ""
    return f"{r['k']}/{r['n']} ({r['rate']:.0%}){ci}"


def fm(r, signed=False) -> str:
    if not r["n"]:
        return "n/a"
    f = "{:+.3f}" if signed else "{:.3f}"
    ci = f" [{f.format(r['ci95'][0])}, {f.format(r['ci95'][1])}]" if r["ci95"] else ""
    return f.format(r["mean"]) + ci


def table(head, rows) -> list[str]:
    line = lambda c: "| " + " | ".join(map(str, c)) + " |"
    return [line(head), "|---" * len(head) + "|", *map(line, rows), ""]


def to_markdown(res) -> str:
    L = [f"# {res['experiment']} ({res['date']})", "",
         f"{res['n_questions']} questions (D066); excluded: {', '.join(res['excluded'])}.",
         "Rules: D077. Descriptive only, no tests. 95% CIs: Wilson for rates, bootstrap "
         f"(10,000, seed 0) for means; none below n = {MIN_CI_N}. Tags and styles are confounded (D077).", "",
         "## Failure rate: no grade-2 passage in the top 10", ""]
    L += table(["Group", *SYSTEMS], [[g, *(fr(r["failure"][s]) for s in SYSTEMS)]
                                     for g, r in res["rates"].items()])
    L += ["## Regressions: system 6 nDCG@10 below system 4", ""]
    reg = res["stage"]["regressions"]
    L += table(["Group", "Regressions", "With a lost gold passage", "Reordered only",
                "Lost: absent from the 50", "Lost: ranked out"],
               [[g, fr(r["regression"]), reg[g]["with_lost_passage"], reg[g]["reordered_only"],
                 reg[g]["lost_absent"], reg[g]["lost_ranked_out"]]
                for g, r in res["rates"].items()])
    L += ["## Where failures happen", "",
          "First stage: no gold among the 50 reranked candidates. Reranker: gold among the 50 "
          "but not in the top 10.", ""]
    f = res["stage"]["failures"]
    L += table(["Group", "System 4 first stage", "System 4 reranker", "System 6 first stage",
                "System 6 reranker"],
               [[g, f[BASE][g]["first_stage"], f[BASE][g]["reranker"],
                 f[FT][g]["first_stage"], f[FT][g]["reranker"]] for g in f[BASE]])
    o = res["stage"]["failure_overlap"]
    L += [f"Failed by both systems: {o['both']}; only system 4: {o['only_system_4']}; only "
          f"system 6: {o['only_system_6']}.", "", "## Tokeniser loss (D020)", ""]
    t = res["tokeniser"]
    L += table(["Group", "Tokens lost", "Questions with a lost token",
                "Questions with a split term"],
               [[g, f"{x['lost']}/{x['tokens']}", fr(x["questions_lost"]),
                 fr(x["questions_split"])] for g, x in t["by_group"].items()])
    L += table(["Failure rate", "bm25", "system 4", "system 6"],
               [[g, *(fr(x[s]) for s in ("bm25", BASE, FT))] for g, x in t["failure"].items()])
    L += ["## Gold papers reached in the top 10", ""]
    L += table(["Group", "Gold papers per question", "System 4 share", "System 6 share"],
               [[g, fm(x["gold_papers"]), fm(x["coverage@10"][BASE]), fm(x["coverage@10"][FT])]
                for g, x in res["multi_paper"].items()])
    L += ["## Gold count crossed with lexical overlap (D068 tertiles)", ""]
    L += table(["Grade-2 passages", "Overlap", "n", "System 4 failures", "System 6 failures",
                "Headline gain"],
               [[{"few": f"at most {FEW_GOLD}", "many": f"more than {FEW_GOLD}"}[g], b, x["n"],
                 fr(x["failure"][BASE]), fr(x["failure"][FT]), fm(x["headline_gain"], True)]
                for g, cells in res["gold_count"].items() for b, x in cells.items()])
    r = res["refusal_cluster"]
    L += [f"## Refusal cluster (`{r['regex']}`)", ""]
    L += table(["Group", "n", "System 4 nDCG@10", "System 6 nDCG@10", "Headline gain"],
               [[g, r[g]["n"], fm(r[g]["ndcg"][BASE]), fm(r[g]["ndcg"][FT]),
                 fm(r[g]["headline_gain"], True)] for g in ("matched", "rest")])
    return "\n".join(L)


def load_inputs(runs_dir="runs", qrels="data/eval/qrels.tsv",
                questions="data/eval/questions.jsonl",
                passages="data/processed/passages.jsonl", systems=SYSTEMS):
    """kept, excluded, questions, qrels, gold (grade-2 sets) and runs. Shared with
    eval.failure_cases so both use one definition of a failure."""
    valid = load_passage_ids(passages)
    qr = load_qrels(qrels, valid)
    qs = load_questions(questions)
    kept, excluded = kept_questions(qr, qs)
    gold = {q: {p for p, g in qr[q].items() if g >= 2} for q in kept}
    runs = {s: load_run(Path(runs_dir) / f"{s}.jsonl", valid, s) for s in systems}
    for s in (BASE, FT):
        if any(len(r) != RERANK_DEPTH for r in runs[s].values()):
            raise ValueError(f"{s}: expected {RERANK_DEPTH} results per question")
    return kept, excluded, qs, qr, gold, runs


def main() -> None:
    from bm25s.stopwords import STOPWORDS_EN
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="failure-v1")
    ap.add_argument("--analysis", default="results/analysis-v1.json")
    ap.add_argument("--passages", default="data/processed/passages.jsonl")
    ap.add_argument("--per-query-dir", default="results/per_query")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    jpath = Path(a.out_dir) / f"{a.experiment}.json"
    if jpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")

    kept, excluded, questions, _, gold, runs = load_inputs(passages=a.passages)
    ndcg = {}
    for s in (BASE, FT):
        with open(Path(a.per_query_dir) / f"{s}.jsonl", encoding="utf-8") as f:
            ndcg[s] = {r["qid"]: r[PRIMARY] for r in map(json.loads, f) if r["min_grade"] == 2}
        if set(ndcg[s]) != set(kept):
            raise ValueError(f"{s}: per-query file does not cover the kept questions")
    with open(a.analysis, encoding="utf-8") as f:
        bucket = {r["qid"]: r["bucket"] for r in json.load(f)["per_question"]}
    loss = {q: token_loss(questions[q]["question"], set(STOPWORDS_EN)) for q in kept}
    need, matched = set().union(*gold.values()), set()
    with open(a.passages, encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["passage_id"] in need and REFUSAL_RE.search(r["embed_text"]):
                matched.add(r["passage_id"])
    refusal = {q for q in kept if REFUSAL_RE.search(questions[q]["question"])
               or gold[q] & matched}

    res = {"experiment": a.experiment, "date": dt.date.today().isoformat(), "decision": "D077",
           "n_questions": len(kept), "excluded": excluded, "n_boot": 10_000, "seed": 0,
           "wandb_run": None}
    res.update(analyse(kept, questions, gold, runs, ndcg, loss, bucket, refusal))

    if a.wandb:
        import wandb
        run = wandb.init(project="plainsight", name=a.experiment, job_type="eval",
                         config={"n_questions": len(kept), "seed": 0, "decision": "D077"})
        res["wandb_run"] = run.id
        for g, r in res["rates"].items():
            run.summary[f"{g}/regression_rate"] = r["regression"]["rate"]
            for s in SYSTEMS:
                run.summary[f"{g}/failure_rate/{s}"] = r["failure"][s]["rate"]
        run.finish()

    with open(jpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    with open(jpath.with_suffix(".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(to_markdown(res))
    print(f"wrote {jpath} and .md (wandb {res['wandb_run']})")


if __name__ == "__main__":
    main()
