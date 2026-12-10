"""T26 abstention threshold (D072). Run from the repo root, in this order:

    python -m app.calibrate_abstain score-val        top score of every kept val query (GPU + Qdrant)
    python -m app.calibrate_abstain score-offtopic   top score of the 60 frozen off-topic questions
    python -m app.calibrate_abstain fix              threshold = 5th percentile of val -> app/abstain.json
    python -m app.calibrate_abstain report           val and off-topic rates -> results/abstention-v1.*
    python -m app.calibrate_abstain eval-check       once: eval rates from the system 6 run file

Scores go through the app's own Retriever (system 6, one query at a time, as /ask does).
`--limit N` on the scoring commands writes a smoke file under the scratch folder instead.
Every output refuses to overwrite: the threshold is fixed once and the eval check runs once.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from app.pipeline import ABSTAIN_PATH, RERANKER_PATH, abstains

DECISION = "D072"
PERCENTILE = 5.0
VAL_QUERIES = Path("data/synthetic_val/queries.jsonl")
VAL_SCORES = Path("data/synthetic_val/abstain_scores.jsonl")
N_VAL = 6524                                     # kept val queries (D053)
OFF_QUESTIONS = Path("data/offtopic/questions.jsonl")
OFF_SCORES = Path("data/offtopic/scores.jsonl")
N_OFF = {"unrelated": 30, "adjacent": 30}
SMOKE_DIR = Path("scratch_synth/t26_smoke")
EVAL_RUN = Path("runs/hybrid_ft_embed_rerank_ft.jsonl")
EVAL_QUESTIONS = Path("data/eval/questions.jsonl")
QRELS = Path("data/eval/qrels.tsv")
PASSAGES = Path("data/processed/passages.jsonl")
RESULTS = Path("results")
Z95 = 1.959963984540054
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


# ---------- pure functions ----------

def threshold_from(scores, pct=PERCENTILE):
    """D072: the pct-th percentile (numpy linear interpolation) of the in-scope top scores."""
    if len(scores) == 0 or any(s is None for s in scores):
        raise ValueError("every in-scope query needs a top score")
    return float(np.percentile(np.asarray(scores, dtype=float), pct))


def wilson(k, n, z=Z95):
    """95% Wilson score interval for k successes in n."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def auroc(pos, neg):
    """P(in-scope score > off-topic score), ties count half. None scores rank lowest."""
    lo = -math.inf
    p = np.array([lo if s is None else s for s in pos], dtype=float)
    q = np.array([lo if s is None else s for s in neg], dtype=float)
    if not len(p) or not len(q):
        return float("nan")
    gt = (p[:, None] > q[None, :]).sum()
    eq = (p[:, None] == q[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(q)))


def rate(scores, thr):
    """Abstention count, n, rate and Wilson CI for one group."""
    k = sum(abstains(s, thr) for s in scores)
    n = len(scores)
    return {"n": n, "abstained": k, "rate": k / n if n else float("nan"), "ci95": wilson(k, n)}


def quantiles(scores):
    v = np.asarray([s for s in scores if s is not None], dtype=float)
    out = {f"q{int(q * 100):02d}": float(np.quantile(v, q)) for q in QUANTILES} if len(v) else {}
    out["n_none"] = sum(s is None for s in scores)
    return out


def top_of(results):
    """Top score of a reranked run row (results best first)."""
    if not results:
        return None
    best = results[0]["score"]
    if any(r["score"] > best for r in results):
        raise ValueError("run results are not sorted best first")
    return best


# ---------- I/O helpers ----------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def refuse_existing(*paths):
    for p in paths:
        if Path(p).exists():
            sys.exit(f"{p} exists; refusing to overwrite ({DECISION})")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_val_queries():
    rows = [r for r in read_jsonl(VAL_QUERIES) if r["kept"]]
    if len(rows) != N_VAL:
        raise ValueError(f"expected {N_VAL} kept val queries, found {len(rows)}")
    return rows


def load_offtopic():
    rows = read_jsonl(OFF_QUESTIONS)
    have = Counter(r["tier"] for r in rows)
    if dict(have) != N_OFF:
        raise ValueError(f"off-topic tiers {dict(have)}, expected {N_OFF}")
    return rows


def load_threshold_record():
    if not ABSTAIN_PATH.exists():
        sys.exit(f"{ABSTAIN_PATH} missing; run `fix` first")
    return json.loads(ABSTAIN_PATH.read_text(encoding="utf-8"))


# ---------- commands ----------

def score(rows, out, label_key, limit):
    """Run each question through the app's Retriever and write its top score."""
    from app.pipeline import Retriever
    from retrieval.common import load_passages

    if limit:
        rows, out = rows[:limit], SMOKE_DIR / f"{Path(out).stem}_{limit}.jsonl"
    refuse_existing(out)
    passages = load_passages(("passage_id", "text"))
    retriever = Retriever(texts=[p["text"] for p in passages])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows, 1):
            ranked, _, _ = retriever.search(r["query"] if "query" in r else r["question"])
            f.write(json.dumps({
                "qid": r["qid"], label_key: r[label_key],
                "top_score": ranked[0][1] if ranked else None,
                "top_passage_id": passages[ranked[0][0]]["passage_id"] if ranked else None,
            }) + "\n")
            if i % 250 == 0 or i == len(rows):
                el = time.perf_counter() - t0
                print(f"{i}/{len(rows)}  {el:.0f} s  ({el / i:.2f} s/query)", flush=True)
    return out


def cmd_score_val(a):
    out = score(load_val_queries(), VAL_SCORES, "voice", a.limit)
    write_json(Path(out).with_suffix(".manifest.json"), {
        "decision": DECISION, "n": a.limit or N_VAL, "reranker": RERANKER_PATH,
        "queries_sha256": sha256(VAL_QUERIES), "passages_sha256": sha256(PASSAGES),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print("wrote", out)


def cmd_score_offtopic(a):
    out = score(load_offtopic(), OFF_SCORES, "tier", a.limit)
    write_json(Path(out).with_suffix(".manifest.json"), {
        "decision": DECISION, "n": a.limit or sum(N_OFF.values()), "reranker": RERANKER_PATH,
        "questions_sha256": sha256(OFF_QUESTIONS), "passages_sha256": sha256(PASSAGES),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print("wrote", out)


def load_val_scores():
    rows = read_jsonl(VAL_SCORES)
    want = {r["qid"] for r in load_val_queries()}
    if len(rows) != N_VAL or {r["qid"] for r in rows} != want:
        raise ValueError(f"{VAL_SCORES} does not cover the {N_VAL} kept val queries exactly")
    return rows


def cmd_fix(a):
    refuse_existing(ABSTAIN_PATH)
    rows = load_val_scores()
    thr = threshold_from([r["top_score"] for r in rows])
    write_json(ABSTAIN_PATH, {
        "threshold": thr, "decision": DECISION,
        "rule": f"percentile {PERCENTILE} (numpy linear) of top_rerank_score over {N_VAL} kept val queries",
        "reranker": RERANKER_PATH, "val_scores_sha256": sha256(VAL_SCORES),
        "date": date.today().isoformat()})
    print(f"threshold {thr:.4f} -> {ABSTAIN_PATH}")


def cmd_report(a):
    jpath, mpath = RESULTS / "abstention-v1.json", RESULTS / "abstention-v1.md"
    refuse_existing(jpath, mpath)
    rec = load_threshold_record()
    thr = rec["threshold"]
    val = load_val_scores()
    off = read_jsonl(OFF_SCORES)
    if Counter(r["tier"] for r in off) != Counter(N_OFF):
        raise ValueError(f"{OFF_SCORES} does not hold the frozen off-topic set")
    if sha256(VAL_SCORES) != rec["val_scores_sha256"]:
        raise ValueError("val scores changed since the threshold was fixed")

    vs = [r["top_score"] for r in val]
    os_ = [r["top_score"] for r in off]
    res = {
        "experiment": "abstention-v1", "decision": DECISION, "date": date.today().isoformat(),
        "threshold": thr,
        "val_false_abstention": {"all": rate(vs, thr), **{
            v: rate([r["top_score"] for r in val if r["voice"] == v], thr)
            for v in sorted({r["voice"] for r in val})}},
        "offtopic_abstention": {"all": rate(os_, thr), **{
            t: rate([r["top_score"] for r in off if r["tier"] == t], thr) for t in N_OFF}},
        "auroc_val_vs_offtopic": {"all": auroc(vs, os_), **{
            t: auroc(vs, [r["top_score"] for r in off if r["tier"] == t]) for t in N_OFF}},
        "quantiles": {"val": quantiles(vs), **{
            f"offtopic_{t}": quantiles([r["top_score"] for r in off if r["tier"] == t]) for t in N_OFF}},
        "inputs": {"val_scores_sha256": rec["val_scores_sha256"],
                   "offtopic_questions_sha256": sha256(OFF_QUESTIONS)},
    }
    write_json(jpath, res)
    mpath.write_text(to_markdown(res), encoding="utf-8")
    print(mpath.read_text(encoding="utf-8"))


def fmt_rate(r):
    lo, hi = r["ci95"]
    return f"{r['abstained']}/{r['n']} ({r['rate']:.1%}, 95% CI {lo:.1%} to {hi:.1%})"


def to_markdown(res):
    out = [f"# {res['experiment']} ({res['decision']}, {res['date']})", "",
           f"Threshold (top reranker logit): **{res['threshold']:.4f}**", ""]
    for key, title in (("val_false_abstention", "Val queries wrongly abstained"),
                       ("offtopic_abstention", "Off-topic questions abstained"),
                       ("eval_false_abstention", "Kept eval questions wrongly abstained"),
                       ("eval_excluded_abstention", "Excluded eval questions abstained")):
        if key in res:
            out += [f"## {title}", ""] + [f"- {k}: {fmt_rate(v)}" for k, v in res[key].items()] + [""]
    if "auroc_val_vs_offtopic" in res:
        out += ["## AUROC, val vs off-topic", ""]
        out += [f"- {k}: {v:.3f}" for k, v in res["auroc_val_vs_offtopic"].items()] + [""]
    if "quantiles" in res:
        out += ["## Top-score quantiles", "", "| set | " + " | ".join(
            f"q{int(q * 100):02d}" for q in QUANTILES) + " |",
            "|---|" + "---|" * len(QUANTILES)]
        for k, v in res["quantiles"].items():
            out.append(f"| {k} | " + " | ".join(
                f"{v[f'q{int(q * 100):02d}']:.2f}" for q in QUANTILES) + " |")
        out.append("")
    return "\n".join(out)


def cmd_eval_check(a):
    """Once, after the threshold is frozen (D072). Reads top scores only; prints counts."""
    from eval.ablation import kept_questions, load_questions
    from eval.loaders import load_passage_ids, load_qrels

    jpath, mpath = RESULTS / "abstention-eval-v1.json", RESULTS / "abstention-eval-v1.md"
    refuse_existing(jpath, mpath)
    rec = load_threshold_record()
    thr = rec["threshold"]
    questions = load_questions(EVAL_QUESTIONS)
    kept, excluded = kept_questions(load_qrels(QRELS, load_passage_ids(PASSAGES)), questions)
    top = {r["qid"]: top_of(r["results"]) for r in read_jsonl(EVAL_RUN)}
    if set(top) != set(questions):
        raise ValueError(f"{EVAL_RUN} covers different qids")
    res = {
        "experiment": "abstention-eval-v1", "decision": DECISION, "date": date.today().isoformat(),
        "threshold": thr, "run": str(EVAL_RUN).replace("\\", "/"), "run_sha256": sha256(EVAL_RUN),
        "eval_false_abstention": {"kept": rate([top[q] for q in kept], thr)},
        "eval_excluded_abstention": {"excluded": rate([top[q] for q in excluded], thr)},
        "abstained_qids": {"kept": [q for q in kept if abstains(top[q], thr)],
                           "excluded": [q for q in excluded if abstains(top[q], thr)]},
    }
    write_json(jpath, res)
    mpath.write_text(to_markdown(res), encoding="utf-8")
    print(mpath.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("score-val", cmd_score_val), ("score-offtopic", cmd_score_offtopic)):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, default=0, help="smoke run on the first N")
        p.set_defaults(fn=fn)
    for name, fn in (("fix", cmd_fix), ("report", cmd_report), ("eval-check", cmd_eval_check)):
        sub.add_parser(name).set_defaults(fn=fn)
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    a.fn(a)


if __name__ == "__main__":
    main()
