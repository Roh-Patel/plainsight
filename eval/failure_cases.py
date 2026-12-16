"""T30 case reading, part 6 of D077: every system 6 failure, coded by the human reviewer.

  python -m eval.failure_cases build   write the sheet (refuses to overwrite)
  python -m eval.failure_cases check   validate the codes and report progress
  python -m eval.failure_cases tally   write results/failure-cases-v1.json (refuses to overwrite)

Files in data/eval/failure_cases/ (gitignored, they hold passage text and private notes):
  cases.txt   what the reviewer reads: the codebook, then one block per failure
  cases.tsv   what the reviewer fills: qid, cause, note (optional)

No command prints question text, passage text or notes: only counts, IDs and codes (D077).
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import sys
from pathlib import Path

from eval.failure_analysis import FT, failed, failure_stage, load_inputs

OUT = Path("data/eval/failure_cases")
TXT, TSV = OUT / "cases.txt", OUT / "cases.tsv"
RESULT = Path("results/failure-cases-v1.json")
PASSAGES = Path("data/processed/passages.jsonl")
TOP = 3
CODES = {  # D077 order: if several fit, the first wins
    "number": "the question turns on a value or unit that retrieval did not match",
    "acronym": "an acronym, symbol or object name was missed or misread",
    "multi_paper": "the answer is spread over papers and no single passage looks like a match",
    "vocabulary": "the gold passage says it in different words",
    "narrow_gold": "the gold answers only a side detail, or the question is vague",
    "near_miss": "a top 3 passage is on the right topic but only partly answers",
    "other": "none of the above (say what in the note)",
}


def header(n: int) -> str:
    codes = "\n".join(f"  {c:<12} {d}" for c, d in CODES.items())
    return (f"PLAINSIGHT T30 CASE READING (D077)\n\n"
            f"{n} questions where system 6 put no grade-2 passage in its top 10.\n"
            f"For each one, enter the main cause in the 'cause' column of cases.tsv:\n\n{codes}\n\n"
            f"If several fit, use the one nearest the top of the list.\n"
            f"The note column is optional and stays private. Save the TSV as UTF-8.\n")


def block(qid, question, gold, top, grades, text) -> str:
    def show(pid, label):
        p = text[pid]
        return (f"\n[{label}] {p['embed_text'].split(' | ')[0]}\n"
                f"Section: {p['section_title'] or '(none)'}\n{p['text']}\n")
    L = [f"\n\n========== {qid} ==========\nQuestion: {question}\n",
         f"\n--- Gold passages ({len(gold)}) ---\n"]
    L += [show(p, f"gold {i}") for i, p in enumerate(sorted(gold), 1)]
    L.append(f"\n--- Top {len(top)} retrieved ---\n")
    L += [show(p, f"rank {i}, grade {grades.get(p, 'unjudged')}") for i, p in enumerate(top, 1)]
    return "".join(L)


def read_codes(tsv_text: str, expected: list[str]) -> dict[str, str]:
    """qid -> cause ('' if not coded yet). Notes are dropped here. Raises on malformed rows."""
    rows = list(csv.reader(tsv_text.splitlines(), delimiter="\t"))
    if not rows or [c.strip().lower() for c in rows[0][:2]] != ["qid", "cause"]:
        raise ValueError("first row must be: qid, cause, note")
    out = {}
    for n, r in enumerate(rows[1:], 2):
        if not any(c.strip() for c in r):
            continue
        qid = r[0].strip()
        cause = r[1].strip().lower() if len(r) > 1 else ""
        if qid not in expected or qid in out:
            raise ValueError(f"line {n}: unknown or repeated qid")
        if cause and cause not in CODES:
            raise ValueError(f"line {n}: {qid}: not a cause code")
        out[qid] = cause
    if set(out) != set(expected):
        raise ValueError(f"{len(set(expected) - set(out))} qids missing from the TSV")
    return out


def failures():
    kept, _, questions, qrels, gold, runs = load_inputs(systems=["hybrid_base_rerank_base", FT])
    return [q for q in kept if failed(runs[FT][q], gold[q])], questions, qrels, gold, runs[FT]


def cmd_build():
    if TXT.exists() or TSV.exists():
        sys.exit(f"{OUT} already holds a sheet; refusing to overwrite")
    qids, questions, qrels, gold, run = failures()
    need = {p for q in qids for p in gold[q] | set(run[q][:TOP])}
    text = {}
    with PASSAGES.open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["passage_id"] in need:
                text[r["passage_id"]] = r
    OUT.mkdir(parents=True, exist_ok=True)
    with TXT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header(len(qids)))
        for q in qids:
            f.write(block(q, questions[q]["question"], gold[q], run[q][:TOP], qrels[q], text))
    with TSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerows([["qid", "cause", "note"], *([q, "", ""] for q in qids)])
    print(f"wrote {len(qids)} cases ({len(need)} passages) to {TXT} and {TSV}")


def load_codes(qids):
    try:
        return read_codes(TSV.read_text(encoding="utf-8-sig"), qids)
    except (UnicodeDecodeError, ValueError) as e:
        sys.exit("cases.tsv is not UTF-8" if isinstance(e, UnicodeDecodeError)
                 else f"cases.tsv: {e}")


def cmd_check():
    codes = load_codes(failures()[0])
    left = [q for q, c in sorted(codes.items()) if not c]
    print(f"{len(codes) - len(left)}/{len(codes)} coded",
          f"next: {left[0]}" if left else "complete")


def cmd_tally():
    if RESULT.exists():
        sys.exit(f"{RESULT} exists; refusing to overwrite")
    qids, questions, _, gold, run = failures()
    codes = load_codes(qids)
    if not all(codes.values()):
        sys.exit("not every case is coded; run check")
    count = collections.Counter(codes.values())
    res = {"experiment": "failure-cases-v1", "date": dt.date.today().isoformat(),
           "decision": "D077", "system": FT, "n": len(qids), "coders": 1,
           "counts": {c: count[c] for c in CODES},
           "cases": [{"qid": q, "cause": codes[q], "stage": failure_stage(run[q], gold[q]),
                      "style": questions[q]["style"], "tags": questions[q]["tags"]}
                     for q in qids]}
    RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {RESULT}: {res['counts']}")


if __name__ == "__main__":
    {"build": cmd_build, "check": cmd_check, "tally": cmd_tally}[sys.argv[1]]()
