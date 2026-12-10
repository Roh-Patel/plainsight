"""Validate the hand-written off-topic draft and (with --final) freeze questions.jsonl (T26, D072).

    python -m app.validate_offtopic data/offtopic/questions_draft.txt            check only
    python -m app.validate_offtopic data/offtopic/questions_draft.txt --final    write the frozen file

Draft format: one question per line, `tier | question`, tier `unrelated` or `adjacent`.
Blank lines and lines starting with # are ignored. The frozen file is never overwritten.
"""
import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

from eval.validate_questions import jac, words

OUT = Path("data/offtopic/questions.jsonl")
TIERS = ("unrelated", "adjacent")
PER_TIER = 30
MAX_CHARS = 1000      # same cap as /ask (D069)
DUP_JACCARD = 0.6


def parse_draft(text):
    """Returns (rows, errors). rows: dicts with line, tier, question."""
    rows, errors = [], []
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|", 1)]
        if len(parts) != 2:
            errors.append(f"line {no}: expected 'tier | question'")
            continue
        tier, q = parts[0], " ".join(parts[1].split())
        if tier not in TIERS:
            errors.append(f"line {no}: unknown tier '{tier}'")
        if len(q.split()) < 4:
            errors.append(f"line {no}: question under 4 words")
        if len(q) > MAX_CHARS:
            errors.append(f"line {no}: question over {MAX_CHARS} characters")
        rows.append({"line": no, "tier": tier, "question": q})
    return rows, errors


def check(rows, final):
    errors = []
    ws = [words(r["question"]) for r in rows]
    for i, j in combinations(range(len(rows)), 2):
        s = jac(ws[i], ws[j])
        if s >= DUP_JACCARD:
            errors.append(f"lines {rows[i]['line']} and {rows[j]['line']}: near-duplicate (jaccard {s:.2f})")
    for t in TIERS:
        n = sum(r["tier"] == t for r in rows)
        if n > PER_TIER or (final and n != PER_TIER):
            errors.append(f"tier {t}: {n} of {PER_TIER}")
    return errors


def to_jsonl(rows):
    lines = [json.dumps({"qid": f"off-{i:04d}", "tier": r["tier"], "question": r["question"]},
                        ensure_ascii=False) for i, r in enumerate(rows, 1)]
    return ("\n".join(lines) + "\n").encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    rows, errors = parse_draft(Path(a.draft).read_text(encoding="utf-8"))
    errors += check(rows, a.final)
    print(f"{len(rows)} questions:", {t: sum(r['tier'] == t for r in rows) for t in TIERS})
    for e in errors:
        print("ERROR", e)
    if errors:
        sys.exit(f"{len(errors)} errors")
    print("0 errors")
    if a.final:
        if OUT.exists():
            sys.exit(f"{OUT} exists; it is frozen (D072) and is never overwritten")
        data = to_jsonl(rows)
        OUT.write_bytes(data)
        print(f"wrote {OUT} ({len(rows)} rows)")
        print("sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
