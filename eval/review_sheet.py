"""T20 blind human review sheet (D066).

Review set: the 250-pair random sample plus every pair where P1 and P2 disagree, each pair
once, shuffled with random.Random(29) from (qid, passage_id) order. The reviewer sees the
question, paper title, section and passage only: no LLM grade, system, rank or set membership.

  python -m eval.review_sheet build   write data/eval/review/ (refuses to overwrite)
  python -m eval.review_sheet check   validate the filled TSV and report progress

Files (data/eval/review/, gitignored because review.txt holds passage text):
  review.txt       what the reviewer reads: grading rules, then one block per item
  review.tsv       what the reviewer fills: item_id, grade (0, 1 or 2), note (optional)
  review_key.json  item_id -> qid, passage_id (never opened by the reviewer)
"""
import csv
import json
import random
import sys
from pathlib import Path

from eval.grade_prompt import DEFINITIONS, EXAMPLE_Q, EXAMPLES, GUIDANCE

SEED = 29
POOL = Path("data/eval/pool.jsonl")
GRADES = Path("data/eval/raw/main.jsonl")
PASSAGES = Path("data/processed/passages.jsonl")
CANDIDATES = Path("data/processed/candidates.jsonl")
QUESTIONS = Path("data/eval/questions.jsonl")
OUT = Path("data/eval/review")
TXT, TSV, KEY = OUT / "review.txt", OUT / "review.tsv", OUT / "review_key.json"


def review_pairs():
    """Sample pairs plus P1/P2 disagreements, without reading any grade value beyond equality."""
    pool = [json.loads(l) for l in POOL.read_text(encoding="utf-8").splitlines() if l.strip()]
    g = {}
    for line in GRADES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            g.setdefault((r["qid"], r["passage_id"]), {})[r["version"]] = r["grade"]
    if len(g) != len(pool) or any(len(v) != 2 for v in g.values()):
        sys.exit("main.jsonl does not cover every pool pair under both prompts")
    pairs = {(r["qid"], r["passage_id"]) for r in pool if r["in_sample"]}
    pairs |= {k for k, v in g.items() if v["p1"] is None or v["p2"] is None or v["p1"] != v["p2"]}
    pairs = sorted(pairs)
    random.Random(SEED).shuffle(pairs)
    return pairs


def header():
    ex = "\n".join(f'  Grade {k}: "{EXAMPLES[k]}"' for k in (2, 1, 0))
    return (f"PLAINSIGHT T20 HUMAN REVIEW\n\n"
            f"For each item, read the question and the passage and enter one grade in review.tsv.\n"
            f"Use the same rules the LLM grader used:\n\n{DEFINITIONS}\n\n{GUIDANCE}\n\n"
            f'Worked example, question "{EXAMPLE_Q}":\n{ex}\n\n'
            f"The note column is optional (e.g. 'unsure', 'garbled passage').\n"
            f"Item IDs start with R, so spreadsheets keep their leading zeros. Save the TSV as UTF-8.\n")


def cmd_build():
    if any(p.exists() for p in (TXT, TSV, KEY)):
        sys.exit(f"{OUT} already holds review files; refusing to overwrite")
    pairs = review_pairs()
    need = {p for _, p in pairs}
    pas = {}
    with PASSAGES.open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["passage_id"] in need:
                pas[p["passage_id"]] = p
    papers = {p["paper_id"] for p in pas.values()}
    title = {}
    with CANDIDATES.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["paper_id"] in papers:
                title[c["paper_id"]] = c["title"]
    qs = {json.loads(l)["qid"]: json.loads(l)["question"]
          for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()}
    ids = [f"R{i:03d}" for i in range(1, len(pairs) + 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    with TXT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header())
        for item, (q, pid) in zip(ids, pairs):
            p = pas[pid]
            f.write(f"\n\n========== {item} ==========\n"
                    f"Question: {qs[q]}\nPaper title: {title[p['paper_id']]}\n"
                    f"Section: {p['section_title'] or '(none)'}\nPassage:\n{p['text']}\n")
    with TSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["item_id", "grade", "note"])
        for item in ids:
            w.writerow([item, "", ""])
    KEY.write_text(json.dumps({"seed": SEED, "items": {i: {"qid": q, "passage_id": p}
                                                      for i, (q, p) in zip(ids, pairs)}}, indent=1) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"wrote {len(ids)} items to {TXT}, {TSV} and {KEY}")


def read_tsv():
    """Return item_id -> (grade or None, note). Exits on any malformed row."""
    try:
        text = TSV.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        sys.exit("review.tsv is not UTF-8; re-save it as UTF-8")
    rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    if not rows or [c.strip().lower() for c in rows[0][:2]] != ["item_id", "grade"]:
        sys.exit("first row must be: item_id, grade, note")
    key = json.loads(KEY.read_text(encoding="utf-8"))["items"]
    out, bad = {}, []
    for n, r in enumerate(rows[1:], 2):
        if not any(c.strip() for c in r):
            continue
        item = r[0].strip()
        grade = r[1].strip() if len(r) > 1 else ""
        note = r[2].strip() if len(r) > 2 else ""
        if item not in key:
            bad.append(f"line {n}: unknown item_id {item!r}")
        elif item in out:
            bad.append(f"line {n}: duplicate {item}")
        elif grade not in ("", "0", "1", "2"):
            bad.append(f"line {n}: {item} grade {grade!r} is not 0, 1 or 2")
        else:
            out[item] = (int(grade) if grade else None, note)
    missing = sorted(set(key) - set(out))
    if missing:
        bad.append(f"{len(missing)} item_ids missing from the TSV, e.g. {missing[:3]}")
    if bad:
        sys.exit("review.tsv problems:\n  " + "\n  ".join(bad[:20]))
    return out


def cmd_check():
    got = read_tsv()
    done = sum(g is not None for g, _ in got.values())
    left = [i for i, (g, _) in sorted(got.items()) if g is None]
    print(f"{done}/{len(got)} graded, {sum(bool(n) for _, n in got.values())} notes")
    print("complete" if not left else f"next ungraded: {left[0]} ({len(left)} left)")


if __name__ == "__main__":
    {"build": cmd_build, "check": cmd_check}[sys.argv[1]]()
