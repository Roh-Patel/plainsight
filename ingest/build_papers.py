"""Build data/processed/papers.jsonl with the D071 review flag (T25).

    python -m ingest.build_papers sheet     write scratch_runs/review_check.tsv for the hand check
    python -m ingest.build_papers labels    validate the filled sheet, write data/processed/review_labels.tsv
    python -m ingest.build_papers write     build papers.jsonl (refuses unlabelled abstract matches)
    python -m ingest.build_papers check     rebuild in memory and compare with papers.jsonl

Reads candidates.jsonl, passages.jsonl (read only) and the arXiv snapshot (for comments).
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ingest.select_candidates import SNAPSHOT
from retrieval.common import load_passages

CANDIDATES = Path("data/processed/candidates.jsonl")
OUT = Path("data/processed/papers.jsonl")
LABELS = Path("data/processed/review_labels.tsv")
SHEET = Path("scratch_runs/review_check.tsv")
ID_PREFIX = "arXiv:"  # keeps Excel from treating IDs as numbers

COMMENTS_RULE = re.compile(
    r"\b(invited|topical)\s+review\b|\breview (article|paper|chapter|manuscript)\b|^\s*review\b"
    r"|\breview arising\b|annual reviews? of astronomy|handbook of exoplanets|encyclop(a)?edia"
    r"|treatise on|legacy book|book chapter|chapter contribution|chapter \d+ (of|in|from) (the )?book"
    r"|\bchapter (for|in|to appear in) (the|an|a) (book|edited volume|elsevier book)|excerpt \(chapter")
ABSTRACT_RULE = re.compile(
    r"\b(this|our|we) review\b|\bin this review\b|\breview (of )?(the|recent|current) "
    r"(progress|state|literature|advances|status|developments)|\bthis chapter\b")


def norm(t):
    return " ".join((t or "").split()).lower()


def review_basis(comments, abstract):
    """'comments' (review), 'abstract' (needs a hand label) or None (not a review)."""
    if COMMENTS_RULE.search(norm(comments)):
        return "comments"
    if ABSTRACT_RULE.search(norm(abstract)):
        return "abstract"
    return None


def load_inputs():
    n_pass = Counter(r["paper_id"] for r in load_passages(("paper_id",)))
    cands = {}
    with open(CANDIDATES, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["paper_id"] in n_pass:
                cands[r["paper_id"]] = r
    comments = {}
    with SNAPSHOT.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in n_pass:
                comments[r["id"]] = r.get("comments") or ""
    missing = set(n_pass) - set(cands) | set(n_pass) - set(comments)
    if missing:
        sys.exit(f"{len(missing)} papers with passages lack metadata, e.g. {sorted(missing)[:3]}")
    return n_pass, cands, comments


def read_labels(path=LABELS):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = {}
    for r in rows:
        pid, lab = r["paper_id"], r["is_review"]
        if lab not in ("yes", "no") or pid in out:
            sys.exit(f"bad or duplicate label row: {r}")
        out[pid] = lab == "yes"
    return out


def build(n_pass, cands, comments, labels):
    basis = {p: review_basis(comments[p], cands[p]["abstract"]) for p in n_pass}
    need = {p for p, b in basis.items() if b == "abstract"}
    if set(labels) != need:
        sys.exit(f"labels do not match the abstract-rule papers: {len(need - set(labels))} "
                 f"unlabelled, {len(set(labels) - need)} unexpected")
    rows = []
    for p in sorted(n_pass):
        c = cands[p]
        b = basis[p]
        is_rev = b == "comments" or (b == "abstract" and labels[p])
        rows.append({"paper_id": p, "title": " ".join(c["title"].split()), "authors": c["authors"],
                     "published": c["published"], "arxiv_categories": c["arxiv_categories"],
                     "abstract": c["abstract"], "html_path": f"data/raw/html/{p}.html",
                     "is_review": is_rev,
                     "review_basis": ("comments" if b == "comments" else
                                      "hand_label" if is_rev else None),
                     "n_passages": n_pass[p]})
    return rows


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("sheet", "labels", "write", "check"):
        sys.exit(__doc__)
    if cmd == "labels":
        with open(SHEET, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        out = []
        for r in rows:
            pid = r["paper_id"].strip()
            lab = r["is_review"].strip().lower()
            if not pid.startswith(ID_PREFIX) or lab not in ("yes", "no", "y", "n"):
                sys.exit(f"bad sheet row: {pid!r} {lab!r}")
            out.append((pid[len(ID_PREFIX):], "yes" if lab in ("yes", "y") else "no"))
        if LABELS.exists():
            sys.exit(f"{LABELS} exists, refusing to overwrite")
        with open(LABELS, "w", encoding="utf-8", newline="\n") as f:
            f.write("paper_id\tis_review\n")
            for pid, lab in sorted(out):
                f.write(f"{pid}\t{lab}\n")
        print(f"wrote {LABELS}: {len(out)} rows, {sum(l == 'yes' for _, l in out)} yes")
        return

    n_pass, cands, comments = load_inputs()
    if cmd == "sheet":
        need = [p for p in sorted(n_pass)
                if review_basis(comments[p], cands[p]["abstract"]) == "abstract"]
        if SHEET.exists():
            sys.exit(f"{SHEET} exists, refusing to overwrite")
        with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["paper_id", "is_review", "title", "comments", "abstract"])
            for p in need:
                w.writerow([ID_PREFIX + p, "", " ".join(cands[p]["title"].split()),
                            " ".join(comments[p].split()), " ".join(cands[p]["abstract"].split())])
        print(f"wrote {SHEET}: {len(need)} papers to label yes/no")
        return

    rows = build(n_pass, cands, comments, read_labels())
    summary = Counter(r["review_basis"] for r in rows if r["is_review"])
    if cmd == "check":
        old = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
        print("papers.jsonl matches rebuild:", old == rows)
        return
    if OUT.exists():
        sys.exit(f"{OUT} exists, refusing to overwrite (use check)")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}: {len(rows)} papers, {sum(r['is_review'] for r in rows)} reviews {dict(summary)}")


if __name__ == "__main__":
    main()
