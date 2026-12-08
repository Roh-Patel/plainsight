"""T25 survey: review-style signals in arXiv metadata for the papers with passages.

    python -m analysis.app.survey_reviews

Scans the snapshot once for `comments` and `journal-ref`, then counts pattern hits in
comments, title and abstract separately and lists the matched titles. Metadata only.
"""
import json
import re
from collections import Counter

from ingest.select_candidates import SNAPSHOT
from retrieval.common import load_passages

PATTERNS = {
    "review": r"\breview(s|ed)?\b",
    "overview": r"\boverview\b",
    "tutorial": r"\btutorial\b",
    "lecture": r"\blecture(s)?\b",
    "chapter": r"\bchapter\b",
    "encyclopedia/handbook": r"\bencyclop(a)?edia\b|\bhandbook\b",
    "primer": r"\bprimer\b",
    "white paper": r"\bwhite ?paper\b",
    "invited": r"\binvited\b",
    "annual review/ARA&A": r"annual review|ara&a|annu\. rev",
    "perspective": r"\bperspective(s)?\b",
}


def main():
    want = {r["paper_id"] for r in load_passages(("paper_id",))}
    meta = {}
    with SNAPSHOT.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want:
                meta[r["id"]] = r
    print(f"{len(want)} papers with passages, {len(meta)} found in snapshot")
    for field in ("comments", "journal-ref", "title", "abstract"):
        hits = Counter()
        for r in meta.values():
            t = (r.get(field) or "").lower()
            for name, pat in PATTERNS.items():
                if re.search(pat, t):
                    hits[name] += 1
        print(f"\n{field}: non-empty {sum(bool(r.get(field)) for r in meta.values())}")
        for name in PATTERNS:
            print(f"  {name:22} {hits[name]}")
    strong = re.compile("|".join(PATTERNS[k] for k in ("review", "tutorial", "lecture", "chapter",
                                                       "encyclopedia/handbook", "primer",
                                                       "annual review/ARA&A", "invited")))
    print("\nComments or title with a strong pattern:")
    for pid, r in sorted(meta.items()):
        c, t = (r.get("comments") or ""), " ".join(r["title"].split())
        if strong.search(c.lower()) or strong.search(t.lower()):
            print(f"  {pid} | {t[:90]} | {c[:110]}")


if __name__ == "__main__" and __import__("sys").argv[1:] != ["--rule"]:
    main()


# Candidate rule for D071, tested after the pattern counts above.
RULE = {
    "comments": re.compile(
        r"\b(invited|topical)\s+review\b|\breview (article|paper|chapter|manuscript)\b|^\s*review\b"
        r"|\breview arising\b|annual reviews? of astronomy|handbook of exoplanets|encyclop(a)?edia"
        r"|treatise on|legacy book|book chapter|chapter contribution|chapter \d+ (of|in|from) (the )?book"
        r"|\bchapter (for|in|to appear in) (the|an|a) (book|edited volume|elsevier book)|excerpt \(chapter"),
    "title": re.compile(r"\breview\b|\boverview\b|\bprimer\b"),
    "abstract": re.compile(r"\b(this|our|we) review\b|\bin this review\b|\breview (of )?(the|recent|current) "
                           r"(progress|state|literature|advances|status|developments)|\bthis chapter\b"),
}


def rule_report():
    want = {r["paper_id"] for r in load_passages(("paper_id",))}
    rows = {}
    with SNAPSHOT.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want:
                rows[r["id"]] = r
    hit = {}
    for pid, r in rows.items():
        why = [k for k, rx in RULE.items() if rx.search(" ".join((r.get(k) or "").split()).lower())]
        if why:
            hit[pid] = why
    print(f"rule matches {len(hit)} of {len(rows)}: by field "
          f"{dict(Counter(k for w in hit.values() for k in w))}")
    for pid in sorted(hit):
        r = rows[pid]
        print(f"  {pid} [{'+'.join(hit[pid])}] {' '.join(r['title'].split())[:80]} | "
              f"{' '.join((r.get('comments') or '').split())[:70]}")


if __name__ == "__main__" and __import__("sys").argv[1:] == ["--rule"]:
    rule_report()
