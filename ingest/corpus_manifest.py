"""T28 (D074): tracked corpus inputs for a rebuild from a fresh clone. IDs, hashes and metadata only.

    python -m ingest.corpus_manifest write    write data/corpus/html_manifest.tsv and metadata.jsonl (refuses to overwrite)
    python -m ingest.corpus_manifest check    compare local files with the tracked manifest, per paper

The manifest holds, per fetched paper: arXiv ID, the version fetched, the HTML SHA-256 and size, and
SHA-256 of the paper's row in parsed.jsonl and of its lines in passages.jsonl. arXiv changes its page
template over time, so HTML bytes are expected to differ on a re-fetch; the parsed and passages hashes
decide whether a rebuilt paper matches the evaluated one.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CORPUS = Path("data/corpus")
MANIFEST = CORPUS / "html_manifest.tsv"
METADATA = CORPUS / "metadata.jsonl"
HTML_DIR = Path("data/raw/html")
PARSED = Path("data/processed/parsed.jsonl")
PASSAGES = Path("data/processed/passages.jsonl")
CANDIDATES = Path("data/processed/candidates.jsonl")
FIELDS = ["paper_id", "version", "html_sha256", "html_bytes", "parsed_sha256", "passages_sha256"]
META_FIELDS = ["paper_id", "title", "authors", "published", "arxiv_categories", "abstract", "comments"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def html_version(pid: str, content: bytes) -> int:
    found = set(re.findall(re.escape(pid) + r"v(\d+)", content.decode("utf-8", "replace")))
    if len(found) != 1:
        raise ValueError(f"{pid}: expected one version marker, found {sorted(found)}")
    return int(found.pop())


def line_hashes(path: Path, key: str = "paper_id") -> dict:
    """SHA-256 of each paper's raw lines (file order, newline included). Empty dict if missing."""
    acc = defaultdict(hashlib.sha256)
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        for raw in f:
            acc[json.loads(raw)[key]].update(raw)
    return {k: h.hexdigest() for k, h in acc.items()}


def read_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["version"] = int(r["version"])
        r["html_bytes"] = int(r["html_bytes"])
    return rows


def read_metadata(path: Path = METADATA) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["paper_id"]: r for r in map(json.loads, f)}


def build_manifest() -> list[dict]:
    parsed, passages = line_hashes(PARSED), line_hashes(PASSAGES)
    rows = []
    for p in sorted(HTML_DIR.glob("*.html")):
        pid = p.stem
        b = p.read_bytes()
        rows.append({"paper_id": pid, "version": html_version(pid, b), "html_sha256": sha(b),
                     "html_bytes": len(b), "parsed_sha256": parsed.get(pid, ""),
                     "passages_sha256": passages.get(pid, "")})
    return rows


def build_metadata(ids: set) -> list[dict]:
    from ingest.select_candidates import SNAPSHOT
    cands = {}
    with open(CANDIDATES, encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["paper_id"] in ids:
                cands[r["paper_id"]] = r
    comments = {}
    with SNAPSHOT.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in ids:
                comments[r["id"]] = r.get("comments") or ""
    missing = ids - set(cands) | ids - set(comments)
    if missing:
        sys.exit(f"{len(missing)} papers lack metadata, e.g. {sorted(missing)[:3]}")
    return [{**{k: cands[p][k] for k in META_FIELDS[:-1]}, "comments": comments[p]} for p in sorted(ids)]


def compare(manifest: list[dict], html_dir: Path = HTML_DIR, parsed: Path = PARSED,
            passages: Path = PASSAGES) -> dict:
    """Per-paper comparison of local files with the manifest. Returns counts and mismatch lists."""
    ph, pp = line_hashes(parsed), line_hashes(passages)
    out = {"papers": len(manifest), "html_missing": [], "html_differs": [], "parsed_differs": [],
           "passages_differs": [], "extra_parsed": sorted(set(ph) - {r["paper_id"] for r in manifest}),
           "extra_passages": sorted(set(pp) - {r["paper_id"] for r in manifest})}
    for r in manifest:
        pid = r["paper_id"]
        f = html_dir / f"{pid}.html"
        if not f.exists():
            out["html_missing"].append(pid)
        elif sha(f.read_bytes()) != r["html_sha256"]:
            out["html_differs"].append(pid)
        if ph.get(pid, "") != r["parsed_sha256"]:
            out["parsed_differs"].append(pid)
        if pp.get(pid, "") != r["passages_sha256"]:
            out["passages_differs"].append(pid)
    return out


def summary(res: dict) -> str:
    lines = [f"papers in manifest: {res['papers']}"]
    for k in ("html_missing", "html_differs", "parsed_differs", "passages_differs",
              "extra_parsed", "extra_passages"):
        v = res[k]
        lines.append(f"{k}: {len(v)}" + (f"  e.g. {v[:10]}" if v else ""))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    a = ap.parse_args()
    if a.cmd == "write":
        if MANIFEST.exists() or METADATA.exists():
            sys.exit(f"{MANIFEST} or {METADATA} exists; refusing to overwrite")
        rows = build_manifest()
        meta = build_metadata({r["paper_id"] for r in rows})
        CORPUS.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        with open(METADATA, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in meta)
        print(f"wrote {MANIFEST} ({len(rows)} rows), {METADATA} ({len(meta)} rows)")
        print(f"papers with parsed rows: {sum(1 for r in rows if r['parsed_sha256'])}, "
              f"with passages: {sum(1 for r in rows if r['passages_sha256'])}")
    else:
        res = compare(read_manifest())
        print(summary(res))
        bad = res["parsed_differs"] or res["passages_differs"] or res["extra_parsed"] or res["extra_passages"]
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
