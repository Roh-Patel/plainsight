"""Publish the T31 query dataset to Hugging Face (D078).

    python -m release.publish_dataset build    write data/release/dataset/ (refuses to overwrite)
    python -m release.publish_dataset check    files, hashes, field and card checks (no network)
    python -m release.publish_dataset upload   create the dataset repo, upload, link the model cards
    python -m release.publish_dataset verify   download at the pinned revision and compare hashes

build applies the D078 verbatim check: a synthetic query sharing QUOTE_WORDS or more consecutive
lowercase \\w+ words with its source passage keeps its row with query null and withheld true. If more
than MAX_QUOTING of train or val queries quote, build writes nothing and stops. No file holds passage
text (D006); check refuses any field not in FIELDS. upload writes release/dataset.lock.json and
refuses if it exists.
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from ingest.rebuild import file_sha256
from release.publish_models import MODELS, card_quotes, card_text

OUT = Path("data/release/dataset")
LOCK = Path("release/dataset.lock.json")
MODELS_LOCK = Path("release/models.lock.json")
CARD = Path("release/cards/dataset.md")
PASSAGES = Path("data/processed/passages.jsonl")
NAME = "plainsight-queries"
QUOTE_WORDS = 10
MAX_QUOTING = 0.01
SRC = {
    "train": Path("data/synthetic/queries.jsonl"),
    "validation": Path("data/synthetic_val/queries.jsonl"),
    "hard_negatives": Path("data/synthetic/hard_negatives.jsonl"),
    "questions": Path("data/eval/questions.jsonl"),
    "qrels": Path("data/eval/qrels.tsv"),
}
FILES = {  # path in repo -> allowed top-level fields
    "queries/train.jsonl": ["qid", "source_passage_id", "voice", "query", "kept", "drop_reason", "withheld"],
    "queries/validation.jsonl": ["qid", "source_passage_id", "voice", "query", "kept", "drop_reason", "withheld"],
    "hard_negatives/train.jsonl": ["qid", "pos_ce_score", "negatives"],
    "benchmark/questions.jsonl": ["qid", "question", "topic", "style", "tags", "kept"],
    "benchmark/qrels.jsonl": ["qid", "passage_id", "grade"],
}
NEG_FIELDS = ["passage_id", "baseline_rank", "ce_score"]


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def ngrams(ws: list[str], n: int = QUOTE_WORDS) -> set[tuple]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def quotes(query: str, passage_text: str) -> bool:
    """True if query shares QUOTE_WORDS or more consecutive words with the passage (D078)."""
    q = ngrams(words(query))
    return bool(q) and not q.isdisjoint(ngrams(words(passage_text)))


def release_queries(rows, text):
    """Rows for queries/*.jsonl, with quoting queries withheld. Returns (rows, n_withheld)."""
    out, n = [], 0
    for r in rows:
        w = quotes(r["query"], text[r["source_passage_id"]])
        n += w
        out.append({"qid": r["qid"], "source_passage_id": r["source_passage_id"], "voice": r["voice"],
                    "query": None if w else r["query"], "kept": r["kept"],
                    "drop_reason": r["drop_reason"], "withheld": w})
    return out, n


def benchmark(questions, qrels_lines):
    """(questions with the D066 kept flag, qrels rows). Kept = at least one grade-2 passage."""
    qrels = []
    for ln in qrels_lines:
        if ln.strip():
            qid, _, pid, g = ln.rstrip("\n").split("\t")
            qrels.append({"qid": qid, "passage_id": pid, "grade": int(g)})
    has2 = {r["qid"] for r in qrels if r["grade"] == 2}
    qs = [{"qid": q["qid"], "question": q["question"], "topic": q["topic"], "style": q["style"],
           "tags": q["tags"], "kept": q["qid"] in has2} for q in questions]
    return qs, qrels


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_build():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    syn = {k: read_jsonl(SRC[k]) for k in ("train", "validation")}
    need = {r["source_passage_id"] for rows in syn.values() for r in rows}
    text = {}
    with open(PASSAGES, encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["passage_id"] in need:
                text[r["passage_id"]] = r["text"]
    built, report = {}, {}
    for k, rows in syn.items():
        built[f"queries/{k}.jsonl"], n = release_queries(rows, text)
        report[k] = {"rows": len(rows), "kept": sum(r["kept"] for r in rows), "withheld": n,
                     "withheld_kept": sum(r["withheld"] and r["kept"] for r in built[f"queries/{k}.jsonl"]),
                     "share": round(n / len(rows), 5)}
    print(json.dumps(report, indent=1))
    if any(v["share"] > MAX_QUOTING for v in report.values()):
        sys.exit(f"more than {MAX_QUOTING:.0%} of queries quote their passage: nothing written; "
                 "declare a follow-up entry (D078)")
    built["hard_negatives/train.jsonl"] = [
        {"qid": r["qid"], "pos_ce_score": r["pos_ce_score"],
         "negatives": [{k: n[k] for k in NEG_FIELDS} for n in r["negatives"]]}
        for r in read_jsonl(SRC["hard_negatives"])]
    qs, qrels = benchmark(read_jsonl(SRC["questions"]),
                          SRC["qrels"].read_text(encoding="utf-8").splitlines())
    built["benchmark/questions.jsonl"], built["benchmark/qrels.jsonl"] = qs, qrels
    report["benchmark"] = {"questions": len(qs), "kept": sum(q["kept"] for q in qs), "qrels": len(qrels)}
    report["hard_negatives"] = {"rows": len(built["hard_negatives/train.jsonl"]),
                                "negatives": sum(len(r["negatives"]) for r in built["hard_negatives/train.jsonl"])}
    for path, rows in built.items():
        write_jsonl(OUT / path, rows)
    (OUT.parent / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("benchmark", "hard_negatives")}, indent=1))
    print(f"wrote {len(built)} files to {OUT}")


def dataset_card(repo_id):
    return CARD.read_text(encoding="utf-8").replace("DATASET_REPO_ID", repo_id)


def model_card(key, repo_ids):
    """Model card text; check() confirms it links the dataset."""
    return card_text(key, repo_ids)


def check(user):
    ok = True
    dsid = f"{user}/{NAME}"
    for path, fields in FILES.items():
        p = OUT / path
        if not p.exists():
            print(f"MISSING {path}")
            ok = False
            continue
        n, bad = 0, set()
        with open(p, encoding="utf-8") as f:
            for r in map(json.loads, f):
                n += 1
                bad |= set(r) - set(fields)
                if path.startswith("hard_negatives"):
                    for x in r["negatives"]:
                        bad |= set(x) - set(NEG_FIELDS)
        print(f"{path:30s} {n:>7,d} rows {p.stat().st_size:>12,d} B  {file_sha256(p)[:16]}")
        if bad:
            print(f"  REFUSED fields: {sorted(bad)}")
            ok = False
    cards = {"dataset": dataset_card(dsid)}
    repo_ids = {k: f"{user}/{m['name']}" for k, m in MODELS.items()}
    cards |= {k: model_card(k, repo_ids) for k in MODELS}
    for k, t in cards.items():
        if "_REPO_" in t:
            print(f"{k} card has an unfilled placeholder")
            ok = False
    for k in MODELS:
        if f"datasets/{dsid}" not in cards[k]:
            print(f"{k} card does not link the dataset")
            ok = False
    q = card_quotes(list(cards.values()))
    print(f"card lines found verbatim in passages: {q if q is not None else 'passages.jsonl missing'}")
    return ok and not q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "upload", "verify"])
    ap.add_argument("--user", default="Tentomushi", help="Hugging Face user for check")
    a = ap.parse_args()
    if a.cmd == "build":
        return cmd_build()
    if a.cmd == "check":
        sys.exit(0 if check(a.user) else 1)
    if a.cmd == "verify":
        from huggingface_hub import snapshot_download
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        bad = 0
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(lock["repo_id"], repo_type="dataset", revision=lock["revision"],
                              local_dir=tmp, allow_patterns=list(lock["files"]))
            for f, h in lock["files"].items():
                same = file_sha256(Path(tmp) / f) == h
                bad += not same
                print(f"{f}: {'ok' if same else 'MISMATCH'}")
        sys.exit(1 if bad else 0)

    # upload
    if LOCK.exists():
        sys.exit(f"{LOCK} exists; refusing to upload again")
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    load_dotenv()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set in .env")
    api = HfApi()
    user = api.whoami()["name"]
    if not check(user):
        sys.exit("check failed; nothing uploaded")
    dsid = f"{user}/{NAME}"
    api.create_repo(dsid, repo_type="dataset", private=False, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        card = Path(tmp) / "README.md"
        card.write_text(dataset_card(dsid), encoding="utf-8", newline="\n")
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=dsid,
                        repo_type="dataset")
    info = api.upload_folder(folder_path=str(OUT), repo_id=dsid, repo_type="dataset",
                             allow_patterns=list(FILES), commit_message=f"{NAME}: data files (D078)")
    lock = {"decision": "D078", "repo_id": dsid, "revision": info.oid,
            "files": {f: file_sha256(OUT / f) for f in FILES}}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"{dsid}: uploaded at {info.oid}; wrote {LOCK}")
    repo_ids = {k: f"{user}/{m['name']}" for k, m in MODELS.items()}
    with tempfile.TemporaryDirectory() as tmp:
        for k in MODELS:
            card = Path(tmp) / f"{k}.md"
            card.write_text(model_card(k, repo_ids), encoding="utf-8", newline="\n")
            c = api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md",
                                repo_id=repo_ids[k], commit_message="Card: link the query dataset (D078)")
            print(f"{repo_ids[k]}: card updated ({c.oid}); weights still pinned in {MODELS_LOCK}")


if __name__ == "__main__":
    main()
