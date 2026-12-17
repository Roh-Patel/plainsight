"""Publish the two fine-tuned models to Hugging Face (D075) and pin them for the T28 setup (D074).

    python -m release.publish_models check            dry run: file list, hashes, card checks (no network)
    python -m release.publish_models upload           create the repos and upload (needs HF_TOKEN in .env)
    python -m release.publish_models verify           download at the pinned revisions and compare hashes

upload writes release/models.lock.json (repo, commit, file hashes) and refuses if it exists. Only the
files listed in FILES are uploaded. The README.md that sentence-transformers wrote into the checkpoint
is never uploaded: it quotes training queries and passage text (D006). The model cards come from
release/cards/.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from ingest.rebuild import file_sha256

LOCK = Path("release/models.lock.json")
CARDS = Path("release/cards")
PASSAGES = Path("data/processed/passages.jsonl")
MODELS = {
    "embedder": {
        "name": "plainsight-embedder-v1",
        "local_dir": "models/embedder/emb-v1/checkpoint-810",
        "card": "embedder.md",
        "files": ["config.json", "config_sentence_transformers.json", "modules.json",
                  "sentence_bert_config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "1_Pooling/config.json",
                  "2_Normalize/config.json"],
    },
    "reranker": {
        "name": "plainsight-reranker-v1",
        "local_dir": "models/reranker/rr-v1/epoch-1",
        "card": "reranker.md",
        "files": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
    },
}
NEVER = {"README.md", "trainer_state.json", "training_args.bin", "optimizer.pt", "scheduler.pt"}
QUOTE_CHARS = 60   # a card line this long or longer must not occur in any passage


def card_text(key, repo_ids):
    t = (CARDS / MODELS[key]["card"]).read_text(encoding="utf-8")
    for k, rid in repo_ids.items():
        t = t.replace(f"{k.upper()}_REPO_ID", rid).replace(f"{k.upper()}_REPO_URL",
                                                           f"https://huggingface.co/{rid}")
    user = next(iter(repo_ids.values())).split("/")[0]   # the query dataset (D078)
    return t.replace("DATASET_REPO_URL", f"https://huggingface.co/datasets/{user}/plainsight-queries")


def card_quotes(texts):
    """Card lines of QUOTE_CHARS or more that occur verbatim in passages.jsonl (should be none)."""
    lines = {ln.strip() for t in texts for ln in t.splitlines() if len(ln.strip()) >= QUOTE_CHARS}
    if not PASSAGES.exists():
        return None
    hits = set()
    with open(PASSAGES, encoding="utf-8") as f:
        for row in map(json.loads, f):
            hits |= {ln for ln in lines if ln in row["text"]}
    return sorted(hits)


def check(repo_ids):
    ok = True
    for key, m in MODELS.items():
        d = Path(m["local_dir"])
        print(f"\n{key}: {d} -> {repo_ids[key]}")
        for f in m["files"]:
            p = d / f
            if not p.exists():
                print(f"  MISSING {f}")
                ok = False
                continue
            print(f"  {f:40s} {p.stat().st_size:>13,d}  {file_sha256(p)[:16]}")
        bad = NEVER & set(m["files"])
        if bad:
            print(f"  REFUSED files in upload list: {bad}")
            ok = False
        skipped = sorted(str(p.relative_to(d)).replace("\\", "/") for p in d.rglob("*")
                         if p.is_file() and str(p.relative_to(d)).replace("\\", "/") not in m["files"])
        print(f"  not uploaded: {skipped}")
        t = card_text(key, repo_ids)
        if "_REPO_" in t:
            print("  card has an unfilled placeholder")
            ok = False
    quotes = card_quotes([card_text(k, repo_ids) for k in MODELS])
    print(f"\ncard lines found verbatim in passages: {quotes if quotes is not None else 'passages.jsonl missing'}")
    if quotes:
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "upload", "verify"])
    ap.add_argument("--user", help="Hugging Face user for check (upload reads it from the token)")
    a = ap.parse_args()

    if a.cmd == "verify":
        from huggingface_hub import snapshot_download
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        bad = 0
        for key, m in lock["models"].items():
            with tempfile.TemporaryDirectory() as tmp:
                snapshot_download(m["repo_id"], revision=m["revision"], local_dir=tmp,
                                  allow_patterns=list(m["files"]))
                for f, h in m["files"].items():
                    same = file_sha256(Path(tmp) / f) == h
                    bad += not same
                    print(f"{key} {f}: {'ok' if same else 'MISMATCH'}")
        sys.exit(1 if bad else 0)

    if a.cmd == "check":
        user = a.user or "HF_USER"
        ok = check({k: f"{user}/{m['name']}" for k, m in MODELS.items()})
        sys.exit(0 if ok else 1)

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
    repo_ids = {k: f"{user}/{m['name']}" for k, m in MODELS.items()}
    if not check(repo_ids):
        sys.exit("check failed; nothing uploaded")
    lock = {"decision": "D075", "models": {}}
    for key, m in MODELS.items():
        rid = repo_ids[key]
        api.create_repo(rid, repo_type="model", private=False, exist_ok=False)
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "README.md"
            card.write_text(card_text(key, repo_ids), encoding="utf-8", newline="\n")
            api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=rid)
        info = api.upload_folder(folder_path=m["local_dir"], repo_id=rid, allow_patterns=m["files"],
                                 commit_message=f"{m['name']}: weights and tokenizer (D075)")
        lock["models"][key] = {
            "repo_id": rid, "revision": info.oid, "local_dir": m["local_dir"],
            "files": {f: file_sha256(Path(m["local_dir"]) / f) for f in m["files"]}}
        print(f"{rid}: uploaded at {info.oid}")
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {LOCK}")


if __name__ == "__main__":
    main()
