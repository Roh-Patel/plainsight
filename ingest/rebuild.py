"""T28 (D074): rebuild the corpus, indexes and models from a fresh clone. Resumable; run it again
after an interruption. Meant for the compose `setup` service:

    docker compose --profile setup run --rm setup

Steps: download the two fine-tuned models at pinned revisions and check their hashes; fetch each
paper's arXiv HTML at its recorded version (3 s apart, cached); parse; chunk; build papers.jsonl;
compare parsed rows and passages with the tracked manifest, per paper; embed with dense_ft; build
BM25; load Qdrant.

Never overwrites a passages.jsonl or papers.jsonl it did not create: on a machine that already
holds the evaluated corpus it refuses to start.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

from ingest import corpus_manifest as cm

STATE = Path("data/processed/rebuild_state.json")
REPORT = Path("data/processed/rebuild_report.json")
MODELS_LOCK = Path("release/models.lock.json")
FETCH_LOG = Path("data/raw/fetch_log.jsonl")
CANDIDATES = cm.CANDIDATES
PASSAGES, PAPERS = cm.PASSAGES, Path("data/processed/papers.jsonl")
INDEX_DIR = Path("data/processed/index")
EMBEDDER = "models/embedder/emb-v1/checkpoint-810"
DELAY = 3.0
# D074: SHA-256 of the evaluated corpus files.
EVALUATED = {"passages": "0fa7ebbb856b544f45bc33b826248fbe4587e69af420a972787e81dead69f681",
             "papers": "21adc05f828a0c6cab64d5a1a57389eb4df931841b79fb170f1412cc6f5bd5b9"}
STEPS = ["models", "candidates", "fetch", "parse", "chunk", "papers", "compare", "dense", "bm25", "qdrant"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def run(*args):
    log("$ python -m " + " ".join(args))
    subprocess.run([sys.executable, "-m", *args], check=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- steps

def step_models():
    if not MODELS_LOCK.exists():
        sys.exit(f"{MODELS_LOCK} is missing: the models have not been published yet (D074, D075)")
    lock = json.loads(MODELS_LOCK.read_text(encoding="utf-8"))
    from huggingface_hub import snapshot_download
    for name, m in lock["models"].items():
        local = Path(m["local_dir"])
        bad = [f for f, h in m["files"].items()
               if not (local / f).exists() or file_sha256(local / f) != h]
        if not bad:
            log(f"{name}: {len(m['files'])} files present, hashes match")
            continue
        log(f"{name}: downloading {m['repo_id']} at {m['revision'][:12]}")
        snapshot_download(m["repo_id"], revision=m["revision"], local_dir=local,
                          allow_patterns=list(m["files"]))
        bad = [f for f, h in m["files"].items()
               if not (local / f).exists() or file_sha256(local / f) != h]
        if bad:
            sys.exit(f"{name}: hash mismatch after download: {bad}")
        log(f"{name}: hashes match")


def step_candidates():
    """Candidate rows (without comments) for chunk.py, from the tracked metadata."""
    meta = cm.read_metadata()
    CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    tmp = CANDIDATES.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in meta.values():
            f.write(json.dumps({k: r[k] for k in cm.META_FIELDS[:-1]}, ensure_ascii=False) + "\n")
    tmp.replace(CANDIDATES)
    log(f"wrote {CANDIDATES} ({len(meta)} papers)")


def fetch_one(session, url):
    """(status, content, http code or detail). Retries transient errors; stops on repeated 429."""
    waits, limited, detail = [10, 30, 60], False, ""
    for attempt in range(len(waits) + 1):
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException as e:
            detail = type(e).__name__
        else:
            if r.status_code == 200:
                return "ok", r.content, 200
            if r.status_code == 404:
                return "no_html", None, 404
            if r.status_code == 429:
                if limited:
                    sys.exit("Rate limited twice in a row; stopping. Run setup again later to resume.")
                limited = True
                time.sleep(int(r.headers.get("Retry-After", 60)) if
                           r.headers.get("Retry-After", "").isdigit() else 60)
                continue
            detail = f"http {r.status_code}"
        if attempt < len(waits):
            time.sleep(waits[attempt])
    return "error", None, detail


def step_fetch():
    rows = cm.read_manifest()
    done = {}
    if FETCH_LOG.exists():
        for line in FETCH_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["paper_id"]] = r["status"]
    todo = [r for r in rows if not (done.get(r["paper_id"]) == "ok"
                                    and (cm.HTML_DIR / f"{r['paper_id']}.html").exists())]
    log(f"fetch: {len(rows) - len(todo)} cached, {len(todo)} to fetch "
        f"(about {len(todo) * DELAY / 3600:.1f} h at {DELAY:.0f} s per request)")
    cm.HTML_DIR.mkdir(parents=True, exist_ok=True)
    FETCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    contact = os.environ.get("CONTACT_EMAIL")
    s.headers["User-Agent"] = "plainsight-rebuild" + (f" (contact: {contact})" if contact else "")
    counts = {}
    with open(FETCH_LOG, "a", encoding="utf-8", newline="\n") as lf:
        for i, r in enumerate(todo, 1):
            pid = r["paper_id"]
            st, content, code = fetch_one(s, f"https://arxiv.org/html/{pid}v{r['version']}")
            if st == "ok":
                path = cm.HTML_DIR / f"{pid}.html"
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(content)
                tmp.replace(path)
            counts[st] = counts.get(st, 0) + 1
            lf.write(json.dumps({"paper_id": pid, "status": st, "http": code,
                                 "bytes": len(content) if content else 0,
                                 "ts": datetime.now().isoformat(timespec="seconds")}) + "\n")
            lf.flush()
            if i % 100 == 0:
                log(f"fetch: {i}/{len(todo)} {counts}")
            time.sleep(DELAY)
    log(f"fetch: done {counts}")


def guarded(state, name, out, *cmd):
    """Run a step that writes `out`, refusing to replace an `out` this setup did not start."""
    if out.exists() and state.get(name) != "started":
        sys.exit(f"{out} exists but was not created by this setup; refusing to overwrite it (D074)")
    if out.exists():
        out.unlink()  # partial output from an interrupted run of this setup
    state[name] = "started"
    save_state(state)
    run(*cmd)


def step_compare():
    res = cm.compare(cm.read_manifest())
    papers_ok = PAPERS.exists() and file_sha256(PAPERS) == EVALUATED["papers"]
    passages_ok = file_sha256(PASSAGES) == EVALUATED["passages"]
    report = {"date": datetime.now().isoformat(timespec="seconds"),
              "passages_matches_evaluated": passages_ok, "papers_matches_evaluated": papers_ok,
              **{k: (v if isinstance(v, int) else {"count": len(v), "ids": v}) for k, v in res.items()}}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("compare:\n" + cm.summary(res))
    log(f"passages.jsonl matches the evaluated corpus: {passages_ok}; papers.jsonl: {papers_ok}")
    log(f"report: {REPORT}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=STEPS, help="run one step (still respects the guards)")
    a = ap.parse_args()
    state = load_state()
    if not state and (PASSAGES.exists() or PAPERS.exists()):
        sys.exit("passages.jsonl or papers.jsonl exists and no rebuild state was found: this looks like "
                 "a machine that already holds the corpus. Refusing to run (D074).")
    for name in ([a.only] if a.only else STEPS):
        if state.get(name) == "done" and name not in ("models", "compare"):
            log(f"{name}: done earlier, skipping")
            continue
        t0 = time.time()
        log(f"== {name}")
        if name == "models":
            step_models()
        elif name == "candidates":
            step_candidates()
        elif name == "fetch":
            step_fetch()
        elif name == "parse":
            run("ingest.parse_html")
        elif name == "chunk":
            guarded(state, "chunk", PASSAGES, "ingest.chunk")
        elif name == "papers":
            guarded(state, "papers", PAPERS, "ingest.build_papers", "write")
        elif name == "compare":
            step_compare()
        elif name == "dense":
            if (INDEX_DIR / "dense_ft.npy").exists() and state.get(name) != "started":
                sys.exit("dense_ft.npy exists but was not created by this setup; refusing (D074)")
            (INDEX_DIR / "dense_ft.npy").unlink(missing_ok=True)
            state[name] = "started"
            save_state(state)
            run("ingest.dense", "--model", EMBEDDER, "--out-name", "dense_ft")
        elif name == "bm25":
            bm = INDEX_DIR / "bm25"
            if bm.exists() and state.get(name) != "started":
                sys.exit(f"{bm} exists but was not created by this setup; refusing (D074)")
            if bm.exists():
                import shutil
                shutil.rmtree(bm)
            state[name] = "started"
            save_state(state)
            run("ingest.sparse")
        elif name == "qdrant":
            started = state.get(name) == "started"
            state[name] = "started"
            save_state(state)
            run("ingest.qdrant_index", "--collection", "passages_dense_ft", "--emb-name", "dense_ft",
                *(["--force"] if started else []))
            run("ingest.qdrant_index", "--collection", "passages_dense_ft", "--emb-name", "dense_ft",
                "--check")
        state[name] = "done"
        state.setdefault("seconds", {})[name] = round(time.time() - t0, 1)
        save_state(state)
    log("setup finished. Start the app with: docker compose up -d")


if __name__ == "__main__":
    main()
