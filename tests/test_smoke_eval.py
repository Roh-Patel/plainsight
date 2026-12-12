"""BM25 build and search, and an end-to-end smoke eval on a made-up corpus (D076).

Pipeline: BM25 (real index, built by ingest.sparse) + stub dense -> RRF (HybridSearcher)
-> stub reranker -> run file (eval.make_runs.write_run) -> loaders -> evaluate_run.
Every expected value is worked out by hand below. Made-up text only, no arXiv text (D006).
"""
import json
import math
from types import SimpleNamespace

import pytest

from eval.evaluate import evaluate_run
from eval.loaders import load_passage_ids, load_qrels, load_run
from eval.make_runs import write_run
from ingest import sparse
from retrieval import bm25 as bm25_mod
from retrieval.common import IndexMismatch, check_manifest
from retrieval.hybrid import HybridSearcher
from retrieval.rerank import Reranker

# point ID = list position. Query words below occur in exactly one embed_text each.
ROWS = [
    ("AAAA.00001::000::000", "Hot Jupiters | Orbits | giant planets migrate inward through the disk"),
    ("AAAA.00001::000::001", "Hot Jupiters | Orbits | tidal forces circularise close orbits"),
    ("BBBB.00002::000::000", "Transits | Light curves | a planet crossing its star blocks starlight"),
    ("BBBB.00002::001::000", "Transits | Noise | stellar spots mimic shallow dips"),
    ("CCCC.00003::000::000", "Ice moons | Oceans | subsurface water under an icy shell"),
    ("CCCC.00003::000::001", "Ice moons | Plumes | geysers vent vapour into space"),
]
PIDS = [p for p, _ in ROWS]
QUERIES = {"q1": "what happens when something is crossing", "q2": "is there subsurface water"}
DENSE = {"q1": [3, 2, 0, 5, 1, 4], "q2": [5, 1, 4, 0, 2, 3]}
RERANK = {0: 1.0, 1: 4.0, 2: 3.0, 3: 2.0, 4: 0.5, 5: 5.0}   # stub logit per point ID
QRELS = ("q1\t0\tBBBB.00002::000::000\t2\nq1\t0\tBBBB.00002::001::000\t1\n"
         "q1\t0\tAAAA.00001::000::000\t0\nq1\t0\tAAAA.00001::000::001\t2\n"
         "q2\t0\tCCCC.00003::000::000\t2\nq2\t0\tCCCC.00003::000::001\t1\n"
         "q2\t0\tAAAA.00001::000::001\t0\n")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    passages = tmp_path / "passages.jsonl"
    with open(passages, "w", encoding="utf-8", newline="\n") as f:
        for pid, et in ROWS:
            f.write(json.dumps({"passage_id": pid, "paper_id": pid.split("::")[0],
                                "text": et.split(" | ")[-1], "embed_text": et}) + "\n")
    bm25_dir = tmp_path / "bm25"
    monkeypatch.setattr(sparse, "PASSAGES", passages)
    monkeypatch.setattr(sparse, "BM25_DIR", bm25_dir)
    monkeypatch.setattr(sparse, "load_passages",
                        lambda: [json.loads(l) for l in passages.read_text(encoding="utf-8").splitlines()])
    sparse.build(SimpleNamespace(force=False))
    monkeypatch.setattr(bm25_mod, "BM25_DIR", bm25_dir)
    monkeypatch.setattr(bm25_mod, "check_manifest", lambda p: check_manifest(p, passages=passages))
    return SimpleNamespace(passages=passages, bm25_dir=bm25_dir, tmp=tmp_path)


class StubDense:
    def search(self, queries, k=100):
        qid = {text: q for q, text in QUERIES.items()}
        return [[(p, 1.0 - 0.1 * r) for r, p in enumerate(DENSE[qid[q]][:k])] for q in queries]


def stub_reranker():
    r = object.__new__(Reranker)
    r.texts = list(range(len(ROWS)))          # "text" of a point is its ID, so the stub can score it
    r.stats = {"pairs": 0, "passage_truncated": 0, "query_truncated": 0}
    r._cap_query = lambda q: q
    r.score_pairs = lambda qs, ps, bs=None, ct=True: [RERANK[p] for p in ps]
    return r


def test_bm25_manifest_and_search(corpus):
    m = json.loads((corpus.bm25_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["passages_lines"] == 6 and m["text_field"] == "embed_text"
    s = bm25_mod.BM25Searcher()
    hits = s.search([QUERIES["q1"], QUERIES["q2"], "the and of", "orbits"], k=6)
    assert [p for p, _ in hits[0]] == [2]          # "crossing" (stem cross) only in point 2
    assert [p for p, _ in hits[1]] == [4]          # "subsurface water" only in point 4
    assert hits[2] == []                           # stopwords only: no tokens, no hits
    assert {p for p, _ in hits[3]} == {0, 1}
    assert all(sc > 0 for _, sc in hits[3])        # "Orbits" title in points 0 and 1


def test_bm25_refuses_changed_passages(corpus):
    with open(corpus.passages, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"passage_id": "DDDD.00004::000::000", "embed_text": "x"}) + "\n")
    with pytest.raises(IndexMismatch):
        bm25_mod.BM25Searcher()


def test_smoke_eval_end_to_end(corpus):
    qids = list(QUERIES)
    hybrid = HybridSearcher(bm25_mod.BM25Searcher(), StubDense(), depth=6, top_n=6)
    fused = hybrid.search([QUERIES[q] for q in qids])
    # RRF k=60. q1: point 2 = 1/61 + 1/62 (bm25 1, dense 2), then dense order 3, 0, 5, 1, 4.
    # q2: point 4 = 1/61 + 1/63 (bm25 1, dense 3) ties above 5 = 1/61, then 1, 0, 2, 3.
    assert [p for p, _ in fused[0]] == [2, 3, 0, 5, 1, 4]
    assert [p for p, _ in fused[1]] == [4, 5, 1, 0, 2, 3]
    reranked = stub_reranker().rerank([QUERIES[q] for q in qids], fused, depth=4)
    # top 4 rescored by RERANK: q1 {2:3, 3:2, 0:1, 5:5} -> 5, 2, 3, 0; q2 {4:.5, 5:5, 1:4, 0:1} -> 5, 1, 0, 4
    assert [p for p, _ in reranked[0]] == [5, 2, 3, 0]
    assert [p for p, _ in reranked[1]] == [5, 1, 0, 4]

    run_path = corpus.tmp / "smoke.jsonl"
    write_run(run_path, "smoke", qids, reranked, PIDS)
    qrels_path = corpus.tmp / "qrels.tsv"
    qrels_path.write_text(QRELS, encoding="utf-8", newline="\n")
    ids = load_passage_ids(corpus.passages)
    res = evaluate_run(load_run(run_path, ids, system="smoke"), load_qrels(qrels_path, ids))

    log2 = math.log2
    # q1 ranked grades [0 (unjudged), 2, 1, 0]; ideal [2, 2, 1, 0]; gain 2^g - 1
    q1_ndcg = (3 / log2(3) + 1 / log2(4)) / (3 + 3 / log2(3) + 1 / log2(4))
    # q2 ranked grades [1, 0, 0 (unjudged), 2]; ideal [2, 1, 0]
    q2_ndcg = (1 + 3 / log2(5)) / (3 + 1 / log2(3))
    assert res["q1"]["ndcg@10"] == pytest.approx(q1_ndcg)       # 0.4437
    assert res["q2"]["ndcg@10"] == pytest.approx(q2_ndcg)       # 0.6313
    assert res["q1"]["recall@10"] == 0.5                        # grade-2 {2, 1}, point 1 cut by depth 4
    assert res["q2"]["recall@10"] == 1.0
    assert res["q1"]["mrr@10"] == 0.5 and res["q2"]["mrr@10"] == 0.25
    assert res["q1"]["paper_hit@10"] == 1.0 and res["q2"]["paper_hit@10"] == 1.0
    assert res["q1"]["judged@10"] == 0.3 and res["q2"]["judged@10"] == 0.3   # 3 judged of 10 ranks
