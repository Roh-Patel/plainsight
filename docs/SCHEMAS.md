# Plainsight: data schemas

Contract between components. Implemented through T28 unless marked (planned). When code diverges from a schema, update this file the same day.

## Conventions

- Files are UTF-8 JSONL (one JSON object per line) unless stated otherwise.
- `paper_id`: arXiv ID without version, e.g. `2401.01234`.
- `passage_id`: `{paper_id}::{section_idx:03d}::{chunk_idx:03d}`, e.g. `2401.01234::003::002`.
- `qid`: `eval-0001` (hand-written), `syn-000001` (synthetic), `val-000001` (val dev).
- `point_id`: line index in `passages.jsonl`. It is also the Qdrant point ID and the row index of every index file.
- Paths are relative to the repo root. Raw data stays local and is never committed.
- Index and rank files carry `passages_lines` and `passages_sha256` in their manifests. Code must compare them to `passages.jsonl` at load time and refuse to run on a mismatch.

## Layout

```
data/
  corpus/html_manifest.tsv  corpus/metadata.jsonl   (tracked, T28)
  raw/html/{paper_id}.html
  raw/fetch_log.jsonl
  processed/
    candidates.jsonl  parsed.jsonl  passages.jsonl  splits.json
    papers.jsonl  review_labels.tsv (tracked)
    rebuild_state.json  rebuild_report.json   (fresh-clone setup only, T28)
    parse_log.jsonl  chunk_drops.jsonl   audit logs, not contracts
    index/dense_base.npy|.manifest.json   dense_ft.npy|.manifest.json
    index/bm25/   index/qdrant_{collection}.manifest.json
  synthetic/
    gen_sample.jsonl|.manifest.json  batches.jsonl  raw/  gen_log.jsonl (audit)
    queries.jsonl  eval_overlap.jsonl
    ranks/ranks.jsonl|.manifest.json  ranks/{system}_top100.npy
    hn_scored.jsonl|.manifest.json  hard_negatives.jsonl|.manifest.json
    train_triples.jsonl|.manifest.json
    synthetic_val/  gen_sample.jsonl|.manifest.json  batches.jsonl  raw/  gen_log.jsonl
                  queries.jsonl  dev/{tag}.json
                  rr_dev_candidates.jsonl|.manifest.json  rr_dev/{tag}.json
  eval/questions.jsonl  questions_draft.txt  topics.txt  topics_draft.txt  qrels.tsv  label_agreement.json
        pool.jsonl|.manifest.json  label_audit.jsonl  raw/  review/
runs/{system}.jsonl
results/{experiment}.json|.md  results/per_query/{system}.jsonl  results/charts/
models/embedder/{tag}/checkpoint-{step}/ and final/   (gitignored)
models/reranker/{tag}/epoch-{n}/                      (gitignored)
release/models.lock.json  release/cards/              (tracked, T28)
```

## Ingestion

### corpus/html_manifest.tsv (T28)
Tab-separated, tracked, one row per fetched paper (3,009), sorted by `paper_id`. Header `paper_id	version	html_sha256	html_bytes	parsed_sha256	passages_sha256`. `version` is the arXiv version that was fetched (from the `{paper_id}v{n}` marker in the HTML). `parsed_sha256` is the SHA-256 of the paper's raw line in `parsed.jsonl` and `passages_sha256` of its raw lines in `passages.jsonl`, concatenated in file order with newlines included. Both are empty for the one paper with no passages. Written once by `python -m ingest.corpus_manifest write` (refuses to overwrite); `check` compares the local files. HTML bytes are reported but not required to match on a rebuild (D074 amendment). IDs and hashes only, no text (D006).

### corpus/metadata.jsonl (T28)
Tracked, one row per paper in the manifest, from the 2026-10-18 arXiv snapshot (CC0). Replaces `candidates.jsonl` and the snapshot as the metadata source for `ingest/build_papers.py`.
```json
{"paper_id": "2401.01234", "title": "...", "authors": ["..."], "published": "2024-01-03", "arxiv_categories": ["astro-ph.EP"], "abstract": "...", "comments": "... or null"}
```

### processed/rebuild_state.json and rebuild_report.json (T28)
Written by `python -m ingest.rebuild` (the compose `setup` service) in a fresh clone only. State: `{step: "done", ..., "seconds": {step: s}}` for steps models, candidates, fetch, parse, chunk, papers, compare, dense, bm25, qdrant; a rerun skips done steps. The job refuses to start when `passages.jsonl` or `papers.jsonl` exists without a state file. Report: `date`, `passages_matches_evaluated`, `papers_matches_evaluated`, `papers`, and `{count, ids}` for `html_missing`, `html_differs`, `parsed_differs`, `passages_differs`, `extra_parsed`, `extra_passages`.

### raw/fetch_log.jsonl
Append-only, one row per fetch attempt. The last row per paper wins. `http` is an integer for ok, no_html and bad_html, and a string for error rows (e.g. "http 503", "ReadTimeout", "reopen").

- `ok`: HTTP 200 and at least 3 `ltx_para` elements (`is_article` in ingest/fetch_html.py). File saved to raw/html.
- `no_html`: HTTP 404.
- `bad_html`: HTTP 200 with fewer than 3 `ltx_para` (build-failure stub). Says nothing about section structure.
- `error`: timeout, 5xx, other failure, or a manual reopen row. Retried on the next run.

```json
{"paper_id": "2401.01234", "status": "ok", "http": 200, "bytes": 412345, "ts": "2026-10-20T14:03:11"}
```

### processed/candidates.jsonl
One row per snapshot paper with astro-ph.EP in its categories and a v1 date of 2024-01-01 or later. Written by T02, read by T03. Source of title and abstract for everything downstream (D011).

```json
{"paper_id": "2401.01234", "title": "...", "authors": ["..."], "published": "2024-01-03", "arxiv_categories": ["astro-ph.EP", "astro-ph.SR"], "abstract": "..."}
```

### processed/papers.jsonl
One row per paper with at least one passage (3,008), sorted by `paper_id`. Written by `ingest/build_papers.py write` (T25, D071), which refuses to overwrite; `check` compares a rebuild. Read by the app for titles and `is_review`.

```json
{"paper_id": "2401.01234", "title": "...", "authors": ["..."], "published": "2024-01-03", "arxiv_categories": ["astro-ph.EP"], "abstract": "...", "html_path": "data/raw/html/2401.01234.html", "is_review": false, "review_basis": null, "n_passages": 41}
```
- `title` is whitespace-collapsed. `review_basis`: `"comments"` (comments rule), `"hand_label"` (abstract rule plus a yes label) or `null` (not a review).

### processed/review_labels.tsv
Tab-separated, header `paper_id	is_review`, values `yes` or `no`, sorted. One row per paper matched only by the D071 abstract rule. Hand labels by the human reviewer, tracked in git. Written from the filled `scratch_runs/review_check.tsv` by `ingest/build_papers.py labels`, which refuses to overwrite.

### processed/parsed.jsonl
Written by T04 (`ingest/parse_html.py`), read by T05. One row per parseable paper (3,008). No title or abstract. A unit is one section's own text, with nested sections split off as separate units.

```json
{"paper_id": "2401.03437", "units": [{"idx": 3, "title": "Observations > MATISSE data > First look at the data", "text": "para one\n\npara two"}], "n_chars": 89524}
```

- `idx`: position in document order from 0.
- `title`: breadcrumb of stripped headings joined by " > ", "Appendix: " prefix for appendices, `""` outside any heading and for flat papers.
- `text`: paragraphs joined by `\n\n`. Units reach 63,000 characters.
- Inline math becomes plain text (`10^5`, `M_⊙`). Display equations, footnotes, parenthetical citations, figures, tables and captions are removed (D012).

### processed/passages.jsonl
```json
{"passage_id": "2401.01234::003::002", "paper_id": "2401.01234", "section_title": "Atmospheric retrieval", "section_idx": 3, "chunk_idx": 2, "text": "...", "embed_text": "<paper title> | <section title> | <text>", "n_tokens": 312}
```

- `embed_text` is exactly what gets embedded. `text` is what gets shown, cited and fed to the reranker.
- `n_tokens` counts `text` only (bge-base-en-v1.5 tokenizer, no special tokens). Maximum 400.
- `section_idx` is the unit `idx` in parsed.jsonl. When `section_title == ""` the middle segment of `embed_text` is omitted.
- `chunk_idx` is assigned before junk filtering, so dropped chunks leave gaps and IDs stay stable.

### processed/splits.json
```json
{"seed": 0, "ratios": {"train": 0.7, "val": 0.1, "test": 0.2}, "train": ["paper_id"], "val": ["..."], "test": ["..."]}
```
Split by paper, never by passage. Covers the 3,008 papers with at least one passage. Sorted ID lists. Written by `ingest/split.py`, frozen (D018). Tracked in git; everything else in data/processed is ignored.

## Indexes

### processed/index/{name}.npy and {name}.manifest.json
Written by `ingest/dense.py` (T07, T17). Row `i` is line `i` of `passages.jsonl`. `--limit` runs write `{name}_limit{N}.*` and must never be indexed.

- Shape `(n_passages, 768)`, float16, L2-normalised in fp32 then stored as fp16 (norms 1.0 ± 0.0002, so re-normalise in fp32 before scoring, D027).
- Passages are embedded from `embed_text` with no prefix. Queries use `query_prefix` from the manifest.

```json
{"model": "BAAI/bge-base-en-v1.5", "dtype": "float16", "normalized": true, "n": 116356, "dim": 768, "limit": 0, "text_field": "embed_text", "passages_lines": 116356, "passages_sha256": "...", "query_prefix": "Represent this sentence for searching relevant passages: ", "max_seq_length": 512, "sentence_transformers": "6.2.0", "torch": "2.11.0+cu128", "seconds": 229.0, "created": "2026-10-26T15:00:00"}
```
For dense_ft, `model` is `models/embedder/emb-v1/checkpoint-810`.

### processed/index/bm25/
bm25s index saved with `BM25.save`, plus `manifest.json`. Row `i` is line `i` of `passages.jsonl`. Indexed field is `embed_text`.

```json
{"text_field": "embed_text", "tokenizer": "bm25s default regex", "stopwords": "en", "stemmer": "PyStemmer english", "method": "lucene", "k1": 1.5, "b": 0.75, "bm25s": "0.3.15", "passages_lines": 116356, "passages_sha256": "...", "seconds": 12.6}
```

### processed/index/qdrant_{collection}.manifest.json
Collections `passages_dense_base` and `passages_dense_ft`. Payload is `passage_id` and `paper_id` only, no text. Cosine distance. Eval runs search with `exact=True`.

```json
{"collection": "passages_dense_base", "emb_name": "dense_base", "n_points": 116356, "distance": "cosine", "id_scheme": "line index in passages.jsonl", "payload": ["passage_id", "paper_id"], "passages_lines": 116356, "passages_sha256": "...", "seconds": 268.1}
```

## Synthetic training data

### synthetic/gen_sample.jsonl and manifest
Frozen sample of train-split passages sent for query generation, in global shuffled order. `train/draw_gen_sample.py` refuses to overwrite without `--force`; never use it once a batch is submitted.

```json
{"order": 0, "point_id": 82889, "passage_id": "2401.01234::003::002", "paper_id": "2401.01234", "shard": 0}
```
`shard`: 0 is the 500-passage pilot, 1 to 6 hold 5,000 each, 7 holds 315 (30,815 total).

Manifest keys: `seed` (14), `cap_per_paper` (15), `min_tokens` (100), `min_function_word_fraction` (0.15), `pilot_size`, `shard_size`, `excluded_files`, `n_excluded` (100), `n`, `n_papers` (2,106), `shard_sizes` (all shards 0 to 7), `passages_lines`, `passages_sha256`, `created`. `train/gen_batch.py` checks `passages_sha256` against `passages.jsonl` and the dense manifest before every submit.

### synthetic/batches.jsonl
Append-only, one row per submitted shard. A shard with a row is never resubmitted.

```json
{"shard": 0, "batch_id": "msgbatch_...", "n_requests": 500, "prompt_version": "v5", "prompt_sha256": "...", "model": "claude-haiku-5-5", "max_tokens": 4000, "passages_sha256": "...", "created": "2026-11-08T00:00:00"}
```

### synthetic/raw/
Gitignored. The API serves batch results for 29 days and sampling is not reproducible (D037), so these files are the only record. Never delete `shard_{N}.api.jsonl`.

- `shard_{N}.api.jsonl`: verbatim API result per request, saved before parsing. `custom_id` is `p` plus the `point_id` zero-padded to 6 digits (e.g. `p082889`).
- `shard_{N}.jsonl`: one parsed row per request in `gen_sample.jsonl` order: `passage_id`, `prompt_version`, `model`, `sampling`, `stop_reason`, `input_tokens`, `output_tokens`, `raw`, `parsed`, `parse_error`, `max_tokens`, `thinking_tokens`, `custom_id`, `batch_id`, `shard`, `result_type`.
- `shard_{N}.gate.json`: automatic gate result (`passed`, counts, `config` = prompt version, model, `max_tokens`, prompt hash). Shards 1 to 7 could only be submitted after shard 0 passed with an identical config.

### synthetic/queries.jsonl
Written by `train/assemble_queries.py` (T13), then `kept` and `drop_reason` set by `train/apply_filters.py` (T14). 73,767 rows: three per `ok` passage in the order layperson, confused_undergrad, half_remembered_term, passages in `gen_sample.jsonl` order. 69,317 kept, 4,450 dropped. Dropped rows stay in the file. `drop_reason` is the first rule that fired: `banned_phrase`, `no_question_mark`, `length`, `compound_clause`, `deictic`, `shared_number`, `duplicate_text`, `eval_overlap` (D046, D047). `assemble_queries --verify` now reports False because T14 changed `kept`.

```json
{"qid": "syn-000001", "source_passage_id": "2401.01234::003::002", "voice": "layperson", "query": "...", "generator": "claude-haiku-5-5", "kept": true, "drop_reason": null}
```

### synthetic/ranks/
Written by `train/rank_queries.py` (T14). Refuses to overwrite a non-empty directory without `--force`. `--limit` runs may not write here.

- `ranks.jsonl`: one row per query in `queries.jsonl` order (73,767, kept and dropped). Ranks are 1-based in each system's top 100, `null` if absent. `sec_rank` is the best rank of any passage from the same paper and section as the source (includes the source). Systems: `bm25`, `dense_base`, `hybrid_base` (RRF as D023).
- `{system}_top100.npy`: shape `(73767, 100)`, int32 point IDs, best first, padded with -1. Row `i` is line `i` of `queries.jsonl`.
- `ranks.manifest.json`: `n`, `k` (100), `rrf_k` (60), `systems`, `dense_backend` ("numpy"), `dense_batch_size` (128), `chunk` (4096), `limit`, `rank_base` (1), `qids_sha256` (hash of qids joined by newlines in file order), `passages_sha256`, `passages_lines`, `seconds`, `created`.

```json
{"qid": "syn-000001", "voice": "layperson", "src_point_id": 82889, "bm25_src_rank": null, "bm25_sec_rank": 12, "dense_base_src_rank": 31, "dense_base_sec_rank": 31, "hybrid_base_src_rank": 24, "hybrid_base_sec_rank": 24}
```

### synthetic/eval_overlap.jsonl
Written by `train/apply_filters.py --apply` (T14). One row per eval question (133). dense_base cosine with the query prefix. T22 uses it to report results for the exposed questions (D047).

```json
{"qid": "eval-0008", "max_sim": 0.941, "nearest_qid": "syn-051229", "n_ge_threshold": 11, "threshold": 0.85}
```
`max_sim` is the highest similarity to any synthetic query before filtering. `n_ge_threshold` counts synthetic queries at or above `threshold`.

### synthetic/hn_scored.jsonl
Written by `train/score_negatives.py` (T15). Gitignored. One row per kept query (69,317) in `queries.jsonl` order. The candidate pool before the score threshold and near-duplicate rules, with a base-reranker logit for every candidate and for the source passage. Resumable, never overwrites a complete file.

```json
{"qid": "syn-000001", "pos_ce_score": -3.12, "cands": [[12345, 12, -7.41], [67890, 13, -5.02]]}
```

- `cands`: `[point_id, baseline_rank, ce_score]`, best rank first. `baseline_rank` is the 1-based hybrid_base rank in the full index, 10 to 50.
- Pool: train-split papers only, source passage and source paper excluded. 1,913,454 candidates; 26 queries have none.
- Scores are raw bge-reranker-base logits (D024, D026), batch size 32.
- Manifest: pool rule, model, batch size, `passages_lines`, `passages_sha256`, `qids_sha256` (from the ranks manifest), `created`.

### synthetic/hard_negatives.jsonl
Written by `train/build_hard_negatives.py` (T15). Gitignored. One row per kept query in `queries.jsonl` order. Built from `hn_scored.jsonl` by dropping candidates with `ce_score` above -6 and candidates that are the source passage of another query at dense_base query-to-query cosine of 0.80 or more (D048, D050). Never overwrites an existing file. Used by T16 and T18 (D052, D061).

```json
{"qid": "syn-000001", "pos_ce_score": -3.12, "negatives": [{"passage_id": "2401.04567::002::001", "baseline_rank": 12, "ce_score": -7.41}]}
```

- `negatives` are in baseline-rank order, 0 to 41 per query. About 4,900 queries have none (3.0% / 15.6% / 2.6% of layperson / confused_undergrad / half_remembered_term). Queries are never dropped for this.
- Every negative is a train-split passage from a different paper than the source.
- Manifest: `n_queries`, `n_negatives` (764,375), `pool`, `ce_threshold` (-6.0), `ce_rule`, `near_dup_tau` (0.80), `near_dup_rule`, `scored_file_sha256`, `passages_lines`, `passages_sha256`, `created`.
- `python -m train.build_hard_negatives --check` validates order, train membership, source and source-paper exclusion, rank range, score cap, duplicates.

### synthetic/train_triples.jsonl
Written by `train/build_train_triples.py` (T16). Gitignored (holds query text). One row per kept query in `queries.jsonl` order. IDs only: the trainer joins `embed_text` from `passages.jsonl`. Never overwrites an existing file.

```json
{"qid": "syn-000001", "query": "...", "positive_passage_id": "2401.01234::003::002", "negative_passage_ids": ["2401.04567::002::001"]}
```

- `query` is stored without the prefix. The trainer adds QUERY_PREFIX (D019).
- `negative_passage_ids` has 0 or 1 entries: one drawn uniformly from the query's retained negatives, seed 24 (D055). Empty for 4,874 queries (714 / 3,573 / 587 by voice).
- Manifest: `n`, `n_with_negative`, `n_without_negative`, `k`, `seed`, `rule`, `hard_negatives_sha256`, `passages_sha256`, `created`.

## Val dev set

### synthetic_val/ (T16)
Same pipeline as `synthetic/`, run once on val-split passages (D053). Written by `train/draw_val_sample.py`, `gen_batch_val.py`, `assemble_val.py`, which refuse to overwrite. `raw/` and the query files are gitignored. Never delete `raw/shard_0.api.jsonl`.

- `gen_sample.jsonl`: same format as the train one, `shard` always 0. Manifest keys: `split`, `seed` (18), `cap_per_paper` (10), `min_tokens`, `min_function_word_fraction`, `n_val_papers`, `n_eligible`, `n`, `n_papers`, `shard_sizes`, `passages_lines`, `passages_sha256`, `created`.
- `batches.jsonl`, `raw/shard_0.*`, `gen_log.jsonl`: same formats as `synthetic/` (gen_log has no `shard` field; 2,973 rows).
- `queries.jsonl`: same format, `qid` `val-000001` to `val-006996`. `kept` and `drop_reason` set at assembly with the D046 form rules plus exact duplicate text within val. No eval-overlap rule. 6,524 kept.

### synthetic_val/dev/{tag}.json
Written by `train/dev_eval.py`, one file per evaluated model, never overwritten. Corpus is all 11,536 val passages, queries are the kept val queries, one labelled passage per query (its source, D054).

```json
{"tag": "base", "model": "BAAI/bge-base-en-v1.5", "n_passages": 11536, "n_queries": 6524, "passages_sha256": "...", "metrics": {"all": {"ndcg@10": 0.0, "mrr@10": 0.0, "recall@10": 0.0, "recall@50": 0.0}}, "qids": ["val-000001"], "ranks": [1]}
```
`metrics` keys: `all`, `layperson`, `confused_undergrad`, `half_remembered_term`. `ranks` is the 1-based source rank aligned with `qids`; ties favour the source. Dev numbers select a checkpoint and are never quoted as results.

### models/embedder/{tag}/
Written by `train/train_embedder.py`. Sentence-transformers folders `checkpoint-{step}` (every 135 steps, weights only) and `final` (copy of the last). Refuses to write into a non-empty folder. `emb-v1` holds steps 135 to 810; checkpoint-810 is selected (D058).

### synthetic_val/rr_dev_candidates.jsonl and manifest
Written by `train/build_rr_dev.py --write`, refuses to overwrite. Gitignored (holds query text). One row per kept val query (6,524) in `synthetic_val/queries.jsonl` order. Candidates are global `point_id`s (line index in `passages.jsonl`), so they go straight into `Reranker.rerank`.

```json
{"qid": "val-000001", "voice": "layperson", "query": "...", "src_point_id": 82889, "src_rank": 12, "cands": [123, 456]}
```

- `cands`: top 50 of RRF (D023, k = 60) over a val-only BM25 index (D020 settings) and dense_ft cosine over the val rows, best first. `src_rank` is the 1-based rank of the source passage in `cands`, `null` if absent.
- Manifest keys: `n`, `depth` (50), `rrf_k`, `bm25`, `dense_rows`, `embedder`, `passages_sha256`, `qids_sha256`, `created`.

### synthetic_val/rr_dev/{tag}.json
Written by `train/rr_dev_eval.py`, one file per evaluated reranker, never overwritten. Same lists for every model.

```json
{"tag": "base", "model": "base", "n_queries": 6524, "metrics": {"ALL": {"ndcg@10": 0.0, "mrr@10": 0.0, "recall@10": 0.0, "in_top50": 0.0}}, "qids": ["val-000001"], "ranks": [1], "seconds": 0.0}
```
`metrics` keys: `ALL`, `layperson`, `confused_undergrad`, `half_remembered_term`. `ranks` is the 1-based source rank after reranking, `null` if the source was not in the top 50. Dev numbers select a checkpoint and are never quoted as results.

### models/reranker/{tag}/
Written by `train/train_reranker.py`. Hugging Face folders `epoch-{n}` (model weights and tokenizer files, loadable by `Reranker(model_name=...)`), one per epoch. Refuses to write into a non-empty folder. `rr-v1` holds epochs 1 to 3; epoch-1 is selected (D065). `--smoke N` writes to `models\smoke\rr`.

## Evaluation

### eval/questions.jsonl
133 hand-written questions over 43 topics (T10). Frozen (D033): never edited. LF line endings.

```json
{"qid": "eval-0001", "question": "...", "topic": "transit method", "style": "layperson", "tags": ["acronym"]}
```
`style`: `layperson`, `confused_undergrad` or `half_remembered_term`. `tags`: possibly empty list from `acronym`, `numeric`, `multi_paper`, set at write time before any retrieval output was seen. `topic` matches a row of `eval/topics.txt`.

### data/eval/topics.txt, topics_draft.txt, questions_draft.txt
`topics_draft.txt`: one row per topic, `topic | comma-separated title/abstract keywords`, read by `eval/topic_coverage.py` and `analysis/eval/topic_spotcheck.py`. `topics.txt`: one row per topic, `topic | family | n_questions` (43 topics, 12 families). `questions_draft.txt`: hand-written source, `topic | style | tags | question` (`-` for no tags). Read only by `eval/validate_questions.py`.

### data/eval/pool.jsonl and manifest
Written by `eval/build_pool.py --write` (T19), refuses to overwrite; `--check` rebuilds and compares. One row per judgment pair (4,770), sorted by `qid` then `passage_id`. IDs only, tracked.

```json
{"qid": "eval-0001", "passage_id": "2401.01234::003::002", "in_sample": false}
```
`in_sample`: in the D066 human-review random sample (250 pairs, `random.Random(29).sample` over row indices). Manifest keys: `systems`, `depth` (10), `n_pairs`, `n_questions`, `seed`, `n_sample`, `sample_rule`, `runs_sha256` (per system), `questions_sha256`, `passages_sha256`, `created`.

### data/eval/qrels.tsv (T20)
Tab-separated, TREC style, no header: `qid  0  passage_id  grade`. Grades: 0 does not address the question, 1 partially answers it or gives needed background, 2 answers the question. One row per pool pair (4,770), grade = `final` from label_audit.jsonl (D066). Read by `eval/evaluate.py` (default `--qrels`). Tracked.

### data/eval/label_audit.jsonl (T20)
One row per pool pair (D066). IDs and grades only, tracked. `p1`, `p2`: Sonnet 5.5 grades under the two prompt wordings (`null` after two failed responses). `reviewer`: blind human reviewer grade or `null`. `in_sample`: in the seed-29 random sample of 250. `disagree`: `p1 != p2` or either is `null`. `final`: `reviewer` if set, else the shared LLM grade. `source`: `reviewer` or `llm`.

```json
{"qid": "eval-0001", "passage_id": "...", "p1": 2, "p2": 1, "reviewer": 2, "in_sample": false, "disagree": true, "final": 2, "source": "reviewer"}
```

### data/eval/label_agreement.json (T20)
Written by `eval/finalize_labels.py --write` with the two files above; all three refuse to overwrite. Tracked. Keys: `headline_reviewer_vs_llm_sample_p1_eq_p2`, `reviewer_vs_p1_sample`, `reviewer_vs_p2_sample`, `p1_vs_p2_pool` (each `n`, `agreement`, `kappa`, `kappa_ci95`, `kappa_linear`, `kappa_linear_ci95`, `confusion_rows_first_cols_second`), `disagreements_reviewer_sided_with`, `n_pool`, `n_sample`, `n_sample_p1_eq_p2`, `n_disagree`, `n_reviewed`, `final_grade_counts`, `excluded_no_grade2`, `excluded_no_grade1`, `n_questions_kept`, `created`, `bootstrap`.

### data/eval/raw/ (T19)
Gitignored. Written by `eval/grade_batch.py`. Per stage (`pilot`, `pilot2`, `main`): `{stage}.batch.json` (batch ID, model, prompt hashes, output schema), `{stage}.api.jsonl` (verbatim Batch API results, never delete) and `{stage}.jsonl` (one parsed row per request: `custom_id`, `qid`, `passage_id`, `version`, `result_type`, `stop_reason`, `input_tokens`, `output_tokens`, `grade`, `ok`; `grade` is always `null` for the pilots).

### data/eval/review/ (T20)
`review.txt` is gitignored (passage text); `review.tsv` and `review_key.json` are tracked (IDs and grades only). Written by `eval/review_sheet.py build`, refuses to overwrite. `review.txt`: grading rules, then one block per item (question, paper title, section, passage). `review.tsv`: `item_id  grade  note`, one row per item, filled by the human reviewer (grade 0, 1 or 2). `review_key.json`: `{"seed": 29, "items": {"R001": {"qid": ..., "passage_id": ...}}}`. 635 items: the 250-pair sample plus the 413 P1/P2 disagreements, 28 in both, shuffled with seed 29.

### runs/{system}.jsonl
System names: `bm25`, `dense_base`, `dense_ft`, `hybrid_base`, `hybrid_base_rerank_base`, `hybrid_ft_embed`, `hybrid_ft_embed_rerank_ft`.

- bm25, dense_base, dense_ft, hybrid_base, hybrid_ft_embed hold the top 100. `score` is the BM25 score, cosine similarity (dense) or RRF score (hybrid).
- Reranked systems (`hybrid_base_rerank_base`, `hybrid_ft_embed_rerank_ft`) hold the top 50, reranked from the top 50 of the fused list (D024). `score` is the raw reranker logit. `hybrid_ft_embed_rerank_ft` uses `models/reranker/rr-v1/epoch-1`.
- Scores are comparable within a system only.

```json
{"qid": "eval-0001", "system": "hybrid_ft_embed", "results": [{"passage_id": "...", "score": 0.83}]}
```

### results/per_query/{system}.jsonl
Written by `eval/ablation.py` (T21; `eval/evaluate.py` writes the same format for one threshold). One row per kept question (111, D066) per system per `min_grade`, grade 2 rows first. T22 aggregates from these. `min_grade` is the relevance threshold for recall, MRR and paper_hit (2 primary, 1 appendix variant). `judged@k` is the fraction of the top k with a label in qrels.tsv.

```json
{"qid": "eval-0001", "system": "bm25", "min_grade": 2, "ndcg@10": 0.0, "recall@10": 0.0, "recall@20": 0.0, "mrr@10": 0.0, "paper_hit@10": 0.0, "judged@10": 0.0, "judged@20": 0.0}
```

### results/{experiment}.json and .md
Written by `eval/ablation.py` (T21, D067); refuses to overwrite. `.md` holds the same tables for reading. Every `{mean, ci95}` is over the kept questions with the shared bootstrap (10,000, seed 0). `systems` uses grade >= 2, `systems_grade1` grade >= 1. `comparisons` keys are `"{baseline} -> {treatment}"`; `diff` is treatment minus baseline; only nDCG@10 has a `test`. Breakdown keys: `style=...`, `tag=...` (`tag=untagged` for no tags); each has its own bootstrap.

```json
{"experiment": "ablation-v1", "date": "2026-12-06", "n_questions": 111, "excluded": ["eval-0006"], "n_boot": 10000, "n_perm": 10000, "seed": 0, "alpha": 0.05, "primary": "ndcg@10", "wandb_run": "1mck2gub",
 "systems": {"bm25": {"ndcg@10": {"mean": 0.0, "ci95": [0.0, 0.0]}}}, "systems_grade1": {},
 "comparisons": {"bm25 -> dense_base": {"baseline": "bm25", "treatment": "dense_base", "diff": {"ndcg@10": {"mean": 0.0, "ci95": [0.0, 0.0]}}, "diff_grade1": {}, "cluster_ci95_ndcg@10": [0.0, 0.0], "wins_ties_losses": [0, 0, 0], "test": {"p": 0.0, "p_holm": 0.0, "reject": true}}},
 "breakdowns": {"style=layperson": {"n": 39, "systems": {}, "comparisons": {}}}, "n_families": 12}
```

### results/analysis-v1.json, .md and results/charts/
Written by `eval/t22_analysis.py` (T22, D068); refuses to overwrite. IDs and numbers only. Top-level keys: `experiment`, `date`, `n_questions`, `excluded`, `n_boot`, `n_perm`, `seed`, `alpha`, `wandb_run`, `refusal_cluster` (`n`, `qids`), `buckets` (`low`/`mid`/`high`: `range`, `n`, `style`, `tag`, `mean_grade2`, `systems`, `comparisons`), `gap_tests` (`headline`, `embedder`: `pair`, `gain_low`, `gain_high`, `low_minus_high`, `spearman_gain_vs_overlap`, `test`), `spearman_overlap_vs_grade2`, `held_out` (`n_both`, `n_test_gold`, `systems.{s}.recall@{k}` with `test_gold`, `train_gold`, `test_minus_train`, `test_gold_all`; `pairs`), `exposure` (`exposed`, `not_exposed`), `per_question` (`qid`, `overlap`, `n_grade2`, `bucket`, `exposed`). Charts: `ndcg_by_system`, `vocab_gap`, `heldout_recall20`, each `.png` and `.svg`.

### results/failure-v1.json, .md (T30)
Written by `eval/failure_analysis.py` (D077); refuses to overwrite. IDs and numbers only. A rate is `{k, n, rate, ci95}` (Wilson), a mean `{n, mean, ci95}` (bootstrap); `ci95` is `null` below n = 5. Keys: `experiment`, `date`, `decision`, `n_questions`, `excluded`, `n_boot`, `seed`, `wandb_run`, `rates` (per group: `failure` per system, `regression`), `stage` (`failures`, `regressions`, `failure_overlap`), `tokeniser` (`by_group`, `failure`), `multi_paper`, `gold_count` (`few`/`many`, each `all`/`low`/`mid`/`high`), `refusal_cluster`, `per_question` (`qid`, `n_grade2`, `gold_papers`, `fail_system_4`, `fail_system_6` (`null`, `first_stage` or `reranker`), `gain`, `regression`, `tokens`, `lost`, `split`, `refusal_cluster`).

### data/eval/failure_cases/ and results/failure-cases-v1.json (T30)
Written by `eval/failure_cases.py build`, refuses to overwrite. Gitignored: `cases.txt` holds question and passage text, `cases.tsv` (`qid  cause  note`) is filled by the human reviewer. Claude does not open either (D077). `tally` writes the tracked JSON: `system`, `n`, `coders`, `counts` per cause code and `cases` (`qid`, `cause`, `stage`, `style`, `tags`), never the notes.

### data/offtopic/questions_draft.txt and questions.jsonl (T26)
`questions_draft.txt`: hand-written by the human reviewer (D072), `tier | question`, `#` comments. `questions.jsonl`: written once by `python -m app.validate_offtopic data\offtopic\questions_draft.txt --final`, frozen, LF endings (`-text`), 30 per tier.
```json
{"qid": "off-0001", "tier": "unrelated", "question": "..."}
```
`tier`: `unrelated` (not astronomy) or `adjacent` (astronomy outside planetary science).

### synthetic_val/abstain_scores.jsonl and data/offtopic/scores.jsonl (T26)
Written by `app.calibrate_abstain score-val` and `score-offtopic` through the app's `Retriever` (system 6, one query at a time); refuse to overwrite. Each has a `.manifest.json` (decision, n, reranker, input and passages SHA-256, created). `--limit N` smoke files go to `scratch_synth	26_smoke\`.
```json
{"qid": "val-000001", "voice": "layperson", "top_score": 7.41, "top_passage_id": "..."}
{"qid": "off-0001", "tier": "unrelated", "top_score": -9.8, "top_passage_id": "..."}
```
`top_score` and `top_passage_id` are `null` when nothing was retrieved.

### results/abstention-v1.json, .md and abstention-eval-v1.json, .md (T26)
Written by `app.calibrate_abstain report` and `eval-check` (D072); refuse to overwrite. Each rate is `{n, abstained, rate, ci95}` (Wilson). `abstention-v1`: `threshold`, `val_false_abstention` (`all` and per voice), `offtopic_abstention` (`all` and per tier), `auroc_val_vs_offtopic`, `quantiles` (`q00` to `q100`, `n_none`), `inputs`. `abstention-eval-v1`: `threshold`, `run`, `run_sha256`, `eval_false_abstention.kept` (111), `eval_excluded_abstention.excluded` (22), `abstained_qids`.

## App API (T23)

### POST /ask
Request `{"question": "...", "level": "layperson"}`: question 1 to 1,000 characters, whitespace collapsed; `level` is `layperson` (default), `undergrad` or `grad`, else 422. Response (D069, D070):
```json
{"question": "...", "level": "layperson",
 "short_answer": "... [1]", "papers_say": "... [1] ... [2]",
 "glossary": [{"term": "as written in passage n", "definition": "...", "n": 2, "passage_id": "...", "definition_source": "background"}],
 "status": "ok", "stop_reason": "end_turn", "model": "claude-sonnet-5-5",
 "citations": [{"n": 1, "passage_id": "...", "paper_id": "...", "title": "...", "section_title": "...", "url": "https://arxiv.org/abs/...", "snippet": "<= 300 chars"}],
 "citation_check": {"removed_out_of_range": 0, "no_citations": false},
 "glossary_check": {"dropped_bad_n": 0, "dropped_term_not_in_passage": 0, "dropped_over_cap": 0},
 "go_deeper": [{"rank": 8, "passage_id": "...", "paper_id": "...", "title": "...", "section_title": "...", "url": "...", "score": 3.1, "snippet": "<= 300 chars", "is_review": true}],
 "context_passage_ids": ["... 5 ids, [1] first"], "top_rerank_score": 10.84, "abstain_threshold": 1.23,
 "results": [{"rank": 1, "passage_id": "...", "paper_id": "...", "title": "...", "section_title": "...", "url": "...", "score": 10.84}],
 "timings_ms": {"retrieve": 0.0, "rerank": 0.0, "generate": 0.0, "total": 0.0}}
```
- `status`: `ok`, `parse_error` (output not valid JSON in the D070 schema), `refused`, `truncated` (hit `max_tokens`), `not_covered` (D072: top logit below `abstain_threshold`, or nothing retrieved; no call made, `stop_reason` `not_covered`, `model` null, `context_passage_ids` empty), `other`. Every status except `ok` returns empty text fields, an empty glossary and no citations.
- `abstain_threshold` is the D072 threshold from `app/abstain.json`, or `null` before calibration (then only empty retrieval abstains).
- `citations` lists the [n] that survive the check in `short_answer` and `papers_say`, in n order. `n` indexes `context_passage_ids`. Glossary `n` is the passage the term was found in, not a citation.
- `definition_source` is always `background`: definitions are general knowledge, not claims from the papers (D070).
- `go_deeper`: up to 3 suggestions (D071), the best passage per paper after the context, never from a context paper. For layperson and undergrad, review papers within rank 20 come first. `rank` is the reranked rank. Returned for every status except `not_covered`, which returns an empty list.
- `results` is the reranked top 10 (raw logits). `top_rerank_score` is `null` when nothing was retrieved.
- Full passage text is never returned, only snippets (D006).

### app/abstain.json (T26)
Written once by `python -m app.calibrate_abstain fix` (D072), tracked, never overwritten. Read by `AskPipeline.load`.
```json
{"threshold": 1.23, "decision": "D072", "rule": "percentile 5.0 (numpy linear) of top_rerank_score over 6524 kept val queries", "reranker": "models/reranker/rr-v1/epoch-1", "val_scores_sha256": "...", "date": "2026-12-08"}
```

### GET / and POST /ui/ask (T27)
`GET /` is the learning page (`app/templates/index.html`, D073); `/static/` serves `htmx.min.js` (2.0.11, vendored) and `style.css`. `POST /ui/ask` takes a URL-encoded form (`question`, `level`), runs the same `AskPipeline.ask` as `/ask` and returns an HTML fragment (`result.html`), not JSON. Validation failures (empty, over 1,000 characters, unknown level, body not UTF-8) return 422 with a message fragment; models not loaded 503; a pipeline exception 500 with a generic message (logged, never shown). All text is escaped; `[n]` links to `#src-n` only for surviving citations.

### GET /health
`{"status": "ok", "corpus": "evaluated"}` once the models are loaded and the startup warm-up (one retrieve and rerank, no LLM call) has run. `corpus` is `evaluated` when `passages.jsonl` has the evaluated SHA-256 (D074), `differs` otherwise, and `unknown` when a pipeline is injected (tests).

## Release (T28)

### release/models.lock.json
Written once by `python -m release.publish_models upload` (D075), tracked, refuses to overwrite. Read by `ingest.rebuild` (download at the pinned revision, check every hash) and by `publish_models verify`.
```json
{"decision": "D075", "models": {"embedder": {"repo_id": "Tentomushi/plainsight-embedder-v1", "revision": "<commit>", "local_dir": "models/embedder/emb-v1/checkpoint-810", "files": {"config.json": "<sha256>"}}, "reranker": {"...": "..."}}}
```

### data/release/dataset/ and release/dataset.lock.json (T31)
`python -m release.publish_dataset build` writes the gitignored `data/release/dataset/` (refuses to overwrite) and `data/release/build_report.json` (counts). Files, as uploaded to `Tentomushi/plainsight-queries` (D078), never with passage text:
- `queries/train.jsonl`, `queries/validation.jsonl`: `qid`, `source_passage_id`, `voice`, `query` (null if withheld), `kept`, `drop_reason`, `withheld` (shares 10+ consecutive lowercase `\w+` words with the source passage).
- `hard_negatives/train.jsonl`: `qid`, `pos_ce_score`, `negatives` (`passage_id`, `baseline_rank`, `ce_score`), as `synthetic/hard_negatives.jsonl`.
- `benchmark/questions.jsonl`: `eval/questions.jsonl` fields plus `kept` (at least one grade-2 passage, D066). `benchmark/qrels.jsonl`: `qid`, `passage_id`, `grade`.

`release/dataset.lock.json` is written once by `upload` (tracked, refuses to overwrite) and read by `verify`:
```json
{"decision": "D078", "repo_id": "Tentomushi/plainsight-queries", "revision": "<commit>", "files": {"queries/train.jsonl": "<sha256>"}}
```

## Audit logs (not contracts)

- `processed/parse_log.jsonl`: one row per attempted paper (3,009), status `parsed`, `dropped` or `error`, with garble ratio, coverage and kept and dropped titles. A paper with garble above 0.01 is dropped on future runs.
- `processed/chunk_drops.jsonl`: one row per dropped unit or passage. `reason`: `unit_lt_50_tokens`, `missing_spaces`, `long_letter_runs`, `low_function_words`, `table_residue`, `comma_density`. `chunk_idx` is `null` for unit-level drops.
- `synthetic/gen_log.jsonl`: one row per sampled passage (30,815). `status`: `ok`, `unusable`, `refusal`, `parse_error`, `request_error`. Only `ok` produces queries.

## Contract-breaking changes

| Date | Change |
|------|--------|
| 2026-10-25 | `passage_id` section index widened from :02d to :03d (244 units above idx 99, max 175) |
| 2026-10-25 | `n_tokens` counts `text` only; `chunk_idx` assigned before filtering |
| 2026-10-27 | Reranked runs hold the top 50 with raw logits as `score` (D024) |
| 2026-10-31 | `eval/questions.jsonl` gained `tags` |
| 2026-11-09 | `synthetic/queries.jsonl`: T14 set `kept` and `drop_reason` |
| 2026-11-17 | Added system `dense_ft` to runs (D060) |
| 2026-11-19 | Added system `hybrid_ft_embed_rerank_ft` to runs (D065) |
| 2026-11-20 | Added `data/eval/pool.jsonl` (D066) |
| 2026-12-05 | Added `data/eval/qrels.tsv`, `label_audit.jsonl`, `label_agreement.json` (D066) |
| 2026-12-06 | `results/per_query/{system}.jsonl` holds the 111 kept questions at both `min_grade` values; `results/{experiment}.json` format fixed (D067) |
| 2026-12-07 | Added `results/analysis-v1.json`, `.md` and `results/charts/` (D068) |
| 2026-12-07 | Added the `/ask` and `/health` API contract (D069) |
| 2026-12-07 | `/ask`: `level` added; `answer` replaced by `short_answer`, `papers_say`, `glossary`; `glossary_check` and status `parse_error` added (D070) |
| 2026-12-07 | Built `processed/papers.jsonl` (adds `review_basis`), added `review_labels.tsv`; `/ask` gains `go_deeper` (D071) |
| 2026-12-08 | `/ask`: status `no_passages` replaced by `not_covered` (also below the threshold), `abstain_threshold` added, no `go_deeper` when abstaining; added `app/abstain.json`, `data/offtopic/`, abstention score and results files (D072) |
| 2026-12-10 | Added `GET /`, `/static/` and the HTML fragment endpoint `POST /ui/ask`; `/ask` JSON unchanged (D073) |
| 2026-12-11 | `/health` gains `corpus`; added tracked `data/corpus/html_manifest.tsv` and `metadata.jsonl` (`build_papers` now reads metadata from it), `release/models.lock.json`, and the setup's `rebuild_state.json` and `rebuild_report.json` (D074, D075) |
| 2026-12-12 | Added `results/failure-v1.json`, `.md`, `results/failure-cases-v1.json` and the gitignored `data/eval/failure_cases/` (D077) |
| 2026-12-17 | Added the release dataset files and `release/dataset.lock.json` (D078) |
