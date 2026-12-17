# Plainsight: project plan

## Purpose

RAG system over exoplanet and planetary-science papers. A fine-tuned retriever and reranker bridge the gap between how learners phrase questions and how papers are written. AI engineer portfolio project. The headline result is the measured gain from fine-tuning, shown on a hand-checked benchmark.

## Fixed constraints

- Windows, Python 3.11, one 12 GB GPU (RTX 5070). Commands in these docs use Command Prompt (cmd) syntax.
- Evaluation rigor comes first. Never cut the evaluation. Pre-declare metrics and selection rules. Never tune on the 133 eval questions.
- No deadlines (D059). No task is dropped, shortened or reordered for time. One step at a time, each with a command that verifies it.
- Raw full text stays local. The public demo shows short snippets with arXiv links. Never redistribute full text (D006).

## Concept

- Corpus: arXiv astro-ph.EP papers from 2024 onward, exoplanet and planetary topics, about 3,000 papers with arXiv HTML.
- Learner: curious layperson through undergrad.
- Core claim: a retriever fine-tuned on learner-style questions beats off-the-shelf retrieval, especially when the question shares little vocabulary with the gold passage.
- The learning layer (level-aware answers, citations, glossary, go-deeper, abstention) is a thin product on top. It must not swallow the retrieval and evaluation work.

## Design

### 1. Ingestion
- Metadata from the arXiv snapshot (2026-10-18). Full text from arXiv HTML. Skip papers with no HTML.
- Requests at least 3 s apart, cached locally.
- BeautifulSoup parse: keep section titles and body text, drop references and boilerplate, inline math to plain text.

### 2. Passages and splits
- Passages up to 400 tokens, overlap within a section only. Title and section heading prepended before embedding (`embed_text`).
- Split 70/10/20 by paper, seed 0, frozen (D018).

### 3. Training data
- 30,815 train-split passages. Claude Haiku 5.5 (Batch API) writes three learner-style questions each: layperson, confused undergrad, half-remembered term (D037, D042, D043).
- Filters: form failures, duplicate text, closeness to eval questions. No rank-based drop (D045 to D047).
- Hard negatives: hybrid_base ranks 10 to 50, train papers only, excluding the source passage, its paper, near-duplicate query sources and candidates the base reranker scores above -6 (D048 to D051).

### 4. Systems

| # | Run name | What it is |
|---|----------|-----------|
| 1 | bm25 | bm25s over `embed_text` |
| 2 | dense_base | bge-base-en-v1.5 in Qdrant |
| 3 | hybrid_base | RRF of 1 and 2 |
| 4 | hybrid_base_rerank_base | 3, then bge-reranker-base on the top 50 |
| 5 | hybrid_ft_embed | RRF of BM25 and the fine-tuned embedder |
| 6 | hybrid_ft_embed_rerank_ft | 5, then the fine-tuned reranker (T18) |
| side | dense_ft | fine-tuned embedder alone, to isolate its effect (D060) |

Main ladder is 1 to 6. Fine-tuning: sentence-transformers, cached MNRL, fp16 (embedder); plain PyTorch loop with a softmax group loss over the positive and up to 7 negatives (reranker, D063 to D065). Every run is tracked in Weights & Biases.

### 5. Evaluation
- Test set: 133 hand-written learner questions over 43 topics (D031 to D033). Frozen.
- Labels: top 10 of every system pooled per question (D036, 4,770 pairs). Claude Sonnet 5.5 grades each pair 0 to 2 twice, with two prompt wordings. A human reviewer grades, blind, every pair where the two disagree plus a fixed random sample of 250. Report kappa (D066).
- Metrics (D028): nDCG@10 is the single primary metric. Also Recall@10/20, MRR@10, paper-level hit. Report judged@10 and judged@20 per system.
- Statistics (D029): bootstrap CIs, paired tests with Holm correction over six pre-fixed comparisons.
- Generalisation: the index holds all papers. Report gold from held-out test papers separately from train papers (D034).
- Vocabulary-gap analysis: bucket queries by lexical overlap with the gold passage. Show where fine-tuning helps most.
- Failure analysis: acronyms, numeric questions, multi-paper answers.

### 6. Learning layer
- Level selector (layperson, undergrad, grad) changes the prompt, not the retrieval.
- Answer: short answer, "what the papers say" with inline citations to retrieved passages only, glossary from the retrieved text.
- Go deeper: three follow-up passages, preferring review-style papers for beginners.
- Abstention: if the top reranker score is below a threshold calibrated on val plus off-topic questions, answer "not covered".
- Stack: FastAPI, Gradio or HTMX, Qdrant, docker-compose.

### 7. Repo layout

```
plainsight/
  ingest/  retrieval/  data/  train/  eval/  app/  tests/  runs/  results/  analysis/
```
`models/` and most of `data/` are local and gitignored. `ingest/`, `retrieval/`, `train/` and `eval/` hold the pipeline. `analysis/` holds the one-off studies behind individual decisions (see `analysis/README.md`).

### 8. Deliverables
- Fine-tuned models and the query dataset (queries and passage IDs only) on Hugging Face, with model cards.
- README leading with the ablation table and vocabulary-gap chart, then failure analysis, architecture, how to run. Inputs for it are collected in DECISIONS.md under "README inputs".
- Tests and CI (chunking, RRF, metrics, smoke eval).

## Current status

2026-12-17. T01 to T33 done. All tasks complete. Ablation (D067, 111 questions): nDCG@10 0.607 (hybrid_base_rerank_base) to 0.657 (hybrid_ft_embed_rerank_ft), +0.050, Holm p 0.024. Vocabulary gap (D068): the gain is +0.118 on low-overlap questions and +0.021 on high (Holm p 0.024), with a gold-count confound. T23: /ask API runs system 6 and answers with claude-sonnet-5-5 from the top 5 passages (D069). T24: level selector, structured short answer, papers-say and glossary with checks; format pilot 12/12 parsed (D070). T25: papers.jsonl with a review flag (60 of 3,008: 40 from arXiv comments, 20 hand-labelled), go-deeper returns 3 passages from new papers with reviews first for beginners (D071). T26: /ask abstains (`not_covered`, no generation) when the top reranker logit is below 4.957, the 5th percentile over 6,524 val queries; it catches 24/30 unrelated but 4/30 adjacent-astronomy off-topic questions, and wrongly refuses 1 of 111 eval questions (D072). T27: one HTMX page served by the FastAPI app at `/`, with linked citations, glossary, go-deeper and a not-covered view (D073). T28: both models public on Hugging Face at pinned revisions (D075); docker-compose with a resumable setup job that rebuilds the corpus from arXiv. The cold start from a fresh clone (about 3.1 h, GPU) reproduced `passages.jsonl` and `papers.jsonl` byte for byte and a bit-identical dense index, and the app answered from the evaluated corpus (D074). T29 (D076): 136 tests (new parser, BM25 and smoke-eval tests) pass on Windows and in a clean Linux container; `.github/workflows/ci.yml` runs them on Ubuntu and Windows plus a compose-config check; the app on CPU matched GPU statuses and top 10 on 3 made-up questions. First GitHub Actions run green on 2026-12-12 (run 48911750912). T30 (D077): questions with no grade-2 passage in the top 10 fall from 24 to 11 of 111 (system 4 to 6), 8 of the 11 being reranker misses. The human reviewer coded the 11: near_miss 4, vocabulary 3, narrow_gold 3, multi_paper 1, none number or acronym; one disputed grade-1 label (eval-0078) stays frozen. T31 (D078): query dataset public as `Tentomushi/plainsight-queries` (CC BY 4.0): synthetic train and val queries, hard-negative IDs, the 133-question benchmark and qrels, no passage text; 17 queries withheld by a 10-word verbatim check; model cards link it. T32: README.md (results, vocabulary gap, failure analysis, architecture, how to run, limitations) and an MIT LICENSE. T33: CV bullet filled from the results log (below).

## Tasks

### Phase 1: corpus, baselines, test questions (done)
- [x] T01 Project setup: repo, venv, Git/GitHub, W&B, folders
- [x] T02 Candidate astro-ph.EP papers from the metadata snapshot
- [x] T03 HTML fetcher, run to 3,009 papers
- [x] T04 HTML parser
- [x] T05 Chunker with unit tests
- [x] T06 Paper-level 70/10/20 split
- [x] T07 Indexes: BM25 and dense (Qdrant via Docker)
- [x] T08 Hybrid (RRF) and off-the-shelf reranker
- [x] T09 Eval harness with tests
- [x] T10 133 learner questions over 43 topics (overshoot to absorb T20 attrition, D032)
- [x] T11 Systems 1 to 4 run on the questions

### Phase 2: training data, fine-tuning, evaluation
Done when: the seven-system ablation table exists with confidence intervals and hand-checked labels.

- [x] T12 Query-generation prompt tested on 50 passages
- [x] T13 Synthetic queries for 30,815 train passages
- [x] T14 Query filters
- [x] T15 Hard negatives
- [x] T16 Embedder fine-tune (emb-v1, checkpoint-810)
- [x] T17 Fine-tuned index, runs for dense_ft and hybrid_ft_embed
- [x] T18 Fine-tune the reranker on the D050 negatives (D061; the LLM-judge filter failed validation; rr-v1 epoch-1 selected)
- [x] T19 Pool the top 10 of all seven systems per question, Sonnet 5.5 pre-grades 0 to 2
- [x] T20 Human review of P1/P2 disagreements plus the 250-pair random sample, record kappa (D066)
- [x] T21 Full ablation with bootstrap CIs and paired tests
- [x] T22 Held-out-vs-train split, vocabulary-gap analysis, charts

### Phase 3: learning app, polish, release
Done when: a clean clone runs with one docker-compose command and the models and write-up are public.

- [x] T23 /ask API (retrieve, rerank, generate from retrieved passages only)
- [x] T24 Level-aware answer prompt (citations, glossary)
- [x] T25 Go-deeper suggestions (review-style papers for beginners)
- [x] T26 Abstention threshold calibrated on val plus off-topic questions
- [x] T27 Frontend
- [x] T28 docker-compose, cold start from a fresh clone
- [x] T29 Tests and GitHub Actions CI
- [x] T30 Failure analysis
- [x] T31 Publish models and query dataset to Hugging Face with model cards
- [x] T32 README
- [x] T33 CV bullet from own results only

## CV bullet template

"Fine-tuned an embedding model and cross-encoder reranker on [N] synthetic learner-style queries over [N] exoplanet papers, improving nDCG@10 from [X] to [Y] on a hand-labelled benchmark ([N] queries, [kappa] annotator agreement), with the largest gains on low-lexical-overlap questions. Released models and benchmark on Hugging Face."

Fill the brackets only with numbers your own results produced.

**Filled (T33, 2026-12-17):**

"Fine-tuned an embedding model and cross-encoder reranker on 69,317 synthetic learner-style queries over 2,106 exoplanet papers, improving nDCG@10 from 0.607 to 0.657 (+0.050, Holm p = 0.024) on a 111-query benchmark with LLM-graded, human-checked labels (human-LLM kappa 0.60), with the largest gains on low-lexical-overlap questions (+0.118 vs +0.021). Released models, queries and benchmark on Hugging Face."

"Hand-labelled" and "annotator agreement" were reworded: the LLM graded every pair, and kappa is human-vs-LLM agreement on the random sample (D066).
