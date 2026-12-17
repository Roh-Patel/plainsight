# Plainsight

Retrieval-augmented question answering over recent exoplanet and planetary-science papers, for learners. Plainsight fine-tunes a retriever and a reranker to bridge the gap between how a curious layperson or undergraduate asks a question and how papers are written, then measures that gain on a hand-labelled benchmark.

**Headline:** on 111 hand-written learner questions, the fine-tuned pipeline reaches nDCG@10 **0.657** against **0.607** for the same pipeline with off-the-shelf models (+0.050, 95% CI +0.014 to +0.085, Holm-corrected p 0.024). The gain is concentrated on questions that share few words with the passage that answers them (+0.118 in the lowest-overlap third, +0.021 in the highest).

Models and data on Hugging Face: [plainsight-embedder-v1](https://huggingface.co/Tentomushi/plainsight-embedder-v1) · [plainsight-reranker-v1](https://huggingface.co/Tentomushi/plainsight-reranker-v1) · [plainsight-queries](https://huggingface.co/datasets/Tentomushi/plainsight-queries)

## Results

Seven retrieval systems over 116,356 passages from 3,008 arXiv astro-ph.EP papers (2024 onward). Mean over 111 questions with 95% bootstrap confidence intervals (10,000 resamples). Full tables: [`results/ablation-v1.md`](results/ablation-v1.md).

| # | System | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| 1 | BM25 | 0.442 (0.403 to 0.482) | 0.266 (0.211 to 0.324) | 0.355 (0.282 to 0.430) |
| 2 | bge-base-en-v1.5 (dense) | 0.538 (0.497 to 0.579) | 0.402 (0.344 to 0.461) | 0.477 (0.403 to 0.554) |
| 3 | Hybrid: 1 + 2, reciprocal rank fusion | 0.555 (0.518 to 0.591) | 0.408 (0.345 to 0.471) | 0.461 (0.387 to 0.538) |
| 4 | 3, then bge-reranker-base on the top 50 | 0.607 (0.571 to 0.643) | 0.473 (0.410 to 0.537) | 0.506 (0.432 to 0.583) |
| 5 | Hybrid: BM25 + fine-tuned embedder | 0.585 (0.554 to 0.616) | 0.400 (0.344 to 0.457) | 0.460 (0.385 to 0.535) |
| **6** | **5, then the fine-tuned reranker** | **0.657 (0.626 to 0.687)** | **0.559 (0.503 to 0.613)** | **0.544 (0.472 to 0.618)** |
| side | Fine-tuned embedder alone | 0.546 (0.510 to 0.581) | 0.367 (0.305 to 0.429) | 0.396 (0.325 to 0.469) |

Seven comparisons were fixed before any label existed and tested with paired randomization tests, Holm-corrected:

| Comparison | nDCG@10 difference (95% CI) | Holm p |
|---|---|---|
| BM25 → dense | +0.096 (+0.049 to +0.143) | 0.0007 |
| dense → hybrid | +0.016 (−0.012 to +0.045) | 0.83 |
| hybrid → + base reranker (3 → 4) | +0.052 (+0.018 to +0.088) | 0.024 |
| base pipeline → fine-tuned embedder, no reranker (4 → 5) | −0.022 (−0.065 to +0.018) | 0.83 |
| fine-tuned embedder → + fine-tuned reranker (5 → 6) | +0.072 (+0.040 to +0.105) | 0.0007 |
| base dense → fine-tuned dense | +0.008 (−0.041 to +0.057) | 0.83 |
| **base pipeline → fine-tuned pipeline (4 → 6)** | **+0.050 (+0.014 to +0.085)** | **0.024** |

**The reranker carries the gain.** The fine-tuned embedder on its own shows no measurable improvement over the base model (+0.008). Fine-tuning the reranker is what moves the full pipeline.

### Where fine-tuning helps: the vocabulary gap

![nDCG@10 by question-gold lexical overlap](results/charts/vocab_gap.png)

Questions are split into thirds by lexical overlap: the share of the question's word stems found in the best-matching relevant passage. The fine-tuned pipeline gains +0.118 over the base pipeline on low-overlap questions and +0.021 on high-overlap ones. The difference, +0.096, was a pre-declared test (Holm p 0.024). The fine-tuned embedder alone shows the same pattern more sharply: +0.078 on low overlap, −0.051 on high.

The buckets are confounded: low-overlap questions have fewer relevant passages (3.2 against 7.5 on average) and more acronym questions (9 against 1). Stratifying by the number of relevant passages, the gain is still largest at low overlap in both strata (+0.130 and +0.084), but those cells hold 10 to 27 questions and were not tested.

**Held-out papers.** The index holds all papers, including those whose passages generated training questions. On the 50 questions with relevant passages in both, the fine-tuned pipeline's recall@20 is 0.672 on test-split papers and 0.683 on training-split papers, so it does not favour passages it was trained on.

## Failure analysis

A failure is a question with no fully answering passage in the top 10. Failures fall from **24 of 111** (system 4) to **11 of 111** (system 6): fine-tuning fixes 18, breaks 5, and 6 fail under both. Descriptive only, no tests ([`results/failure-v1.md`](results/failure-v1.md)).

- **The remaining failures are mostly the reranker's.** In 8 of the 11, a fully answering passage was among the 50 candidates but ranked below 10.
- **Fine-tuning also loses ground.** System 6 scores below system 4 on 40 questions. They lost 74 relevant passages from the top 10, and 46 of those never reached the reranker, because they fell out of the fine-tuned first stage's top 50.
- **Multi-paper questions do not improve** on this measure (4 of 27 fail under each system).
- **Tokenisation is not the problem.** BM25 drops 6 of 1,119 question tokens (single characters).
- **Reading the 11 failures** (one coder, with a codebook fixed before reading): 4 are near misses, with on-topic passages that only partly answer; 3 are vocabulary mismatches; 3 have relevant passages that answer only a side detail, or the question is vague; 1 needs several papers. None was caused by a number or an acronym, although 4 of the 11 carry those tags.

Question tags and question styles nearly coincide in the benchmark (all 38 untagged questions are layperson-style), so per-tag differences cannot be read as tag effects.

## How it works

```mermaid
flowchart LR
  A[arXiv HTML<br/>3,008 papers] --> B[Parse and chunk<br/>116,356 passages]
  B --> C[BM25]
  B --> D[Fine-tuned embedder<br/>Qdrant]
  Q[Learner question] --> C & D
  C & D --> E[Reciprocal rank fusion<br/>top 50]
  E --> F[Fine-tuned reranker]
  F -->|top score below threshold| N[Not covered]
  F -->|top 5 passages| G[Claude Sonnet 5.5<br/>level-aware answer]
  G --> H[Answer with citations,<br/>glossary, go deeper]
```

**Corpus.** arXiv astro-ph.EP papers from 2024 onward that have arXiv HTML (3,009 fetched, 3,008 parsed). Passages are up to 400 tokens within a section, with the paper and section titles prepended for embedding. Papers are split 70/10/20 into train, validation and test (2,106 / 301 / 601).

**Training data.** Claude Haiku 5.5 wrote three questions for each of 30,815 training-split passages, one per learner voice: layperson, confused undergraduate, and half-remembered term. Form, duplicate and benchmark-overlap filters kept 69,317 of 73,767. Hard negatives are hybrid ranks 10 to 50 from other training papers, with likely false negatives removed using the base reranker's score.

**Fine-tuning.**
- **Embedder:** bge-base-en-v1.5 with cached multiple-negatives ranking loss, 3 epochs.
- **Reranker:** bge-reranker-base with a softmax loss over the positive and up to 7 negatives.
- **Selection:** both checkpoints were chosen on a separate synthetic dev set over validation papers. The benchmark was never used for selection or tuning.
- **Tracking:** every run is logged in Weights & Biases.

**Benchmark.**
- **Questions:** 133 hand-written learner questions over 43 topics, written from memory before any system output existed, then frozen.
- **Pool:** the top 10 of all seven systems per question, 4,770 pairs.
- **Grading:** Claude Sonnet 5.5 graded every pair 0 to 2, twice, with two prompt wordings. A human reviewer graded, blind, every pair where the two disagreed plus a random sample of 250. Human-LLM agreement is Cohen's kappa 0.604 (95% CI 0.509 to 0.694).
- **Scoring:** 22 questions with no fully answering passage are excluded, leaving 111.
- **Pre-registration:** metrics, comparisons and analysis rules were written down before the data that tests them was seen ([`docs/DECISIONS.md`](docs/DECISIONS.md)).

**Learning app.**
- **Levels:** a level selector (layperson, undergrad, grad) changes the answer prompt, not the retrieval.
- **Answers:** Claude Sonnet 5.5 answers from the top 5 passages only, with inline citations checked against those passages and a glossary of terms found in them.
- **Go deeper:** three passages from other papers, with review papers first for beginners.
- **Abstention:** if the top reranker score is below 4.957 (the 5th percentile over 6,524 validation questions), the app answers "not covered" without calling the model. That catches 24 of 30 unrelated questions but only 4 of 30 questions from neighbouring areas of astronomy, and it wrongly refuses 1 of the 111 benchmark questions.
- **Snippets only:** the page shows snippets with arXiv links, never full text.

## Run it

You need Docker with Compose, an [Anthropic API key](https://console.anthropic.com/) for answers, and preferably an NVIDIA GPU. Passage text is not distributed (paper licences vary), so the first run rebuilds the corpus from arXiv. It fetches every paper at its recorded version, at most one request per 3 seconds, and checks that the passages match the evaluated corpus byte for byte.

```
git clone https://github.com/Roh-Patel/plainsight.git
cd plainsight
cp .env.example .env                                  # then set ANTHROPIC_API_KEY
docker compose --profile setup run --rm setup         # one-off: about 3 hours on a GPU, resumable
docker compose up -d                                  # then open http://127.0.0.1:8000
```

- **Without a GPU:** add `-f docker-compose.yml -f docker-compose.cpu.yml` to each compose command. CPU models run in fp32, so scores can differ slightly from the evaluated system. Embedding the corpus during setup takes hours, and each question takes about 10 seconds to rerank.
- **API:** `POST /ask` with `{"question": "...", "level": "layperson"}` returns the answer, citations, glossary, go-deeper suggestions and the reranked top 10 ([`docs/SCHEMAS.md`](docs/SCHEMAS.md)).
- **Tests:** `pip install -r requirements.txt`, then `python -m pytest tests -q`. They build their own tiny inputs and need no data, GPU or keys. CI runs them on Ubuntu and Windows.

The training and evaluation pipeline runs as modules from the repository root (`python -m ingest.…`, `train.…`, `eval.…`). The order and commands are in [`docs/DECISIONS.md`](docs/DECISIONS.md) under "Pipeline commands". All Anthropic Batch API calls, for question generation and grading, cost $25.42 in total.

## Limitations

- **One person** wrote the benchmark questions, was the human reviewer and coded the failure cases. With 111 scored questions, confidence intervals are wide.
- **Label agreement is only moderate.** Kappa 0.604 narrowly passes the pre-set 0.60 floor. The reviewer graded higher than the LLM on 42 of 222 sample pairs and lower on 10, so unreviewed labels lean low.
- **Recall is pooled.** Every top 10 is fully judged, but only 68 to 82% of each top 20 is, so recall@20 counts unjudged passages as irrelevant.
- **Training questions are synthetic,** from one generator. In a hand check, about a quarter were only partly answered by their source passage. The generator refused some topics (aerosols, granular flows), which are under-represented.
- **The hard negatives are easy for the base reranker.** They were filtered using its own scores, so the fine-tuned reranker inherits that choice.
- **The benchmark shares topics and phrasings with the training data by design.** Before filtering, 22 of the 133 benchmark questions had a generated question at cosine 0.85 or more. Those 66 generated questions were removed, but closeness below that cut remains.
- **The corpus covers only papers with arXiv HTML.** Figures, tables and captions are dropped. Some paper-defined macros and unit spacing leak into the text.
- **Abstention misses neighbouring topics.** It rarely catches questions about galaxies, cosmology or black holes, so the answer prompt's instruction to say when the passages do not cover a question is the remaining guard.

## Repository

| Folder | Contents |
|---|---|
| `ingest/` | metadata, HTML fetcher and parser, chunker, indexes, cold-start rebuild |
| `retrieval/` | BM25, dense (Qdrant), reciprocal rank fusion, reranker |
| `train/` | synthetic questions, filters, hard negatives, embedder and reranker training |
| `eval/` | runs, pooling, LLM grading, human review, metrics, ablation, vocabulary-gap and failure analyses |
| `app/` | FastAPI app, answer prompt, abstention, HTMX page |
| `release/` | Hugging Face publishing and model and dataset cards |
| `results/` | result tables and charts |
| `analysis/` | one-off studies behind individual decisions |
| `docs/` | [`PLAN.md`](docs/PLAN.md) (design and tasks), [`DECISIONS.md`](docs/DECISIONS.md) (every decision, number and open question), [`SCHEMAS.md`](docs/SCHEMAS.md) (data formats) |

## License

Code: [MIT](LICENSE). Models: MIT, like their base models. Dataset: CC BY 4.0. The papers keep their own licences; no paper text is distributed.
