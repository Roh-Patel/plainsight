---
license: cc-by-4.0
language: en
pretty_name: Plainsight queries
task_categories:
  - text-retrieval
tags:
  - retrieval
  - exoplanets
  - planetary-science
  - synthetic
  - plainsight
size_categories:
  - 10K<n<100K
configs:
  - config_name: queries
    default: true
    data_files:
      - split: train
        path: queries/train.jsonl
      - split: validation
        path: queries/validation.jsonl
  - config_name: hard_negatives
    data_files:
      - split: train
        path: hard_negatives/train.jsonl
  - config_name: benchmark_questions
    data_files:
      - split: test
        path: benchmark/questions.jsonl
  - config_name: benchmark_qrels
    data_files:
      - split: test
        path: benchmark/qrels.jsonl
---

# Plainsight queries

Learner-style questions about exoplanet and planetary-science papers (arXiv astro-ph.EP, 2024 onward), used to fine-tune and evaluate the retriever of [Plainsight](https://github.com/Roh-Patel/plainsight). It holds question text and passage IDs only. **No passage text is distributed**, because licences vary between papers. A passage ID such as `2401.01234::003::002` is the arXiv ID, the section number and the passage number within the section. To get the text, rebuild the corpus from arXiv with the Plainsight repository (`docker compose --profile setup run --rm setup`). The rebuild is checked byte for byte against the corpus used here.

Models trained on this data: [plainsight-embedder-v1](https://huggingface.co/Tentomushi/plainsight-embedder-v1) and [plainsight-reranker-v1](https://huggingface.co/Tentomushi/plainsight-reranker-v1).

## Configs

| Config | Split | Rows | What it is |
|---|---|---|---|
| `queries` | train | 73,767 | synthetic questions over 30,815 training-split passages (69,317 kept) |
| `queries` | validation | 6,996 | synthetic questions over validation-split passages (6,524 kept), the dev set for checkpoint selection |
| `hard_negatives` | train | 69,317 | one row per kept train question, 764,375 negatives in all |
| `benchmark_questions` | test | 133 | hand-written learner questions over 43 topics (111 kept) |
| `benchmark_qrels` | test | 4,770 | graded question-passage pairs |

Train, validation and test passages come from different papers (paper-level 70/10/20 split, seed 0).

### queries

```json
{"qid": "syn-000001", "source_passage_id": "...", "voice": "layperson", "query": "...", "kept": true, "drop_reason": null, "withheld": false}
```

- `voice`: `layperson`, `confused_undergrad` or `half_remembered_term`. Each passage got one question per voice.
- `kept`: whether the question passed the filters and was used for training (train) or selection (validation). Rows that failed are included, with `drop_reason` giving the first filter that fired: `banned_phrase`, `no_question_mark`, `length`, `compound_clause`, `deictic`, `shared_number`, `duplicate_text`, `eval_overlap` (train only; questions too close to a benchmark question).
- `withheld`: true if the question shared 10 or more consecutive words with its source passage. These questions have `query` set to null so no passage text is redistributed. That applies to 14 train rows (13 kept) and 3 validation rows.

### hard_negatives

```json
{"qid": "syn-000001", "pos_ce_score": 4.09, "negatives": [{"passage_id": "...", "baseline_rank": 18, "ce_score": -9.77}]}
```

Candidates ranked 10 to 50 by hybrid retrieval (BM25 plus bge-base-en-v1.5, reciprocal rank fusion), from training papers only, excluding the source passage's paper and the source passages of near-duplicate questions. Candidates that bge-reranker-base scored above -6 (`ce_score`, a logit) were removed as likely false negatives. 0 to 41 negatives per question.

### benchmark

```json
{"qid": "eval-0001", "question": "...", "topic": "transit method", "style": "layperson", "tags": ["acronym"], "kept": true}
{"qid": "eval-0001", "passage_id": "...", "grade": 2}
```

- Questions were written from memory before any passage or system output was seen, and frozen. `tags` (`acronym`, `numeric`, `multi_paper`) were set at write time.
- Qrels cover the pooled top 10 of seven retrieval systems per question. Grades: 0 does not address the question, 1 partially answers it or gives needed background, 2 answers it. Claude Sonnet 5.5 graded every pair twice with two prompt wordings, and a human reviewer graded blind every pair where the two disagreed plus a random sample of 250.
- `kept` is false for the 22 questions with no grade-2 passage. Plainsight's reported results score the 111 kept questions with nDCG@10.

## How it was made

- Claude Haiku 5.5 (Message Batches API) wrote three questions per passage from passage text. Passages were sampled from the training split (at least 100 tokens, at most 15 per paper), 30,815 passages from 2,106 papers.
- Filters: form rules (banned phrases, missing question mark, length, two-part questions, references to "this paper", numbers copied from the source), exact duplicates, and closeness to the benchmark (dense cosine 0.85 or more to any benchmark question). No question was dropped for being hard to retrieve.

## Limitations

- Synthetic questions come from one generator. In a hand check of 132 questions, 75.8% were fully answered by their source passage, so about a quarter are only partly answered by it.
- The generator refused 36 passages. Refusals clustered on aerosol, dust-settling, granular-flow and similar topics, which are under-represented.
- The hard negatives were filtered with the base reranker's own scores, so they are easier than true hard negatives, and a reranker trained on them inherits that choice.
- The benchmark has one question author, who was also the human reviewer. Agreement between the reviewer and the LLM grades on the random sample is Cohen's kappa 0.604. The reviewer graded higher than the LLM on 42 of 222 sample pairs and lower on 10, so unreviewed grades lean low.
- Passage IDs need the rebuilt corpus to be useful.

## Licence

CC BY 4.0 for the questions, labels and IDs. The papers themselves keep their own licences and are not included.
