---
license: mit
base_model: BAAI/bge-base-en-v1.5
library_name: sentence-transformers
pipeline_tag: sentence-similarity
language: en
tags:
  - retrieval
  - exoplanets
  - planetary-science
  - plainsight
---

# Plainsight embedder (emb-v1, checkpoint-810)

A fine-tune of [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) for retrieving passages from exoplanet and planetary-science papers (arXiv astro-ph.EP, 2024 onward) in answer to learner-style questions: a curious layperson, a confused undergraduate, or someone half-remembering a term.

It is the first-stage dense retriever of [Plainsight](https://github.com/Roh-Patel/plainsight), used together with BM25 (reciprocal rank fusion) and the [Plainsight reranker](RERANKER_REPO_URL).

## Usage

Queries take the bge query prefix; passages take none. Plainsight embeds passages as `paper title + section title + text`.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("EMBEDDER_REPO_ID")
prefix = "Represent this sentence for searching relevant passages: "
q = model.encode([prefix + "why do some planets orbit so close to their star?"], normalize_embeddings=True)
p = model.encode(["<title> <section> <passage text>"], normalize_embeddings=True)
print(q @ p.T)
```

## Training

- **Data:** 69,317 synthetic learner-style questions over 30,815 passages from 2,106 training-split papers (paper-level 70/10/20 split, seed 0). Claude Haiku 5.5 wrote three questions per passage, one per learner voice; form, duplicate and eval-overlap filters were applied. One hard negative per query where available (hybrid BM25 + base-dense ranks 10 to 50, training papers only, filtered with the base reranker).
- **Loss:** cached multiple-negatives ranking loss (scale 50), batch 256, learning rate 2e-5 with linear decay, 3 epochs (810 steps), fp16, seed 42, max sequence length 512.
- **Selection:** the checkpoint with the highest nDCG@10 on a dev set of synthetic questions over validation-split papers. The evaluation questions were never used for selection or tuning.
- **Published data:** the training questions, hard negatives and the evaluation benchmark are in [plainsight-queries](DATASET_REPO_URL) (question text and passage IDs, no passage text).

## Evaluation

Measured on a hand-written benchmark of learner questions (111 questions with at least one fully relevant passage), with relevance labels from an LLM grader checked by a human reviewer (Cohen's kappa 0.604). Index: 116,356 passages from 3,008 papers. nDCG@10 with 95% bootstrap confidence intervals:

| System | nDCG@10 |
|---|---|
| bge-base-en-v1.5 alone | 0.538 (0.497 to 0.579) |
| this model alone | 0.546 (0.510 to 0.581) |
| Base pipeline: BM25 + bge-base, bge-reranker-base | 0.607 (0.571 to 0.643) |
| Fine-tuned pipeline: BM25 + this model, Plainsight reranker | 0.657 (0.626 to 0.687) |

On its own this model shows no measurable gain over the base model (+0.008, CI -0.041 to +0.057). Most of the pipeline gain comes from the reranker. On questions that share few words with the relevant passage, this model gains +0.078 over the base model; on high-overlap questions it loses 0.051.

## Limitations

- Training questions are synthetic and come from one generator. On synthetic dev questions the gain is much larger than on real learner questions.
- The benchmark has a single question author and 111 scored questions, so confidence intervals are wide.
- Built for English exoplanet and planetary-science text; behaviour on other domains was not measured.
- Passage text is not distributed. Passage IDs resolve by rebuilding the corpus from arXiv with the Plainsight repository.
