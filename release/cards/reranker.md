---
license: mit
base_model: BAAI/bge-reranker-base
library_name: transformers
pipeline_tag: text-classification
language: en
tags:
  - reranker
  - cross-encoder
  - exoplanets
  - planetary-science
  - plainsight
---

# Plainsight reranker (rr-v1, epoch-1)

A fine-tune of [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), a cross-encoder that scores how well a passage from an exoplanet or planetary-science paper (arXiv astro-ph.EP, 2024 onward) answers a learner-style question.

It is the second stage of [Plainsight](https://github.com/Roh-Patel/plainsight): it reranks the top 50 passages from the hybrid retriever (BM25 + the [Plainsight embedder](EMBEDDER_REPO_URL)). The app also uses its top score to abstain: below a logit of 4.957 it answers "not covered".

## Usage

The input is (question, passage text), with no title or section prefix, max length 512, passage truncated first. The output is one raw logit; higher is more relevant.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("RERANKER_REPO_ID")
model = AutoModelForSequenceClassification.from_pretrained("RERANKER_REPO_ID").eval()
enc = tok(["why do some planets orbit so close to their star?"], ["<passage text>"],
          truncation="only_second", max_length=512, padding=True, return_tensors="pt")
with torch.inference_mode():
    print(model(**enc).logits[:, 0])
```

## Training

- **Data:** the same 69,317 synthetic learner-style questions over 30,815 training-split passages as the embedder (Claude Haiku 5.5, three learner voices). Each training group is the source passage plus up to 7 negatives drawn each epoch from that question's hard negatives (hybrid ranks 10 to 50, training papers only, base-reranker logit at most -6). 7% of questions have no negative and contribute no gradient.
- **Loss:** softmax cross-entropy over each group, positive first. AdamW, learning rate 2e-5, weight decay 0.01, 5% warmup then linear decay, 8 groups per step, fp16 autocast, 3 epochs.
- **Selection:** the epoch with the highest nDCG@10 on a dev set of synthetic questions over validation-split papers was epoch 1 (of 3). The evaluation questions were never used for selection or tuning.
- **Published data:** the training questions, hard negatives and the evaluation benchmark are in [plainsight-queries](DATASET_REPO_URL) (question text and passage IDs, no passage text).

## Evaluation

Measured on a hand-written benchmark of learner questions (111 questions with at least one fully relevant passage), with relevance labels from an LLM grader checked by a human reviewer (Cohen's kappa 0.604). nDCG@10 with 95% bootstrap confidence intervals:

| System | nDCG@10 |
|---|---|
| BM25 + Plainsight embedder, no reranker | 0.585 (0.554 to 0.616) |
| + this reranker | 0.657 (0.626 to 0.687) |
| Base pipeline with bge-reranker-base | 0.607 (0.571 to 0.643) |

Adding this reranker gains +0.072 (CI +0.040 to +0.105). The full fine-tuned pipeline beats the base pipeline by +0.050 (CI +0.014 to +0.085, Holm-corrected p 0.024), with the largest gain on questions that share few words with the relevant passage (+0.118 against +0.021 on high-overlap questions).

## Limitations

- The hard negatives were selected using the base reranker's own low scores, so they are easier than true hard negatives.
- Training questions are synthetic and come from one generator; the dev set shares that generator and overstates fit.
- The benchmark has a single question author and 111 scored questions.
- The logit saturates near 10.9, so questions about astronomy outside planetary science often score like in-scope ones (the abstention threshold catches 4 of 30 such questions).
- Passage text is not distributed. Passage IDs resolve by rebuilding the corpus from arXiv with the Plainsight repository.
