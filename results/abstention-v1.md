# abstention-v1 (D072, 2026-12-10)

Threshold (top reranker logit): **4.9570**

## Val queries wrongly abstained

- all: 326/6524 (5.0%, 95% CI 4.5% to 5.6%)
- confused_undergrad: 17/2150 (0.8%, 95% CI 0.5% to 1.3%)
- half_remembered_term: 202/2140 (9.4%, 95% CI 8.3% to 10.8%)
- layperson: 107/2234 (4.8%, 95% CI 4.0% to 5.8%)

## Off-topic questions abstained

- all: 28/60 (46.7%, 95% CI 34.6% to 59.1%)
- unrelated: 24/30 (80.0%, 95% CI 62.7% to 90.5%)
- adjacent: 4/30 (13.3%, 95% CI 5.3% to 29.7%)

## AUROC, val vs off-topic

- all: 0.762
- unrelated: 0.942
- adjacent: 0.582

## Top-score quantiles

| set | q00 | q05 | q25 | q50 | q75 | q95 | q100 |
|---|---|---|---|---|---|---|---|
| val | -0.18 | 4.96 | 8.23 | 10.20 | 10.84 | 10.88 | 10.88 |
| offtopic_unrelated | -3.62 | -1.83 | 0.83 | 1.97 | 4.06 | 8.82 | 10.24 |
| offtopic_adjacent | 1.58 | 2.96 | 5.71 | 9.73 | 10.81 | 10.86 | 10.87 |
