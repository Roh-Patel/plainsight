# failure-v1 (2026-12-12)

111 questions (D066); excluded: eval-0006, eval-0018, eval-0028, eval-0029, eval-0034, eval-0041, eval-0052, eval-0058, eval-0072, eval-0082, eval-0084, eval-0085, eval-0094, eval-0104, eval-0108, eval-0110, eval-0114, eval-0115, eval-0118, eval-0119, eval-0121, eval-0122.
Rules: D077. Descriptive only, no tests. 95% CIs: Wilson for rates, bootstrap (10,000, seed 0) for means; none below n = 5. Tags and styles are confounded (D077).

## Failure rate: no grade-2 passage in the top 10

| Group | bm25 | dense_base | hybrid_base | hybrid_base_rerank_base | hybrid_ft_embed | hybrid_ft_embed_rerank_ft | dense_ft |
|---|---|---|---|---|---|---|---|
| all | 45/111 (41%) [32%, 50%] | 25/111 (23%) [16%, 31%] | 27/111 (24%) [17%, 33%] | 24/111 (22%) [15%, 30%] | 25/111 (23%) [16%, 31%] | 11/111 (10%) [6%, 17%] | 33/111 (30%) [22%, 39%] |
| tag=numeric | 11/29 (38%) [23%, 56%] | 11/29 (38%) [23%, 56%] | 9/29 (31%) [17%, 49%] | 8/29 (28%) [15%, 46%] | 5/29 (17%) [8%, 35%] | 3/29 (10%) [4%, 26%] | 8/29 (28%) [15%, 46%] |
| tag=multi_paper | 9/27 (33%) [19%, 52%] | 4/27 (15%) [6%, 32%] | 4/27 (15%) [6%, 32%] | 4/27 (15%) [6%, 32%] | 6/27 (22%) [11%, 41%] | 4/27 (15%) [6%, 32%] | 9/27 (33%) [19%, 52%] |
| tag=acronym | 9/17 (53%) [31%, 74%] | 4/17 (24%) [10%, 47%] | 5/17 (29%) [13%, 53%] | 5/17 (29%) [13%, 53%] | 5/17 (29%) [13%, 53%] | 1/17 (6%) [1%, 27%] | 6/17 (35%) [17%, 59%] |
| tag=untagged | 16/38 (42%) [28%, 58%] | 6/38 (16%) [7%, 30%] | 9/38 (24%) [13%, 39%] | 7/38 (18%) [9%, 33%] | 9/38 (24%) [13%, 39%] | 3/38 (8%) [3%, 21%] | 10/38 (26%) [15%, 42%] |
| style=layperson | 17/39 (44%) [29%, 59%] | 6/39 (15%) [7%, 30%] | 9/39 (23%) [13%, 38%] | 7/39 (18%) [9%, 33%] | 9/39 (23%) [13%, 38%] | 3/39 (8%) [3%, 20%] | 10/39 (26%) [15%, 41%] |
| style=confused_undergrad | 18/43 (42%) [28%, 57%] | 15/43 (35%) [22%, 50%] | 14/43 (33%) [20%, 47%] | 13/43 (30%) [19%, 45%] | 9/43 (21%) [11%, 35%] | 6/43 (14%) [7%, 27%] | 11/43 (26%) [15%, 40%] |
| style=half_remembered_term | 10/29 (34%) [20%, 53%] | 4/29 (14%) [5%, 31%] | 4/29 (14%) [5%, 31%] | 4/29 (14%) [5%, 31%] | 7/29 (24%) [12%, 42%] | 2/29 (7%) [2%, 22%] | 12/29 (41%) [26%, 59%] |

## Regressions: system 6 nDCG@10 below system 4

| Group | Regressions | With a lost gold passage | Reordered only | Lost: absent from the 50 | Lost: ranked out |
|---|---|---|---|---|---|
| all | 40/111 (36%) [28%, 45%] | 30 | 10 | 46 | 28 |
| tag=numeric | 10/29 (34%) [20%, 53%] | 6 | 4 | 6 | 3 |
| tag=multi_paper | 11/27 (41%) [25%, 59%] | 8 | 3 | 6 | 9 |
| tag=acronym | 4/17 (24%) [10%, 47%] | 1 | 3 | 7 | 1 |
| tag=untagged | 15/38 (39%) [26%, 55%] | 15 | 0 | 27 | 15 |
| style=layperson | 15/39 (38%) [25%, 54%] | 15 | 0 | 27 | 15 |
| style=confused_undergrad | 15/43 (35%) [22%, 50%] | 9 | 6 | 9 | 5 |
| style=half_remembered_term | 10/29 (34%) [20%, 53%] | 6 | 4 | 10 | 8 |

## Where failures happen

First stage: no gold among the 50 reranked candidates. Reranker: gold among the 50 but not in the top 10.

| Group | System 4 first stage | System 4 reranker | System 6 first stage | System 6 reranker |
|---|---|---|---|---|
| all | 8 | 16 | 3 | 8 |
| tag=numeric | 4 | 4 | 0 | 3 |
| tag=multi_paper | 1 | 3 | 0 | 4 |
| tag=acronym | 1 | 4 | 1 | 0 |
| tag=untagged | 2 | 5 | 2 | 1 |
| style=layperson | 2 | 5 | 2 | 1 |
| style=confused_undergrad | 6 | 7 | 1 | 5 |
| style=half_remembered_term | 0 | 4 | 0 | 2 |

Failed by both systems: 6; only system 4: 18; only system 6: 5.

## Tokeniser loss (D020)

| Group | Tokens lost | Questions with a lost token | Questions with a split term |
|---|---|---|---|
| all | 6/1119 | 5/111 (5%) [2%, 10%] | 1/111 (1%) [0%, 5%] |
| tag=numeric | 3/291 | 2/29 (7%) [2%, 22%] | 1/29 (3%) [1%, 17%] |
| tag=multi_paper | 1/292 | 1/27 (4%) [1%, 18%] | 0/27 (0%) [0%, 12%] |
| tag=acronym | 1/156 | 1/17 (6%) [1%, 27%] | 0/17 (0%) [0%, 18%] |
| tag=untagged | 1/380 | 1/38 (3%) [0%, 13%] | 0/38 (0%) [0%, 9%] |

| Failure rate | bm25 | system 4 | system 6 |
|---|---|---|---|
| affected | 1/5 (20%) [4%, 62%] | 1/5 (20%) [4%, 62%] | 0/5 (0%) [0%, 43%] |
| unaffected | 44/106 (42%) [33%, 51%] | 23/106 (22%) [15%, 30%] | 11/106 (10%) [6%, 18%] |

## Gold papers reached in the top 10

| Group | Gold papers per question | System 4 share | System 6 share |
|---|---|---|---|
| all | 4.676 [3.937, 5.441] | 0.489 [0.426, 0.554] | 0.584 [0.527, 0.639] |
| tag=numeric | 3.103 [2.345, 3.931] | 0.451 [0.328, 0.580] | 0.647 [0.525, 0.761] |
| tag=multi_paper | 4.889 [3.370, 6.593] | 0.541 [0.412, 0.674] | 0.567 [0.441, 0.689] |
| tag=acronym | 3.647 [2.471, 5.000] | 0.481 [0.310, 0.650] | 0.639 [0.516, 0.752] |
| tag=untagged | 6.184 [4.737, 7.816] | 0.486 [0.375, 0.596] | 0.523 [0.438, 0.610] |

## Gold count crossed with lexical overlap (D068 tertiles)

| Grade-2 passages | Overlap | n | System 4 failures | System 6 failures | Headline gain |
|---|---|---|---|---|---|
| at most 3 | all | 57 | 23/57 (40%) [29%, 53%] | 9/57 (16%) [9%, 27%] | +0.075 [+0.034, +0.117] |
| at most 3 | low | 27 | 14/27 (52%) [34%, 69%] | 3/27 (11%) [4%, 28%] | +0.130 [+0.072, +0.195] |
| at most 3 | mid | 20 | 6/20 (30%) [15%, 52%] | 4/20 (20%) [8%, 42%] | +0.022 [-0.036, +0.081] |
| at most 3 | high | 10 | 3/10 (30%) [11%, 60%] | 2/10 (20%) [6%, 51%] | +0.032 [-0.068, +0.121] |
| more than 3 | all | 54 | 1/54 (2%) [0%, 10%] | 2/54 (4%) [1%, 13%] | +0.024 [-0.033, +0.078] |
| more than 3 | low | 10 | 0/10 (0%) [0%, 28%] | 0/10 (0%) [0%, 28%] | +0.084 [+0.017, +0.156] |
| more than 3 | mid | 17 | 1/17 (6%) [1%, 27%] | 1/17 (6%) [1%, 27%] | -0.001 [-0.148, +0.129] |
| more than 3 | high | 27 | 0/27 (0%) [0%, 12%] | 1/27 (4%) [1%, 18%] | +0.018 [-0.047, +0.081] |

## Refusal cluster (`aerosol|condensing[- ]particle|dust[- ]settling|granular[- ]flow|liposome`)

| Group | n | System 4 nDCG@10 | System 6 nDCG@10 | Headline gain |
|---|---|---|---|---|
| matched | 10 | 0.652 [0.534, 0.758] | 0.641 [0.480, 0.755] | -0.011 [-0.225, +0.140] |
| rest | 101 | 0.603 [0.564, 0.641] | 0.659 [0.627, 0.690] | +0.056 [+0.023, +0.090] |
