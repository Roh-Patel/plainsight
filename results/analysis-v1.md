# analysis-v1 (2026-12-07)

111 questions (D066); excluded: eval-0006, eval-0018, eval-0028, eval-0029, eval-0034, eval-0041, eval-0052, eval-0058, eval-0072, eval-0082, eval-0084, eval-0085, eval-0094, eval-0104, eval-0108, eval-0110, eval-0114, eval-0115, eval-0118, eval-0119, eval-0121, eval-0122.
Means with 95% percentile bootstrap CIs (10,000, seed 0). Rules: D068.

## Vocabulary gap: lexical-overlap tertiles

Overlap = share of question stems (BM25 tokeniser) found in the best-matching grade-2 passage.

| Bucket | n | Overlap range | Mean grade-2 count | Styles (lay/undergrad/half) | Tags (num/multi/acr/none) |
|---|---|---|---|---|---|
| low | 37 | 0.273 to 0.600 | 3.2 | 15/15/7 | 9/5/9/14 |
| mid | 37 | 0.600 to 0.727 | 4.8 | 10/12/15 | 8/12/7/10 |
| high | 37 | 0.727 to 0.909 | 7.5 | 14/16/7 | 12/10/1/14 |

Spearman of overlap with grade-2 count: +0.467.

| System | low | mid | high |
|---|---|---|---|
| bm25 | 0.297 [0.242, 0.353] | 0.463 [0.396, 0.530] | 0.567 [0.514, 0.621] |
| dense_base | 0.490 [0.419, 0.559] | 0.543 [0.468, 0.614] | 0.582 [0.510, 0.650] |
| hybrid_base | 0.481 [0.410, 0.548] | 0.569 [0.508, 0.626] | 0.614 [0.558, 0.668] |
| hybrid_base_rerank_base | 0.507 [0.445, 0.569] | 0.656 [0.595, 0.713] | 0.659 [0.601, 0.714] |
| hybrid_ft_embed | 0.514 [0.468, 0.558] | 0.603 [0.538, 0.663] | 0.638 [0.591, 0.684] |
| hybrid_ft_embed_rerank_ft | 0.625 [0.579, 0.671] | 0.667 [0.610, 0.717] | 0.680 [0.618, 0.739] |
| dense_ft | 0.568 [0.502, 0.631] | 0.540 [0.479, 0.593] | 0.531 [0.468, 0.593] |

| Comparison | low | mid | high |
|---|---|---|---|
| bm25 -> dense_base | +0.193 [+0.114, +0.272] | +0.080 [-0.000, +0.161] | +0.014 [-0.064, +0.094] |
| dense_base -> hybrid_base | -0.009 [-0.064, +0.049] | +0.026 [-0.022, +0.076] | +0.032 [-0.011, +0.076] |
| hybrid_base -> hybrid_base_rerank_base | +0.026 [-0.029, +0.083] | +0.086 [+0.018, +0.157] | +0.045 [-0.007, +0.098] |
| hybrid_base_rerank_base -> hybrid_ft_embed | +0.006 [-0.049, +0.060] | -0.053 [-0.141, +0.031] | -0.020 [-0.089, +0.048] |
| hybrid_ft_embed -> hybrid_ft_embed_rerank_ft | +0.111 [+0.069, +0.156] | +0.064 [+0.007, +0.122] | +0.042 [-0.016, +0.100] |
| dense_base -> dense_ft | +0.078 [-0.008, +0.163] | -0.003 [-0.083, +0.077] | -0.051 [-0.130, +0.036] |
| hybrid_base_rerank_base -> hybrid_ft_embed_rerank_ft | +0.118 [+0.070, +0.169] | +0.011 [-0.067, +0.080] | +0.021 [-0.032, +0.074] |

### Pre-declared test: gain in low minus gain in high (D068)

Two-sided permutation test over the 74 low and high questions (10,000, seed 0), Holm over two, alpha 0.05.

| Contrast | Gain low | Gain high | Low - high | p | p (Holm) | Reject | Spearman (gain, overlap), n = 111 |
|---|---|---|---|---|---|---|---|
| headline: hybrid_base_rerank_base -> hybrid_ft_embed_rerank_ft | +0.118 | +0.021 | +0.096 | 0.0122 | 0.0244 | yes | -0.259 |
| embedder: dense_base -> dense_ft | +0.078 | -0.051 | +0.129 | 0.0473 | 0.0473 | yes | -0.271 |

## Held-out (test-paper) vs train-paper gold (D034)

50 questions have grade-2 passages in both test and train papers; 54 have any in test papers. Restricted recall: share of that split's grade-2 passages in the top k. Descriptive.

| System | test gold r@10 | train gold r@10 | test - train | test gold r@10 (n = 54) |
|---|---|---|---|---|
| bm25 | 0.239 [0.143, 0.342] | 0.252 [0.170, 0.344] | -0.014 [-0.146, +0.119] | 0.240 [0.146, 0.340] |
| dense_base | 0.345 [0.235, 0.459] | 0.385 [0.306, 0.467] | -0.040 [-0.197, +0.115] | 0.369 [0.260, 0.484] |
| hybrid_base | 0.384 [0.269, 0.498] | 0.410 [0.331, 0.491] | -0.026 [-0.147, +0.098] | 0.411 [0.295, 0.527] |
| hybrid_base_rerank_base | 0.434 [0.313, 0.551] | 0.533 [0.448, 0.617] | -0.099 [-0.234, +0.036] | 0.445 [0.330, 0.562] |
| hybrid_ft_embed | 0.349 [0.242, 0.457] | 0.367 [0.294, 0.447] | -0.019 [-0.156, +0.114] | 0.391 [0.284, 0.499] |
| hybrid_ft_embed_rerank_ft | 0.444 [0.333, 0.554] | 0.511 [0.430, 0.594] | -0.067 [-0.213, +0.071] | 0.467 [0.358, 0.575] |
| dense_ft | 0.431 [0.319, 0.546] | 0.282 [0.210, 0.360] | +0.149 [+0.018, +0.275] | 0.418 [0.311, 0.532] |

| System | test gold r@20 | train gold r@20 | test - train | test gold r@20 (n = 54) |
|---|---|---|---|---|
| bm25 | 0.364 [0.250, 0.480] | 0.351 [0.262, 0.445] | +0.013 [-0.121, +0.151] | 0.374 [0.262, 0.486] |
| dense_base | 0.476 [0.356, 0.597] | 0.532 [0.448, 0.616] | -0.056 [-0.206, +0.095] | 0.509 [0.390, 0.627] |
| hybrid_base | 0.494 [0.377, 0.606] | 0.564 [0.487, 0.640] | -0.070 [-0.191, +0.051] | 0.532 [0.421, 0.644] |
| hybrid_base_rerank_base | 0.580 [0.463, 0.690] | 0.686 [0.608, 0.760] | -0.107 [-0.222, +0.006] | 0.605 [0.493, 0.710] |
| hybrid_ft_embed | 0.539 [0.418, 0.655] | 0.520 [0.442, 0.598] | +0.020 [-0.134, +0.170] | 0.573 [0.456, 0.686] |
| hybrid_ft_embed_rerank_ft | 0.672 [0.562, 0.775] | 0.683 [0.604, 0.763] | -0.011 [-0.150, +0.121] | 0.678 [0.573, 0.778] |
| dense_ft | 0.602 [0.482, 0.713] | 0.427 [0.335, 0.523] | +0.175 [+0.025, +0.316] | 0.576 [0.460, 0.688] |

| Contrast | k | Gain on test gold | Gain on train gold | Test - train |
|---|---|---|---|---|
| headline: hybrid_base_rerank_base -> hybrid_ft_embed_rerank_ft | 10 | +0.010 [-0.147, +0.165] | -0.022 [-0.141, +0.101] | +0.032 [-0.169, +0.227] |
| headline: hybrid_base_rerank_base -> hybrid_ft_embed_rerank_ft | 20 | +0.093 [-0.077, +0.258] | -0.003 [-0.105, +0.104] | +0.096 [-0.101, +0.289] |
| embedder: dense_base -> dense_ft | 10 | +0.086 [-0.077, +0.254] | -0.103 [-0.212, +0.010] | +0.189 [-0.016, +0.386] |
| embedder: dense_base -> dense_ft | 20 | +0.126 [-0.056, +0.305] | -0.105 [-0.237, +0.033] | +0.231 [-0.010, +0.460] |

## Exposure (D047): synthetic query at max_sim >= 0.85

| | exposed (n = 20) | not exposed (n = 91) |
|---|---|---|
| bm25 | 0.345 [0.261, 0.427] | 0.464 [0.420, 0.508] |
| dense_base | 0.447 [0.358, 0.532] | 0.559 [0.511, 0.603] |
| hybrid_base | 0.480 [0.398, 0.559] | 0.571 [0.528, 0.611] |
| hybrid_base_rerank_base | 0.532 [0.448, 0.614] | 0.624 [0.583, 0.663] |
| hybrid_ft_embed | 0.535 [0.461, 0.606] | 0.596 [0.561, 0.631] |
| hybrid_ft_embed_rerank_ft | 0.583 [0.491, 0.661] | 0.674 [0.642, 0.706] |
| dense_ft | 0.520 [0.420, 0.610] | 0.552 [0.513, 0.591] |
| bm25 -> dense_base | +0.102 [-0.021, +0.230] | +0.095 [+0.044, +0.146] |
| dense_base -> hybrid_base | +0.033 [-0.043, +0.117] | +0.013 [-0.018, +0.043] |
| hybrid_base -> hybrid_base_rerank_base | +0.052 [-0.023, +0.131] | +0.053 [+0.015, +0.093] |
| hybrid_base_rerank_base -> hybrid_ft_embed | +0.004 [-0.112, +0.101] | -0.028 [-0.072, +0.016] |
| hybrid_ft_embed -> hybrid_ft_embed_rerank_ft | +0.048 [-0.004, +0.105] | +0.078 [+0.041, +0.115] |
| dense_base -> dense_ft | +0.073 [-0.025, +0.169] | -0.006 [-0.061, +0.050] |
| hybrid_base_rerank_base -> hybrid_ft_embed_rerank_ft | +0.051 [-0.076, +0.152] | +0.050 [+0.015, +0.085] |

## Refusal cluster (`aerosol|particle|granular`)

31 of 111 questions match in their text or a grade-2 passage: eval-0037, eval-0049, eval-0057, eval-0059, eval-0060, eval-0061, eval-0062, eval-0063, eval-0065, eval-0067, eval-0068, eval-0075, eval-0076, eval-0077, eval-0079, eval-0080, eval-0083, eval-0086, eval-0087, eval-0088, eval-0099, eval-0100, eval-0101, eval-0106, eval-0116, eval-0124, eval-0125, eval-0128, eval-0129, eval-0130, eval-0132. Count only; analysis at T30.

Charts: `results/charts/`.
