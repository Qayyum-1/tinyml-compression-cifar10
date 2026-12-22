| Row | Seeds | Accuracies (%) | Mean ± std (%) |
|---|---|---|---|
| Original (FP32) | 0,1,2 | 75.37, 74.36, 75.88 | 75.20 ± 0.77 |
| Linear quantization INT8 (integer arithmetic) | 0,1,2 | 75.35, 74.21, 75.82 | 75.13 ± 0.83 |
| Linear quantization INT8 (PTQ) | 0,1,2 | 75.35, 74.21, 75.82 | 75.13 ± 0.83 |
| INT8 quantization-aware training (extra) | 0,1,2 | 75.31, 74.34, 75.60 | 75.08 ± 0.66 |
| K-means quantization 2-bit | 0,1,2 | 63.98, 62.01, 64.42 | 63.47 ± 1.28 |
| K-means quantization 4-bit | 0,1,2 | 74.44, 73.90, 75.17 | 74.50 ± 0.64 |
| K-means quantization 8-bit | 0,1,2 | 75.45, 74.27, 75.99 | 75.24 ± 0.88 |
| Structured pruning 25% | 0,1,2 | 75.49, 74.57, 75.78 | 75.28 ± 0.63 |
| Structured pruning 50% | 0,1,2 | 73.86, 73.10, 74.44 | 73.80 ± 0.67 |
| Structured pruning 75% | 0,1,2 | 70.86, 69.38, 70.48 | 70.24 ± 0.77 |
| Unstructured pruning 25% | 0,1,2 | 75.81, 74.95, 75.94 | 75.57 ± 0.54 |
| Unstructured pruning 50% | 0,1,2 | 75.83, 74.76, 76.15 | 75.58 ± 0.73 |
| Unstructured pruning 75% | 0,1,2 | 75.26, 74.32, 75.66 | 75.08 ± 0.69 |
