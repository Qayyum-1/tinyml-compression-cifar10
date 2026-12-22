| Method | Target (%) | Actual weight sparsity (%) | Actual parameter sparsity (%) | Non-zero parameters | Size (MB) | Accuracy before recovery (%) | Accuracy (%) | Accuracy, mean ± std over seeds (%) | Top-1 agreement with FP32 (%) | Output shape | Schedule | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unstructured | 25 | 25.00 | 24.98 | 102686 | 0.4278 | 75.55 | 75.81 | 75.57 ± 0.54 | 92.72 | 256x10 | oneshot | size = non-zeros + 1-bit mask |
| unstructured | 50 | 50.00 | 49.96 | 68498 | 0.2911 | 75.08 | 75.83 | 75.58 ± 0.73 | 93.14 | 256x10 | oneshot | size = non-zeros + 1-bit mask |
| unstructured | 75 | 75.00 | 74.93 | 34310 | 0.1543 | 71.04 | 75.26 | 75.08 ± 0.69 | 91.88 | 256x10 | oneshot | size = non-zeros + 1-bit mask |
| structured | 25 | 24.67 | 24.66 | 103123 | 0.4125 | 70.29 | 75.49 | 75.28 ± 0.63 | 90.54 | 256x10 | oneshot | widths [14, 28, 55], rebuild max diff 3.8e-06 |
| structured | 50 | 49.35 | 49.33 | 69353 | 0.2774 | 52.13 | 73.86 | 73.80 ± 0.67 | 86.82 | 256x10 | oneshot | widths [11, 23, 45], rebuild max diff 4.8e-06 |
| structured | 75 | 74.80 | 74.78 | 34522 | 0.1381 | 31.75 | 70.86 | 70.24 ± 0.77 | 81.25 | 256x10 | oneshot | widths [8, 16, 32], rebuild max diff 5.1e-06 |
