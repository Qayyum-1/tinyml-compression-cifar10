| Bits | Centroids per layer | Unique weights (all layers) | Codebook size (bytes) | Index storage (bytes) | Model size (MB) | Compression ratio (x) | Accuracy before recovery (%) | Accuracy (%) | Accuracy, mean ± std over seeds (%) | Top-1 agreement (%) | Output shape |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 16 | 64 | 34188 | 0.0347 | 15.76 | 23.43 | 63.98 | 63.47 ± 1.28 | 72.78 | 256x10 |
| 4 | 16 | 64 | 256 | 68376 | 0.0691 | 7.92 | 72.77 | 74.44 | 74.50 ± 0.64 | 93.37 | 256x10 |
| 8 | 256 | 711 | 4096 | 136752 | 0.1413 | 3.87 | 75.45 | 75.45 | 75.24 ± 0.88 | 99.20 | 256x10 |
