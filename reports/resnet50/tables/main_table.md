| Model | Accuracy (%) | Accuracy drop (pp) | Model size (MB) | Compression ratio (x) | Inference time CPU (ms) | Inference time GPU (ms) | Accuracy before recovery (%) | Seeds | Notes |
|---|---|---|---|---|---|---|---|---|---|
| Original ResNet-50 (FP32) | 97.65 | 0.00 | 94.3266 | 1.00 | 40.450 | 4.147 | - | 1 |  |
| Unstructured pruning 25% | 97.57 | 0.08 | 73.7856 | 1.28 | 42.277 | 3.962 | 97.53 | 1 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Unstructured pruning 50% | 97.48 ± 0.08 | 0.17 ± 0.08 | 50.3102 | 1.87 | 40.106 | 3.919 | 96.35 ± 0.00 | 3 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Unstructured pruning 75% | 97.06 | 0.59 | 26.8348 | 3.52 | 40.849 | 3.986 | 58.83 | 1 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Structured pruning 25% | 96.23 | 1.42 | 70.6264 | 1.34 | 35.424 | 3.767 | 11.33 | 1 | physically smaller dense model |
| Structured pruning 50% | 94.70 ± 0.06 | 2.95 ± 0.06 | 47.2437 | 2.00 | 28.001 | 3.394 | 10.00 ± 0.00 | 3 | physically smaller dense model |
| Structured pruning 75% | 89.71 | 7.94 | 23.7178 | 3.98 | 15.214 | 3.026 | 10.00 | 1 | physically smaller dense model |
| K-means quantization 2-bit | 86.74 | 10.91 | 6.2947 | 14.99 | 40.414 | 4.022 | 10.00 | 1 | weights decoded to FP32 for inference; size counts indices + codebooks |
| K-means quantization 4-bit | 97.17 ± 0.02 | 0.48 ± 0.02 | 12.1662 | 7.75 | 41.015 | 3.962 | 12.56 ± 0.02 | 3 | weights decoded to FP32 for inference; size counts indices + codebooks |
| K-means quantization 8-bit | 97.57 | 0.08 | 23.9557 | 3.94 | 41.129 | 3.987 | 10.03 | 1 | weights decoded to FP32 for inference; size counts indices + codebooks |
| Linear quantization INT8 (PTQ) | 97.28 | 0.37 | 23.6882 | 3.98 | 174.707 | - | - | 1 | simulated (quantize/dequantize around FP32 ops), same scales as the integer row; time includes that overhead |
| Linear quantization INT8 (integer arithmetic) | 97.27 | 0.38 | 23.6882 | 3.98 | 15.258 | - | - | 1 | PyTorch x86 INT8 kernels |
| INT8 quantization-aware training (extra) | 96.51 | 1.14 | 23.6882 | 3.98 | 14.668 | - | - | 1 | extra row: quantization-aware training, PyTorch INT8 kernels |
