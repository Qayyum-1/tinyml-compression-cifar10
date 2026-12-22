| Model | Accuracy (%) | Accuracy drop (pp) | Model size (MB) | Compression ratio (x) | Inference time CPU (ms) | Inference time GPU (ms) | Accuracy before recovery (%) | Seeds | Notes |
|---|---|---|---|---|---|---|---|---|---|
| Original TinyCNN (FP32) | 75.20 ± 0.77 | 0.00 ± 0.00 | 0.5475 | 1.00 | 0.143 | 0.197 | - | 3 |  |
| Unstructured pruning 25% | 75.57 ± 0.54 | -0.36 ± 0.27 | 0.4278 | 1.28 | 0.133 | 0.198 | 75.23 ± 0.77 | 3 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Unstructured pruning 50% | 75.58 ± 0.73 | -0.38 ± 0.10 | 0.2911 | 1.88 | 0.146 | 0.199 | 74.74 ± 0.76 | 3 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Unstructured pruning 75% | 75.08 ± 0.69 | 0.12 ± 0.09 | 0.1543 | 3.55 | 0.133 | 0.190 | 70.39 ± 1.45 | 3 | zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask |
| Structured pruning 25% | 75.28 ± 0.63 | -0.08 ± 0.16 | 0.4125 | 1.33 | 0.123 | 0.196 | 70.47 ± 1.17 | 3 | physically smaller dense model |
| Structured pruning 50% | 73.80 ± 0.67 | 1.40 ± 0.13 | 0.2774 | 1.97 | 0.115 | 0.189 | 54.66 ± 6.14 | 3 | physically smaller dense model |
| Structured pruning 75% | 70.24 ± 0.77 | 4.96 ± 0.45 | 0.1381 | 3.96 | 0.100 | 0.188 | 28.96 ± 4.27 | 3 | physically smaller dense model |
| K-means quantization 2-bit | 63.47 ± 1.28 | 11.73 ± 0.54 | 0.0347 | 15.76 | 0.133 | 0.214 | 30.61 ± 12.38 | 3 | weights decoded to FP32 for inference; size counts indices + codebooks |
| K-means quantization 4-bit | 74.50 ± 0.64 | 0.70 ± 0.24 | 0.0691 | 7.92 | 0.136 | 0.200 | 70.26 ± 4.55 | 3 | weights decoded to FP32 for inference; size counts indices + codebooks |
| K-means quantization 8-bit | 75.24 ± 0.88 | -0.03 ± 0.11 | 0.1413 | 3.87 | 0.128 | 0.192 | 75.24 ± 0.88 | 3 | weights decoded to FP32 for inference; size counts indices + codebooks |
| Linear quantization INT8 (PTQ) | 75.13 ± 0.83 | 0.08 ± 0.07 | 0.1378 | 3.97 | 0.356 | - | - | 3 | float simulation with exactly the integer row's scales and zero points; not a deployable model |
| Linear quantization INT8 (integer arithmetic) - own engine | 75.13 ± 0.83 | 0.08 ± 0.07 | 0.1378 | 3.97 | 1.380 | - | - | 3 | our integer engine in plain PyTorch (not speed-optimised); PyTorch INT8 kernels: see int8_fbgemm |
| INT8 quantization-aware training (extra) | 75.08 ± 0.66 | 0.12 ± 0.14 | 0.1378 | 3.97 | 0.093 | - | - | 3 | extra row: quantization-aware training, PyTorch INT8 kernels |
