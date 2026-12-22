| Metric | Value |
|---|---|
| Test accuracy (%) | 75.35 |
| Top-1 agreement with FP32 (%) | 99.08 |
| Logit MSE vs FP32 | 4.761e-03 |
| Max abs logit error | 1.6262 |
| SQNR (dB) | 34.10 |
| Cosine similarity | 0.999811 |
| Integer vs float simulation, max difference (LSB) | 0.0 |
| Integer vs float simulation, exactly equal (%) | 100.00 |
| Accumulator type | int32 |
| PyTorch fbgemm INT8 accuracy (%) | 75.07 |
| Our integer re-execution vs fbgemm, top-1 agreement (%) | 99.80 |
| SQNR after conv1 (dB) | 39.75 |
| SQNR after conv2 (dB) | 33.61 |
| SQNR after fc1 (dB) | 35.05 |
| SQNR after fc2 (dB) | 34.13 |
