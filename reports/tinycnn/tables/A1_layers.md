| Layer | Output shape | Parameters |
|---|---|---|
| Conv2d(3, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)) | 1x16x32x32 | 448 |
| ReLU() | 1x16x32x32 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 1x16x16x16 | 0 |
| Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)) | 1x32x16x16 | 4640 |
| ReLU() | 1x32x16x16 | 0 |
| MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False) | 1x32x8x8 | 0 |
| Flatten(start_dim=1, end_dim=-1) | 1x2048 | 0 |
| Linear(in_features=2048, out_features=64, bias=True) | 1x64 | 131136 |
| ReLU() | 1x64 | 0 |
| Linear(in_features=64, out_features=10, bias=True) | 1x10 | 650 |
