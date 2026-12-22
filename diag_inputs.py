"""Shows whether converting images to float on the GPU and on the CPU gives different bits,
and whether that difference explains the INT8 audit mismatch. Run from the project folder:
    python diag_inputs.py
It only reads the smoke results; it changes nothing."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyml.data import CIFAR10Data  # noqa: E402
from tinyml import fx_quant  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("This check needs the GPU.")

d = CIFAR10Data("data/cifar10", "cuda", smoke=True)
xu, y = d.x["test"], d.y["test"].cpu()
gpu_made = xu.float().div_(255.0).cpu()          # what the run used
cpu_made = xu.cpu().float().div_(255.0)          # what the audit used
lut = (torch.arange(256, dtype=torch.float32) / 255.0)
lut_gpu = lut.cuda()[xu.long()].cpu()            # the fix, on the GPU
lut_cpu = lut[xu.cpu().long()]                   # the fix, on the CPU
n = gpu_made.numel()
print(f"pixels that differ, GPU vs CPU division : {(gpu_made != cpu_made).sum().item():,} of {n:,}")
print(f"pixels that differ, with the lookup table: {(lut_gpu != lut_cpu).sum().item():,} of {n:,}")

fx_quant.set_backend()
for row in ["int8_fbgemm", "int8_qat"]:
    path = os.path.join("smoke_run", "results", "tinycnn", "s0", f"{row}.json")
    if not os.path.exists(path):
        print(f"{row}: no result file at {path}")
        continue
    r = json.load(open(path))
    m = fx_quant.load_torchscript(r["checkpoint"])
    out = []
    for x in (gpu_made, cpu_made):
        with torch.no_grad():
            c = sum((m(x[i:i + 128]).argmax(1) == y[i:i + 128]).sum().item() for i in range(0, len(y), 128))
        out.append(100.0 * c / len(y))
    print(f"{row}: reported {r['accuracy']:.2f}% | GPU-made images {out[0]:.2f}% | CPU-made images {out[1]:.2f}%")
