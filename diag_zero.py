"""Follow-up to diag_bn.py. Hypothesis: the dead BN channels (variance ~0) belong to conv filters
whose weights are all exactly 0. Uniform quantization keeps 0 exactly; a k-means codebook has no
exact-0 centroid, so k-means turns those filters slightly back on and BN blows the error up.
Test: k-means that keeps exact zeros at exactly 0 (everything else clustered as before).

Read-only: uses the saved FP32 checkpoint, VALIDATION images only, writes nothing.
    python diag_zero.py
"""
import argparse
import copy
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyml import experiments as E  # noqa: E402
from tinyml.configs import CONFIGS, SMOKE_OVERRIDES  # noqa: E402
from tinyml.kmeans import KMeansQuantizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--data", default="data/cifar10")
ap.add_argument("--out", default=".")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

cfg = dict(CONFIGS["resnet50"])
if args.smoke:
    cfg.update(SMOKE_OVERRIDES["resnet50"])
out = os.path.join(args.out, "smoke_run") if args.smoke else args.out
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ctx = E.Ctx("resnet50", cfg, args.data, out, args.device, smoke=args.smoke)
fp = ctx.fp32(0)
mods = dict(fp.named_modules())

# 1) which filters feed the dead BN channels, and are their weights exactly zero?
dead, all_zero = 0, 0
for name, bn in mods.items():
    if not isinstance(bn, nn.BatchNorm2d):
        continue
    conv_name = name.replace("downsample.1", "downsample.0").replace(".bn", ".conv").replace("bn1", "conv1") \
        if "downsample" in name else name.replace("bn", "conv")
    conv = mods.get(conv_name)
    for ch in torch.nonzero(bn.running_var < 1e-5).flatten().tolist():
        dead += 1
        if conv is not None and bool((conv.weight[ch] == 0).all()):
            all_zero += 1
zeros = sum(int((m.weight == 0).sum()) for m in fp.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
total = sum(m.weight.numel() for m in fp.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
print(f"dead BN channels: {dead}; of these, filters with ALL weights exactly 0: {all_zero}")
print(f"exactly-zero weights in the whole model: {zeros:,} of {total:,} ({100 * zeros / total:.3f}%)")

# 2) k-means that keeps exact zeros at 0, no recovery, no BN re-estimation
print("\nAll accuracies on the 5000 VALIDATION images, no recovery, no BN re-estimation.")
for b in (8, 4, 2):
    for variant in ("plain", "keep", "pin"):
        m = copy.deepcopy(fp).to(ctx.device)
        q = KMeansQuantizer(m, b, init="linear", mask_zeros=(variant == "keep"))
        if variant == "pin":  # centroid nearest 0 set to exactly 0; same clusters, same codebook size
            for book in q.books.values():
                c = book["centroids"].clone()
                c[c.abs().argmin()] = 0.0
                book["centroids"] = c
            q.apply(m, update_centroids=False)
        label = f"k-means {b}-bit, " + {"plain": "plain (as in the run)", "keep": "exact zeros kept at 0",
                                        "pin": "centroid nearest 0 pinned to 0"}[variant]
        print(f"{label:45s} {ctx.val_acc(m):6.2f}%")
