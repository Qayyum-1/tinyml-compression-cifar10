"""Why do k-means and structured pruning drop ResNet-50 to ~10% BEFORE recovery?
Hypothesis: BatchNorm keeps the statistics of the original weights. Quantizing / pruning shifts
each channel's output a little, and BN divides that shift by a tiny stored spread, so the error
explodes. Test: re-measure only the BN statistics on 2000 training images (no gradients,
no training) and see if accuracy comes back.

Read-only: uses the saved FP32 checkpoint, scores on VALIDATION images only, writes nothing.
    python diag_bn.py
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
from tinyml.metrics import count_params, prunable_layers  # noqa: E402
from tinyml.pruning import resnet_structured  # noqa: E402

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
dev = ctx.device


def val(m):
    return ctx.val_acc(m.to(dev).eval())


@torch.no_grad()
def bn_reestimate(m, n_images=2000):
    """Recompute every BN running mean/variance from scratch on training images. No weights change."""
    m = m.to(dev)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # exact average over all batches seen
    m.train()
    seen = 0
    for x, _ in ctx.loader("train"):  # train split, no augmentation, fixed order
        m(ctx.prep_gpu(x) if dev.type == "cuda" else ctx.prep_cpu(x))
        seen += x.shape[0]
        if seen >= n_images:
            break
    return m.eval()


@torch.no_grad()
def uniform8(m, per_channel):
    for _, layer in prunable_layers(m):
        w = layer.weight
        if per_channel:
            s = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp(min=1e-12) / 127
            layer.weight.copy_(torch.round(w / s).clamp(-127, 127) * s)
        else:
            s = (w.max() - w.min()).clamp(min=1e-12) / 255
            z = torch.round(-w.min() / s)
            layer.weight.copy_((torch.clamp(torch.round(w / s) + z, 0, 255) - z) * s)
    return m


fp = ctx.fp32(0)
vars_ = torch.cat([m.running_var.flatten() for m in fp.modules() if isinstance(m, nn.BatchNorm2d)])
print(f"BN channels: {vars_.numel()}, with stored variance < 1e-3: {(vars_ < 1e-3).sum().item()}, "
      f"< 1e-5: {(vars_ < 1e-5).sum().item()}, smallest {vars_.min().item():.2e}")
print("All accuracies below are on the 5000 VALIDATION images.\n")
print(f"{'FP32 baseline':45s} {val(copy.deepcopy(fp)):6.2f}%")

for name, make in [("k-means 8-bit (ours, per layer)", lambda m: (KMeansQuantizer(m, 8), m)[1]),
                   ("k-means 4-bit (ours, per layer)", lambda m: (KMeansQuantizer(m, 4), m)[1]),
                   ("uniform 8-bit per-tensor (no BN folding)", lambda m: uniform8(m, False)),
                   ("uniform 8-bit per-channel (no BN folding)", lambda m: uniform8(m, True))]:
    m = make(copy.deepcopy(fp).to(dev))
    a = val(m)
    b = val(bn_reestimate(m))
    print(f"{name:45s} {a:6.2f}%  -> after BN re-estimation only: {b:6.2f}%")

m, ratio = resnet_structured(copy.deepcopy(fp), 0.25, count_params(fp), ctx.prep_cpu(ctx.example), "l1", 0,
                             log=lambda *a, **k: None)
a = val(m)
b = val(bn_reestimate(m))
print(f"{'structured pruning 25% (L1)':45s} {a:6.2f}%  -> after BN re-estimation only: {b:6.2f}%")
