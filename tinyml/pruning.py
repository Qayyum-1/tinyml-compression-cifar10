"""Pruning: global/layer-wise magnitude (unstructured) and L1/random filter pruning (structured)."""
import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from .metrics import count_params_effective, prunable_layers
from .models import TinyCNN, tinycnn_widths


# ------------------------------------------------------------------ unstructured
def unstructured_prune(model, sparsity, scope="global"):
    """Zero the smallest-magnitude conv/linear weights until `sparsity` of them are zero.

    Masks are attached with torch.nn.utils.prune, so they stay applied during recovery training
    (the forward pass multiplies by the mask; pruned weights cannot grow back).
    Already-zero weights have magnitude 0, so they are always kept pruned when this is called
    again with a higher sparsity (iterative pruning).
    """
    params = [(m, "weight") for _, m in prunable_layers(model)]
    if scope == "global":
        prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=float(sparsity))
    elif scope == "layerwise":
        for m, n in params:
            prune.l1_unstructured(m, n, amount=float(sparsity))
    else:
        raise ValueError(scope)
    return model


def finalize_pruning(model):
    """Make masks permanent (weight = weight_orig * mask) and remove the re-parametrisation."""
    for _, m in prunable_layers(model):
        if prune.is_pruned(m):
            prune.remove(m, "weight")
    return model


def iterative_schedule(target, rounds):
    """Sparsity after each round so the remaining fraction shrinks geometrically."""
    keep = 1.0 - target
    return [1.0 - keep ** ((i + 1) / rounds) for i in range(rounds)]


# ------------------------------------------------------------------ structured: TinyCNN
def tinycnn_widths_for_sparsity(target, base=(16, 32, 64), num_classes=10):
    """Uniform keep ratio r on (conv1, conv2, fc1); bisection so parameter sparsity ~= target."""
    def params(c1, c2, h):
        return (3 * 9 * c1 + c1) + (c1 * 9 * c2 + c2) + (c2 * 64 * h + h) + (h * num_classes + num_classes)
    p0 = params(*base)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        r = (lo + hi) / 2
        w = tuple(max(1, round(b * r)) for b in base)
        if 1 - params(*w) / p0 > target:
            lo = r
        else:
            hi = r
    candidates = {tuple(max(1, round(b * r)) for b in base) for r in (lo, hi)}
    return min(candidates, key=lambda w: abs(1 - params(*w) / p0 - target))


@torch.no_grad()
def tinycnn_structured(model, widths, criterion="l1", seed=0):
    """Keep the `widths` = (c1, c2, hidden) most important filters/neurons and rebuild a narrower
    TinyCNN with the same layers in the same order. criterion: 'l1' (Li et al. 2017) or 'random'."""
    conv1, conv2 = model.features[0], model.features[3]
    fc1, fc2 = model.classifier[0], model.classifier[2]
    g = torch.Generator().manual_seed(seed)

    def pick(scores, k):
        if criterion == "l1":
            idx = scores.topk(k).indices
        elif criterion == "random":
            idx = torch.randperm(scores.numel(), generator=g)[:k]
        else:
            raise ValueError(criterion)
        return idx.sort().values

    k1, k2, kh = widths
    i1 = pick(conv1.weight.abs().sum((1, 2, 3)).cpu(), k1)
    i2 = pick(conv2.weight.abs().sum((1, 2, 3)).cpu(), k2)
    ih = pick(fc1.weight.abs().sum(1).cpu(), kh)
    hw = fc1.in_features // conv2.out_channels  # 64 positions of the 8x8 map
    small = TinyCNN(num_classes=fc2.out_features, c1=k1, c2=k2, hidden=kh)
    dev = conv1.weight.device
    small.to(dev)
    i1d, i2d, ihd = i1.to(dev), i2.to(dev), ih.to(dev)
    small.features[0].weight.copy_(conv1.weight[i1d]); small.features[0].bias.copy_(conv1.bias[i1d])
    small.features[3].weight.copy_(conv2.weight[i2d][:, i1d]); small.features[3].bias.copy_(conv2.bias[i2d])
    cols = (i2d[:, None] * hw + torch.arange(hw, device=dev)[None, :]).reshape(-1)
    small.classifier[0].weight.copy_(fc1.weight[ihd][:, cols]); small.classifier[0].bias.copy_(fc1.bias[ihd])
    small.classifier[2].weight.copy_(fc2.weight[:, ihd]); small.classifier[2].bias.copy_(fc2.bias)
    return small, {"conv1": i1.tolist(), "conv2": i2.tolist(), "fc1": ih.tolist()}


@torch.no_grad()
def tinycnn_zero_masked(model, kept):
    """Full-size copy with the removed filters/neurons zeroed: used to prove the rebuild is exact."""
    m = copy.deepcopy(model)
    for name, mod, n in [("conv1", m.features[0], m.features[0].out_channels),
                         ("conv2", m.features[3], m.features[3].out_channels),
                         ("fc1", m.classifier[0], m.classifier[0].out_features)]:
        keep = torch.zeros(n, dtype=torch.bool)
        keep[kept[name]] = True
        mod.weight[~keep.to(mod.weight.device)] = 0
        mod.bias[~keep.to(mod.bias.device)] = 0
    return m


# ------------------------------------------------------------------ structured: ResNet-50
def resnet_structured(model, target, p_original, example, criterion="l1", seed=0, steps=12, log=print):
    """Channel pruning with Torch-Pruning (DepGraph), which keeps residual groups consistent.
    Bisection on the channel ratio until parameter sparsity vs the ORIGINAL model ~= target.
    Runs on a CPU copy; returns the pruned model (CPU) and the chosen channel ratio."""
    import torch_pruning as tp

    base = copy.deepcopy(model).cpu().eval()

    def run(ratio):
        torch.manual_seed(seed)
        m = copy.deepcopy(base)
        imp = (tp.importance.GroupMagnitudeImportance(p=1) if criterion == "l1"
               else tp.importance.RandomImportance())
        fc = m.fc
        pruner = tp.pruner.MetaPruner(m, example, importance=imp, pruning_ratio=ratio,
                                      ignored_layers=[fc])
        pruner.step()
        return m

    p_now = count_params_effective(base)
    if 1 - p_now / p_original >= target - 1e-4:
        return base, 0.0
    lo, hi = 0.0, 0.95
    for _ in range(steps):
        mid = (lo + hi) / 2
        sp = 1 - count_params_effective(run(mid)) / p_original
        if sp < target:
            lo = mid
        else:
            hi = mid
    best = min([lo, hi], key=lambda r: abs(1 - count_params_effective(run(r)) / p_original - target))
    pruned = run(best)
    log(f"    channel ratio {best:.4f} -> parameter sparsity "
        f"{100 * (1 - count_params_effective(pruned) / p_original):.2f}%")
    return pruned, best


# ------------------------------------------------------------------ sensitivity scan
@torch.no_grad()
def sensitivity_scan(model, layer_names, sparsities, eval_fn):
    """Prune ONE layer at a time (magnitude, no recovery) and record validation accuracy."""
    out = {}
    mods = dict(model.named_modules())
    for name in layer_names:
        w = mods[name].weight
        orig = w.detach().clone()
        out[name] = {}
        for s in sparsities:
            k = int(round(s * w.numel()))
            if k > 0:
                thr = w.abs().flatten().kthvalue(k).values
                w.mul_((w.abs() > thr).to(w.dtype))
            out[name][str(s)] = eval_fn(model)
            w.copy_(orig)
    return out
