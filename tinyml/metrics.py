"""Size formulas, sparsity, latency, output-correctness checks and result files.

Sizes are in bytes; MB means 1,000,000 bytes (not MiB).
"""
import json
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

MB = 1e6


# ---------------------------------------------------------------- parameters and sparsity
def prunable_layers(model):
    """(name, module) for every Conv2d and Linear layer: the layers whose weights we compress."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def _weight(m):
    # works both before and after torch.nn.utils.prune.remove
    return m.weight


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def bn_buffer_count(model):
    return sum(b.numel() for n, b in model.named_buffers() if n.endswith(("running_mean", "running_var")))


def sparsity_report(model):
    layers = prunable_layers(model)
    w_total = sum(_weight(m).numel() for _, m in layers)
    w_zero = sum((_weight(m) == 0).sum().item() for _, m in layers)
    p_total = count_params_effective(model)
    p_zero = w_zero + sum((m.bias == 0).sum().item() for _, m in layers if m.bias is not None)
    return {
        "weight_sparsity_pct": 100.0 * w_zero / w_total,
        "param_sparsity_pct": 100.0 * p_zero / p_total,
        "nonzero_params": p_total - p_zero,
        "total_params": p_total,
        "per_layer_sparsity_pct": {n: 100.0 * (_weight(m) == 0).float().mean().item() for n, m in layers},
    }


@torch.no_grad()
def sparsity_vs_original(model, original):
    """Actual sparsity relative to the ORIGINAL FP32 model. Correct for both kinds of pruning:
    unstructured (zeros inside same-size tensors) and structured (smaller tensors)."""
    w0 = sum(m.weight.numel() for _, m in prunable_layers(original))
    p0 = sum(p.numel() for p in original.parameters())
    nnz_w = sum((m.weight != 0).sum().item() for _, m in prunable_layers(model))
    nnz_p = sum((p != 0).sum().item() for p in model.parameters())
    return {
        "weight_sparsity_pct": 100.0 * (1 - nnz_w / w0),
        "param_sparsity_pct": 100.0 * (1 - nnz_p / p0),
        "nonzero_weights": nnz_w, "nonzero_params": nnz_p,
        "original_weights": w0, "original_params": p0,
    }


def count_params_effective(model):
    """Parameter count that also works while pruning re-parametrisation is active."""
    total = 0
    for mod in model.modules():
        for name, p in mod.named_parameters(recurse=False):
            total += p.numel()  # weight_orig counts once, like weight
    return total


# ---------------------------------------------------------------- model size formulas
def size_fp32(model):
    return 4 * (count_params_effective(model) + bn_buffer_count(model))


def size_sparse_bitmask(model):
    """Unstructured pruning stored as: non-zero weights (4 B each) + 1-bit mask per weight,
    plus everything else dense (biases, BatchNorm) at 4 B."""
    layers = prunable_layers(model)
    w_total = sum(_weight(m).numel() for _, m in layers)
    nnz = sum((_weight(m) != 0).sum().item() for _, m in layers)
    other = count_params_effective(model) - w_total + bn_buffer_count(model)
    return 4 * nnz + w_total / 8 + 4 * other


def size_kmeans(model, bits_by_layer, sparse_layers=False):
    """Indices (b bits per weight) + codebook (2^b fp32 centroids per layer) + other params fp32.
    sparse_layers=True: only non-zero weights store an index, plus a 1-bit mask per weight
    (pruning followed by k-means, as in Deep Compression)."""
    total, w_quant = 0.0, 0
    named = dict(prunable_layers(model))
    for name, b in bits_by_layer.items():
        w = _weight(named[name])
        n = (w != 0).sum().item() if sparse_layers else w.numel()
        total += n * b / 8 + (2 ** b) * 4
        if sparse_layers:
            total += w.numel() / 8
        w_quant += w.numel()
    other = count_params_effective(model) - w_quant + bn_buffer_count(model)
    return total + 4 * other


def size_int8_analytic(model_fp32, n_activation_tensors=0):
    """INT8 storage of a float model: weights 1 B, one INT32 bias and one fp32 weight scale per
    output channel. For ResNet-50, BatchNorm folds into the convs, so every conv gets a bias and
    BN parameters disappear. Activation scale (4 B) + zero point (1 B) per quantized tensor."""
    total = 0.0
    for _, m in prunable_layers(model_fp32):
        out_ch = m.weight.shape[0]
        total += m.weight.numel() * 1 + out_ch * 4 + out_ch * 4
    return total + 5 * n_activation_tensors


def file_size(path):
    return os.path.getsize(path)


# ---------------------------------------------------------------- latency
@torch.inference_mode()
def cpu_latency_ms(fn, example, threads=4, warmup=20, runs=200):
    """Median wall-clock time of fn(example) on the CPU, batch as given (use batch 1)."""
    torch.set_num_threads(threads)
    for _ in range(warmup):
        fn(example)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(example)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


@torch.inference_mode()
def gpu_latency_ms(model, example, warmup=20, runs=200):
    model.eval()
    for _ in range(warmup):
        model(example)
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        model(example)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


# ---------------------------------------------------------------- output correctness
@torch.inference_mode()
def output_checks(logits, ref_logits, preds=None, ref_preds=None):
    """Compares a compressed model's logits on the fixed batch with the FP32 logits,
    and (optionally) its test-set predictions with the FP32 predictions."""
    logits, ref_logits = logits.float().cpu(), ref_logits.float().cpu()
    out = {
        "output_shape": list(logits.shape),
        "finite": bool(torch.isfinite(logits).all()),
        "max_abs_logit_diff": (logits - ref_logits).abs().max().item(),
        "logit_cosine": F.cosine_similarity(logits.flatten(), ref_logits.flatten(), dim=0).item(),
        "fixed_batch_top1_agree_pct": 100.0 * (logits.argmax(1) == ref_logits.argmax(1)).float().mean().item(),
    }
    if preds is not None and ref_preds is not None:
        out["test_top1_agree_pct"] = 100.0 * (preds == ref_preds).float().mean().item()
    return out


def error_metrics(x, ref):
    x, ref = x.double().flatten(), ref.double().flatten()
    err = x - ref
    mse = (err ** 2).mean().item()
    sig = (ref ** 2).mean().item()
    return {
        "mse": mse,
        "max_abs_err": err.abs().max().item(),
        "sqnr_db": 10.0 * torch.log10(torch.tensor(sig / max(mse, 1e-30))).item(),
        "cosine": F.cosine_similarity(x, ref, dim=0).item(),
    }


# ---------------------------------------------------------------- result files
def save_result(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=float)


def load_result(path):
    with open(path) as f:
        return json.load(f)


def update_result(path, **fields):
    data = load_result(path)
    data.update(fields)
    save_result(path, data)
