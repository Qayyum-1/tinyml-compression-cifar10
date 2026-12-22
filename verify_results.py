"""Independent verification of the whole project.

  python verify_results.py --unit                 # ~2 min: tests every component on its own
  python verify_results.py --model tinycnn        # audits the saved TinyCNN results
  python verify_results.py --model resnet50       # audits the saved ResNet-50 results
  add --recompute to re-measure accuracy, size and sparsity from the saved models
  add --smoke to audit the fake-data test run in smoke_run/

Run --unit on Day 1, and the two audits before writing the report. Exit code 0 = all PASS.
FAIL = something is wrong and must be fixed. WARN = a number worth a second look (not an error).
"""
import argparse
import copy
import glob
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAILS, WARNS, PASSES = [], [], []


def check(cond, msg):
    (PASSES if cond else FAILS).append(msg)
    print(("[PASS] " if cond else "[FAIL] ") + msg)
    return cond


def warn(cond, msg):
    if not cond:
        WARNS.append(msg)
        print("[WARN] " + msg)


# =====================================================================================
# Part 1: unit checks of every component (no dataset needed)
# =====================================================================================
def unit_checks():
    from tinyml import int8_engine, metrics
    from tinyml.data import CIFAR10Data, to_unit
    from tinyml.int_interpreter import run_integer
    from tinyml.kmeans import KMeansQuantizer, kmeans_1d
    from tinyml.models import TinyCNN, TinyCNNFlat, to_flat
    from tinyml.pruning import (finalize_pruning, iterative_schedule, tinycnn_structured,
                                tinycnn_widths_for_sparsity, tinycnn_zero_masked, unstructured_prune)
    from tinyml.train_eval import kd_loss, train
    from tinyml import fx_quant
    torch.manual_seed(0)

    print("\n--- A1 baseline numbers (hand-counted values)")
    m = TinyCNN().eval()
    check(metrics.count_params(m) == 136874, "TinyCNN has 136,874 parameters")
    check(metrics.size_fp32(m) == 547496, "FP32 size is 547,496 bytes = 0.547 MB")
    from torchprofile import profile_macs
    check(profile_macs(m, torch.rand(1, 3, 32, 32)) == 1753728, "TinyCNN does 1,753,728 MACs per image")
    check(tuple(m(torch.rand(5, 3, 32, 32)).shape) == (5, 10), "output shape is [batch, 10]")
    flat = to_flat(m)
    x = torch.rand(8, 3, 32, 32)
    check(torch.equal(flat(x), m(x)), "TinyCNNFlat (used only for PyTorch INT8) gives identical outputs")

    print("\n--- size formulas against hand computation")
    lin = nn.Linear(10, 4)
    with torch.no_grad():
        lin.weight.zero_()
        lin.weight[0, :5] = 1.0
    model = nn.Sequential(lin)
    # 5 non-zeros * 4 B + 40 weights / 8 (mask) + 4 biases * 4 B
    check(metrics.size_sparse_bitmask(model) == 5 * 4 + 40 / 8 + 16, "sparse size = non-zeros + 1-bit mask + biases")
    # 2-bit: 40 weights * 2 / 8 + 4 centroids * 4 B + 4 biases * 4 B
    check(metrics.size_kmeans(model, {"0": 2}) == 40 * 2 / 8 + 16 + 16, "k-means size = indices + codebook + biases")
    check(metrics.size_kmeans(TinyCNN(), {n: 2 for n, _ in metrics.prunable_layers(TinyCNN())}) == 34740,
          "TinyCNN 2-bit k-means size is 34,740 bytes")

    print("\n--- A2 pruning")
    for s in (0.25, 0.5, 0.75):
        pm = copy.deepcopy(m)
        unstructured_prune(pm, s, "global")
        opt = torch.optim.SGD(pm.parameters(), lr=0.5, momentum=0.9)
        for _ in range(5):  # aggressive steps: masked weights must not grow back
            opt.zero_grad()
            F.cross_entropy(pm(torch.rand(16, 3, 32, 32)), torch.randint(0, 10, (16,))).backward()
            opt.step()
        finalize_pruning(pm)
        sp = metrics.sparsity_vs_original(pm, m)
        check(abs(sp["weight_sparsity_pct"] - 100 * s) < 0.01,
              f"unstructured {int(s * 100)}%: sparsity exact after training ({sp['weight_sparsity_pct']:.2f}%)")
    expected = {0.25: ((14, 28, 55), 24.66), 0.5: ((11, 23, 45), 49.33), 0.75: ((8, 16, 32), 74.78)}
    for s, (w_exp, sp_exp) in expected.items():
        w = tinycnn_widths_for_sparsity(s)
        small, kept = tinycnn_structured(m, w, "l1")
        sp = metrics.sparsity_vs_original(small, m)["param_sparsity_pct"]
        diff = (small(x) - tinycnn_zero_masked(m, kept)(x)).abs().max().item()
        check(tuple(w) == w_exp and abs(sp - sp_exp) < 0.01 and diff < 1e-5,
              f"structured {int(s * 100)}%: widths {w}, sparsity {sp:.2f}% vs original, rebuild exact ({diff:.1e})")
    check(abs(iterative_schedule(0.75, 3)[-1] - 0.75) < 1e-12, "iterative schedule ends exactly at the target")
    pm = copy.deepcopy(m)
    for s in iterative_schedule(0.75, 3):
        unstructured_prune(pm, s, "global")
        finalize_pruning(pm)
    check(abs(metrics.sparsity_vs_original(pm, m)["weight_sparsity_pct"] - 75) < 0.01,
          "iterative pruning keeps earlier zeros and reaches 75%")

    print("\n--- A3 k-means")
    for b in (2, 4, 8):
        km = copy.deepcopy(m)
        q = KMeansQuantizer(km, b)
        opt = torch.optim.SGD(km.parameters(), lr=0.1)
        for _ in range(3):  # recovery steps with centroid updates
            opt.zero_grad()
            F.cross_entropy(km(torch.rand(16, 3, 32, 32)), torch.randint(0, 10, (16,))).backward()
            opt.step()
            q.apply(km, update_centroids=True)
        st = q.stats(km)
        check(all(v["unique_values"] <= 2 ** b and v["centroids"] == 2 ** b for v in st.values()),
              f"{b}-bit: every layer has <= {2 ** b} unique values after centroid fine-tuning")
    w = torch.randn(10000)
    c1, _ = kmeans_1d(w, 16)
    c2, _ = kmeans_1d(w, 16)
    check(torch.equal(c1, c2), "k-means with linear init is deterministic")
    pz = copy.deepcopy(m)
    unstructured_prune(pz, 0.5)
    finalize_pruning(pz)
    q = KMeansQuantizer(pz, 4, mask_zeros=True)
    q.apply(pz, update_centroids=True)
    check(abs(metrics.sparsity_report(pz)["weight_sparsity_pct"] - 50) < 0.01, "pruning + k-means keeps the zeros")

    print("\n--- A4 integer INT8 engine")
    xq = torch.randint(0, 256, (256, 3, 32, 32)).float() / 255
    for scheme in int8_engine.WEIGHT_SCHEMES:
        spec = int8_engine.build_spec(m, int8_engine.calibrate(m, xq), scheme)
        qi = int8_engine.int_forward(spec, xq)
        qs = int8_engine.sim_forward(spec, xq)
        deq = int8_engine.dequantize(qi, spec[-1]["S_out"], spec[-1]["Z_out"])
        sq = metrics.error_metrics(deq, m(xq).double())["sqnr_db"]
        check((qi.double() - qs).abs().max().item() <= 1 and qi.dtype == torch.int32,
              f"{scheme}: integer output matches the float simulation (max {int((qi.double() - qs).abs().max())} LSB)")
        check(all(L["worst_case_accumulator"] < 2 ** 31 for L in spec), f"{scheme}: INT32 overflow impossible")
        check(sq > 20, f"{scheme}: dequantized output close to FP32 (SQNR {sq:.1f} dB)")
    spec = int8_engine.build_spec(m, int8_engine.calibrate(m, xq))
    check(all(L["qb"].dtype == torch.int32 for L in spec), "biases are INT32")
    check(all((L["Zw"] == 0).all() for L in spec), "default weights are symmetric (Z_w = 0)")
    asym = int8_engine.build_spec(m, int8_engine.calibrate(m, xq), "per_tensor_asymmetric")
    check(any((L["Zw"] != 0).any() for L in asym), "asymmetric scheme really uses weight zero points")
    check(int8_engine.calibrate(m, xq)["fc2"][1] > 0, "logits get a non-zero activation zero point")

    print("\n--- PyTorch INT8 and our integer re-execution")
    fx_quant.set_backend()
    ref, integer = fx_quant.ptq(to_flat(m), xq, None)
    with torch.no_grad():
        a, b = run_integer(integer, xq), integer(xq)
    scale = [mm for _, mm in integer.named_modules() if hasattr(mm, "scale")][-1].scale
    check((a.argmax(1) == b.argmax(1)).float().mean() >= 0.97 and ((a - b).abs().max() / scale) <= 2.01,
          f"TinyCNN: our integer re-execution matches PyTorch INT8 (max {((a - b).abs().max() / scale).item():.1f} LSB)")
    import torchvision
    r18 = torchvision.models.resnet18(weights=None).eval()
    xr = torch.randn(4, 3, 64, 64)
    _, ri = fx_quant.ptq(r18, xr, None)
    with torch.no_grad():
        a, b = run_integer(ri, xr), ri(xr)
    scale = [mm for _, mm in ri.named_modules() if hasattr(mm, "scale")][-1].scale
    check(((a - b).abs().max() / scale) <= 2.01,
          f"ResNet (BN folding, residual adds): integer re-execution matches PyTorch INT8 "
          f"(max {((a - b).abs().max() / scale).item():.1f} LSB)")

    print("\n--- data split and augmentation (fake data)")
    d = CIFAR10Data("unused", "cpu", smoke=True)
    check(len(set(d.train_idx.tolist()) & set(d.val_idx.tolist())) == 0, "train and validation are disjoint")
    d2 = CIFAR10Data("unused", "cpu", smoke=True)
    check(torch.equal(d.val_idx, d2.val_idx), "validation split identical on every run")
    ld = d.loader("train", 8, shuffle=False, augment=True, seed=3)
    g = torch.Generator().manual_seed(3)
    off = torch.randint(0, 9, (8, 2), generator=g)
    flip = torch.rand(8, generator=g) < 0.5
    xb, yb = next(iter(ld))
    p = F.pad(to_unit(d.x["train"][:8]), (4, 4, 4, 4))
    ok = all(torch.allclose((lambda c: c.flip(2) if flip[i] else c)(
        p[i, :, off[i, 0]:off[i, 0] + 32, off[i, 1]:off[i, 1] + 32]), xb[i]) for i in range(8))
    check(ok and torch.equal(yb, d.y["train"][:8]), "GPU augmentation = RandomCrop(32, pad 4) + flip; labels aligned")
    xt, _ = next(iter(d.loader("test", 16)))
    check(torch.equal(xt, to_unit(d.x["test"][:16])), "test images are never augmented")
    allpix = torch.arange(256, dtype=torch.uint8)
    check(to_unit(allpix).dtype == torch.float32 and torch.equal(to_unit(allpix), allpix.float().div(255.0)),
          "image conversion = exact table of k/255 (same bits on GPU and CPU)")
    try:
        d.loader("test", 8, augment=True)
        check(False, "augmentation refused outside the training split")
    except AssertionError:
        check(True, "augmentation refused outside the training split")

    print("\n--- training rules")
    s_logits, t_logits, y = torch.randn(32, 10), torch.randn(32, 10), torch.randint(0, 10, (32,))
    check(torch.allclose(kd_loss(s_logits, t_logits, y, 0.0, 4.0), F.cross_entropy(s_logits, y)),
          "distillation with alpha 0 is plain cross-entropy")
    check(kd_loss(s_logits, s_logits, y, 1.0, 4.0).abs() < 1e-6, "distillation loss is 0 when student = teacher")
    tm = TinyCNN()
    start = copy.deepcopy(tm.state_dict())
    train(tm, d.loader("train", 64, shuffle=True, augment=True), "cpu", 1, 50.0,  # absurd LR: training will fail
          val_loader=d.loader("val", 256), keep_best=True, log=lambda *_: None, schedule="constant")
    from tinyml.train_eval import evaluate
    m0 = TinyCNN()
    m0.load_state_dict(start)
    check(evaluate(tm, d.loader("val", 256), "cpu") >= evaluate(m0, d.loader("val", 256), "cpu"),
          "a failed recovery run can never return a model worse than its starting point")


# =====================================================================================
# Part 2: audit of saved results
# =====================================================================================
REQUIRED = {
    "all": ["accuracy", "accuracy_drop_pp", "size_mb", "compression_ratio", "latency_ms_cpu", "checks"],
    "fp32": ["params"],
    "prune": ["actual_sparsity", "nonzero_params"],
    "kmeans": ["centroids_per_layer", "unique_values_total", "codebook_bytes_total", "index_bytes_total"],
}


def results_audit(model, base, recompute, data_root="data/cifar10"):
    from tinyml import metrics
    from tinyml.configs import CONFIGS, MAIN_ROWS
    res_dir = os.path.join(base, "results", model)
    if not os.path.isdir(res_dir):
        check(False, f"results found in {res_dir}")
        return
    rows = {}
    for p in glob.glob(os.path.join(res_dir, "s*", "*.json")):
        r = json.load(open(p))
        rows.setdefault(r["row"], {})[int(os.path.basename(os.path.dirname(p))[1:])] = r
    abl = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(res_dir, "ablations", "*.json"))}
    fp32 = rows.get("fp32", {})
    smoke = fp32.get(0, {}).get("smoke", False)
    cfg = CONFIGS[model]

    print(f"\n--- {model}: coverage of the brief")
    for row in MAIN_ROWS:
        present = row in rows and 0 in rows[row]
        check(present, f"row present: {row}")
        if not present:
            continue
        r = rows[row][0]
        keys = REQUIRED["all"] + (REQUIRED["fp32"] if row == "fp32" else []) + \
            (REQUIRED["prune"] if "structured" in row else []) + (REQUIRED["kmeans"] if row.startswith("kmeans") else [])
        missing = [k for k in keys if r.get(k) is None]
        check(not missing, f"{row}: has all required numbers" + (f" (missing {missing})" if missing else ""))
        ch = r.get("checks", {})
        check(ch.get("output_shape", [0, 0])[1] == 10 and ch.get("finite"), f"{row}: output shape [N, 10], all finite")
    if model == "tinycnn" and 0 in fp32:
        check(fp32[0].get("layer_table") and fp32[0].get("macs") == 1753728, "A1: layer table and MACs present")
        r = rows.get("int8_int", {}).get(0, {})
        check(all(k in r for k in ("qparam_table", "example", "error_vs_fp32", "int_vs_sim_max_lsb")),
              "A4: scales/zero points, output tensor, error and exactness reported")
        check(r.get("int_vs_sim_max_lsb", 99) <= 1, f"A4: integer engine matches simulation (max {r.get('int_vs_sim_max_lsb')} LSB)")
        check(any(k.startswith("engine_per_tensor_asymmetric") for k in abl), "A4: weight-zero-point variant run")
        for seed in sorted(rows.get("int8_int", {})):
            a, b = rows["int8_int"][seed], rows.get("int8_ptq", {}).get(seed)
            if b is None or a.get("int_vs_sim_max_lsb", 99) != 0:
                continue
            # same scales, bit-exact outputs -> the two rows must score identically on the test set
            check(a["accuracy"] == b["accuracy"],
                  f"A4 seed {seed}: integer and simulated rows give the same test accuracy "
                  f"({a['accuracy']:.2f}% vs {b['accuracy']:.2f}%)")

    print(f"\n--- {model}: lineage (every row from the current baseline and settings)")
    for row, by_seed in rows.items():
        for seed, r in by_seed.items():
            bs = r.get("baseline_seed", 0)
            if row == "fp32":
                ok = r.get("run_id") is not None
            else:
                ok = (bs in fp32 and r.get("baseline_run_id") == fp32[bs].get("run_id")
                      and r.get("cfg_hash") == fp32[bs].get("cfg_hash"))
            check(ok, f"{row} seed {seed}: from the current baseline and settings")
    for k, a in abl.items():
        check(0 in fp32 and a.get("baseline_run_id") == fp32[0].get("run_id"), f"ablation {k}: current")

    print(f"\n--- {model}: arithmetic consistency")
    for row, by_seed in rows.items():
        for seed, r in by_seed.items():
            ref = fp32.get(r.get("baseline_seed", 0))
            if ref is None:
                continue
            ok = abs(r["accuracy_drop_pp"] - (ref["accuracy"] - r["accuracy"])) < 1e-9 and \
                abs(r["size_mb"] - r["size_bytes"] / 1e6) < 1e-12
            ok &= abs(r["compression_ratio"] - ref["size_bytes"] / r["size_bytes"]) < 1e-9
            check(ok, f"{row} seed {seed}: drop = FP32 - accuracy, MB = bytes/1e6, ratio = FP32 size/size")

    print(f"\n--- {model}: decisions made on validation only")
    rec = {k: a for k, a in abl.items() if k.startswith("recovery_")}
    choices_p = os.path.join(res_dir, "choices.json")
    if rec and os.path.exists(choices_p):
        ch = json.load(open(choices_p))
        top = max(a["val_acc"] for a in rec.values())
        chosen = [a for a in rec.values() if {"mode": a["mode"], "kd": a["kd"]} == ch["recovery"]]
        check(bool(chosen) and chosen[0]["val_acc"] == top,
              f"recovery recipe = best on VALIDATION ({ch['recovery']}, val {top:.2f}%)")
        for method in ("unstructured", "structured"):
            cands = [a for k, a in abl.items() if k.startswith(f"schedule_{method}_75_")]
            if cands and f"schedule_{method}_75" in ch:
                top = max(a["val_acc"] for a in cands)
                chosen = [a for a in cands if a["schedule"] == ch[f"schedule_{method}_75"]]
                check(bool(chosen) and chosen[0]["val_acc"] == top, f"{method} 75% schedule = best on VALIDATION")
    else:
        check(False, "recovery recipe selection results present")

    print(f"\n--- {model}: seeds and timing")
    seeds_needed = cfg["seeds"] if model == "tinycnn" else [0] + cfg["extra_seeds"]
    rows_needed = MAIN_ROWS if model == "tinycnn" else cfg["seed_rows"]
    if smoke:
        from tinyml.configs import SMOKE_OVERRIDES
        seeds_needed = SMOKE_OVERRIDES[model].get("seeds", seeds_needed) if model == "tinycnn" else \
            [0] + SMOKE_OVERRIDES[model].get("extra_seeds", cfg["extra_seeds"])
    for row in rows_needed:
        if model == "resnet50" or row != "int8_qat":
            check(all(s in rows.get(row, {}) for s in seeds_needed), f"{row}: all seeds {seeds_needed} present")
    threads = {r.get("latency_threads") for row in MAIN_ROWS if row in rows for r in [rows[row].get(0, {})]}
    check(len(threads) == 1 and None not in threads, f"every row timed with the same CPU thread count {threads}")

    if recompute:
        recompute_checks(model, base, rows, smoke, data_root)

    if not smoke and 0 in fp32:
        print(f"\n--- {model}: plausibility (WARN = take a second look, not necessarily wrong)")
        acc0 = fp32[0]["accuracy"]
        warn(acc0 > (65 if model == "tinycnn" else 90), f"FP32 accuracy {acc0:.2f}% is lower than expected")
        for row, lim in (("kmeans_8", 1.0), ("int8_int", 1.5), ("unstructured_25", 1.5)):
            if row in rows:
                warn(rows[row][0]["accuracy_drop_pp"] < lim, f"{row} drops {rows[row][0]['accuracy_drop_pp']:.2f} pp")
        lat = {r: rows[r][0].get("latency_ms_cpu") for r in rows if 0 in rows[r]}
        if lat.get("fp32") and lat.get("int8_int") and model == "resnet50":
            warn(lat["int8_int"] < lat["fp32"], "INT8 is not faster than FP32 on this CPU")
        if lat.get("fp32") and lat.get("structured_75"):
            warn(lat["structured_75"] < lat["fp32"], "structured 75% is not faster than FP32")


def recompute_checks(model, base, rows, smoke, data_root):
    """Re-measure from the saved files with a separate, minimal evaluation loop."""
    from tinyml import int8_engine, metrics
    from tinyml.data import CIFAR10Data, Preprocess, to_unit
    from tinyml.configs import CONFIGS, SMOKE_OVERRIDES
    from tinyml import fx_quant
    cfg = dict(CONFIGS[model])
    if smoke:
        cfg.update(SMOKE_OVERRIDES[model])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = CIFAR10Data(data_root, "cpu", smoke=smoke)
    x_all, y_all = to_unit(d.x["test"]), d.y["test"]  # same conversion as the run
    prep = Preprocess(cfg["resolution"]) if model == "resnet50" else (lambda t: t)
    fp = torch.load(os.path.join(base, "checkpoints", model, "s0", "fp32.pt"), weights_only=False).eval()
    fx_quant.set_backend()

    def acc_of(fn, device, bs):
        correct = 0
        with torch.no_grad():
            for i in range(0, x_all.shape[0], bs):
                xb = x_all[i:i + bs].to(device)
                correct += (fn(prep(xb)).argmax(1).cpu() == y_all[i:i + bs]).sum().item()
        return 100.0 * correct / x_all.shape[0]

    print(f"\n--- {model}: re-measured from the saved models (independent loop)")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for row in rows:
        r = rows[row].get(0)
        if r is None or not r.get("checkpoint"):
            continue
        kind, ck = r["checkpoint_kind"], r["checkpoint"]
        if not os.path.exists(ck):
            check(False, f"{row}: checkpoint file exists")
            continue
        if kind == "float":
            mdl = torch.load(ck, map_location="cpu", weights_only=False).eval().to(dev)
            acc = acc_of(mdl, dev, 100)
            tol = 0.0 if dev == "cpu" and smoke else 0.15  # GPU kernels may flip a few borderline images
            check(abs(acc - r["accuracy"]) <= tol + 1e-9, f"{row}: accuracy re-measured {acc:.2f}% vs reported {r['accuracy']:.2f}%")
            mdl = mdl.cpu()
            if "structured" in row:
                sp = metrics.sparsity_vs_original(mdl, fp)["param_sparsity_pct"]
                check(abs(sp - r["actual_sparsity"]["param_sparsity_pct"]) < 1e-6, f"{row}: sparsity re-measured {sp:.2f}%")
                size = metrics.size_sparse_bitmask(mdl) if row.startswith("unstructured") else metrics.size_fp32(mdl)
                check(abs(size - r["size_bytes"]) < 1e-6, f"{row}: size re-computed {size / 1e6:.4f} MB")
            if row.startswith("kmeans"):
                b = r["bits"]
                uniq = [torch.unique(mm.weight).numel() for _, mm in metrics.prunable_layers(mdl)]
                check(max(uniq) <= 2 ** b, f"{row}: saved model has <= {2 ** b} unique values per layer")
        elif kind == "torchscript":
            mdl = fx_quant.load_torchscript(ck)
            acc = acc_of(mdl, "cpu", cfg["cpu_eval_batch"])  # same batch size as the run: x86 INT8 kernels can depend on it
            check(abs(acc - r["accuracy"]) < 1e-9, f"{row}: INT8 accuracy re-measured {acc:.2f}%")
        elif kind in ("engine", "sim"):
            spec = torch.load(ck, weights_only=False)
            fn = (lambda t: int8_engine.int_forward(spec, t)) if kind == "engine" else (lambda t: int8_engine.sim_forward(spec, t))
            acc = acc_of(fn, "cpu", cfg["cpu_eval_batch"])
            check(abs(acc - r["accuracy"]) < 1e-9, f"{row}: engine accuracy re-measured {acc:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--model", choices=["tinycnn", "resnet50"])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=".")
    ap.add_argument("--data", default="data/cifar10")
    args = ap.parse_args()
    if not args.unit and not args.model:
        ap.error("use --unit and/or --model")
    if args.unit:
        unit_checks()
    if args.model:
        base = os.path.join(args.out, "smoke_run") if args.smoke else args.out
        results_audit(args.model, base, args.recompute, args.data)
    print(f"\n==== {len(PASSES)} PASS, {len(FAILS)} FAIL, {len(WARNS)} WARN")
    for f in FAILS:
        print("  FAIL:", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
