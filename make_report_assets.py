"""Builds every table (CSV + Markdown) and figure (PNG) for the report from results/.

  python make_report_assets.py --model tinycnn
  python make_report_assets.py --model resnet50
Output: reports/<model>/tables/*.csv|.md and reports/<model>/figures/*.png
Nothing is typed by hand: every number comes from the saved result files.
"""
import argparse
import glob
import json
import os
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tinyml.configs import MAIN_ROWS, ROW_LABELS  # noqa: E402

# Reference categorical palette (validated, fixed order) + neutral inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


# ---------------------------------------------------------------- loading
def _current(r, fp32_by_seed):
    """True if a result was made from the current baseline with the current settings."""
    base = fp32_by_seed.get(r.get("baseline_seed", 0))
    return (base is not None and r.get("cfg_hash") == base.get("cfg_hash")
            and r.get("baseline_run_id") == base.get("run_id"))


def load_rows(res_dir):
    """Loads results, keeping only those consistent with the current baselines (no stale mixing)."""
    raw = {}
    for path in glob.glob(os.path.join(res_dir, "s*", "*.json")):
        seed = int(os.path.basename(os.path.dirname(path))[1:])
        r = json.load(open(path))
        raw.setdefault(r["row"], {})[seed] = r
    fp32 = raw.get("fp32", {})
    rows, skipped = {}, []
    for row, by_seed in raw.items():
        for seed, r in by_seed.items():
            if row == "fp32" or _current(r, fp32):
                rows.setdefault(row, {})[seed] = r
            else:
                skipped.append(f"{row} (seed {seed})")
    if skipped:
        print("WARNING - left out of the tables because they come from an older baseline or settings:")
        print("   " + ", ".join(sorted(skipped)) + "\n   Rerun run.py to recompute them.")
    return rows, fp32


def load_ablations(res_dir, fp32):
    out, skipped = {}, []
    for path in glob.glob(os.path.join(res_dir, "ablations", "*.json")):
        r = json.load(open(path))
        name = os.path.basename(path)[:-5]
        if _current(r, fp32):
            out[name] = r
        else:
            skipped.append(name)
    if skipped:
        print("WARNING - out-of-date ablations left out:", ", ".join(sorted(skipped)))
    return out


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def fmt_ms(m, s, n, d=2):
    if m is None:
        return "-"
    return f"{m:.{d}f} ± {s:.{d}f}" if n > 1 else f"{m:.{d}f}"


def write_table(path_base, header, rows):
    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    with open(path_base + ".csv", "w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel shows ± correctly
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join('"' + str(c).replace('"', "'") + '"' for c in r) + "\n")
    with open(path_base + ".md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(c) for c in r) + " |\n")


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def main_table(rows, model, tdir):
    header = ["Model", "Accuracy (%)", "Accuracy drop (pp)", "Model size (MB)", "Compression ratio (x)",
              "Inference time CPU (ms)", "Inference time GPU (ms)", "Accuracy before recovery (%)", "Seeds", "Notes"]
    notes = {
        "unstructured": "zeros still run through dense kernels, so no speed-up; size counts non-zeros + 1-bit mask",
        "structured": "physically smaller dense model",
        "kmeans": "weights decoded to FP32 for inference; size counts indices + codebooks",
        "int8_ptq": ("float simulation with exactly the integer row's scales and zero points; not a deployable model"
                     if model == "tinycnn" else
                     "simulated (quantize/dequantize around FP32 ops), same scales as the integer row; time includes that overhead"),
        "int8_int": ("our integer engine in plain PyTorch (not speed-optimised); PyTorch INT8 kernels: see int8_fbgemm"
                     if model == "tinycnn" else "PyTorch x86 INT8 kernels"),
        "int8_qat": "extra row: quantization-aware training, PyTorch INT8 kernels",
    }
    out = []
    for row in MAIN_ROWS:
        if row not in rows:
            continue
        seeds = rows[row]
        accs = [r["accuracy"] for r in seeds.values()]
        drops = [r["accuracy_drop_pp"] for r in seeds.values()]
        nr = [r.get("accuracy_no_recovery") for r in seeds.values()]
        r0 = seeds.get(0, next(iter(seeds.values())))
        label = ROW_LABELS[row].replace("Original", f"Original {'TinyCNN' if model == 'tinycnn' else 'ResNet-50'}")
        if row == "int8_int" and model == "tinycnn":
            label += " - own engine"
        out.append([label, fmt_ms(*ms(accs), len(accs)), fmt_ms(*ms(drops), len(drops)),
                    f"{r0['size_mb']:.4f}", f"{r0['compression_ratio']:.2f}",
                    f"{r0['latency_ms_cpu']:.3f}" if r0.get("latency_ms_cpu") is not None else "-",
                    f"{r0['latency_ms_gpu']:.3f}" if r0.get("latency_ms_gpu") is not None else "-",
                    fmt_ms(*ms(nr), len([v for v in nr if v is not None])) if any(v is not None for v in nr) else "-",
                    len(accs), next((v for k, v in notes.items() if row.startswith(k)), "")])
    write_table(os.path.join(tdir, "main_table"), header, out)


def tinycnn_part_a(rows, tdir):
    fp = rows["fp32"][0]
    write_table(os.path.join(tdir, "A1_layers"), ["Layer", "Output shape", "Parameters"],
                [[r["layer"], "x".join(map(str, r["output_shape"])), r["params"]] for r in fp["layer_table"]])
    write_table(os.path.join(tdir, "A1_summary"), ["Total parameters", "Size (MB)", "MACs", "Test accuracy (%)",
                                                   "CPU latency (ms, batch 1)"],
                [[fp["params"], f"{fp['size_mb']:.6f}", fp["macs"], f"{fp['accuracy']:.2f}",
                  f"{fp.get('latency_ms_cpu', float('nan')):.4f}"]])
    hdr = ["Method", "Target (%)", "Actual weight sparsity (%)", "Actual parameter sparsity (%)",
           "Non-zero parameters", "Size (MB)", "Accuracy before recovery (%)", "Accuracy (%)",
           "Accuracy, mean ± std over seeds (%)", "Top-1 agreement with FP32 (%)", "Output shape", "Schedule", "Notes"]
    out = []
    for method in ["unstructured", "structured"]:
        for s in (25, 50, 75):
            row = f"{method}_{s}"
            if row not in rows:
                continue
            r = rows[row][0]
            sp = r["actual_sparsity"]  # relative to the original FP32 model
            note = (f"widths {r.get('widths')}, rebuild max diff {r.get('rebuild_max_abs_diff', 0):.1e}"
                    if method == "structured" else "size = non-zeros + 1-bit mask")
            out.append([method, s, f"{sp['weight_sparsity_pct']:.2f}", f"{sp['param_sparsity_pct']:.2f}",
                        sp["nonzero_params"], f"{r['size_mb']:.4f}", f"{r['accuracy_no_recovery']:.2f}",
                        f"{r['accuracy']:.2f}", fmt_ms(*ms([x["accuracy"] for x in rows[row].values()]), len(rows[row])),
                        f"{r['checks']['test_top1_agree_pct']:.2f}",
                        "x".join(map(str, r["checks"]["output_shape"])), r.get("schedule", ""), note])
    write_table(os.path.join(tdir, "A2_pruning"), hdr, out)
    hdr = ["Bits", "Centroids per layer", "Unique weights (all layers)", "Codebook size (bytes)",
           "Index storage (bytes)", "Model size (MB)", "Compression ratio (x)", "Accuracy before recovery (%)",
           "Accuracy (%)", "Accuracy, mean ± std over seeds (%)", "Top-1 agreement (%)", "Output shape"]
    out, per_layer = [], []
    for b in (2, 4, 8):
        row = f"kmeans_{b}"
        if row not in rows:
            continue
        r = rows[row][0]
        out.append([b, r["centroids_per_layer"], r["unique_values_total"], r["codebook_bytes_total"],
                    f"{r['index_bytes_total']:.0f}", f"{r['size_mb']:.4f}", f"{r['compression_ratio']:.2f}",
                    f"{r['accuracy_no_recovery']:.2f}", f"{r['accuracy']:.2f}",
                    fmt_ms(*ms([x["accuracy"] for x in rows[row].values()]), len(rows[row])),
                    f"{r['checks']['test_top1_agree_pct']:.2f}", "x".join(map(str, r["checks"]["output_shape"]))])
        for layer, st in r["layers"].items():
            per_layer.append([b, layer, st["weights"], st["centroids"], st["unique_values"], st["codebook_bytes"],
                              f"{st['index_bytes']:.0f}"])
    write_table(os.path.join(tdir, "A3_kmeans"), hdr, out)
    write_table(os.path.join(tdir, "A3_kmeans_per_layer"),
                ["Bits", "Layer", "Weights", "Centroids", "Unique values", "Codebook (bytes)", "Index (bytes)"], per_layer)
    if "int8_int" in rows:
        r = rows["int8_int"][0]
        qt = r["qparam_table"]
        write_table(os.path.join(tdir, "A4_scales_zero_points"),
                    ["Tensor", "Scale", "Zero point", "Weight scale min", "Weight scale max", "M0 (example)",
                     "Shift (example)", "INT32 bias range"],
                    [[q["tensor"], f"{q['scale']:.6g}", q["zero_point"],
                      f"{q['weight_scale_min']:.4g}" if "weight_scale_min" in q else "-",
                      f"{q['weight_scale_max']:.4g}" if "weight_scale_max" in q else "-",
                      q.get("M0_example", "-"), q.get("shift_example", "-"),
                      f"{q.get('int32_bias_min', '-')} .. {q.get('int32_bias_max', '-')}"] for q in qt])
        e = r["error_vs_fp32"]
        fb = rows.get("int8_fbgemm", {}).get(0, {})
        write_table(os.path.join(tdir, "A4_errors_and_checks"),
                    ["Metric", "Value"],
                    [["Test accuracy (%)", f"{r['accuracy']:.2f}"],
                     ["Top-1 agreement with FP32 (%)", f"{r['checks']['test_top1_agree_pct']:.2f}"],
                     ["Logit MSE vs FP32", f"{e['mse']:.3e}"], ["Max abs logit error", f"{e['max_abs_err']:.4f}"],
                     ["SQNR (dB)", f"{e['sqnr_db']:.2f}"], ["Cosine similarity", f"{e['cosine']:.6f}"],
                     ["Integer vs float simulation, max difference (LSB)", r["int_vs_sim_max_lsb"]],
                     ["Integer vs float simulation, exactly equal (%)", f"{r['int_vs_sim_exact_pct']:.2f}"],
                     ["Accumulator type", r["accumulator_dtype"]],
                     ["PyTorch fbgemm INT8 accuracy (%)", f"{fb.get('accuracy', float('nan')):.2f}"],
                     ["Our integer re-execution vs fbgemm, top-1 agreement (%)",
                      f"{fb.get('interpreter_check', {}).get('top1_agree_pct', float('nan')):.2f}"]]
                    + [[f"SQNR after {k} (dB)", f"{v:.2f}"] for k, v in r["layer_sqnr_db"].items()])
        ex = r["example"]
        write_table(os.path.join(tdir, "A4_example_output"),
                    ["Class", "INT8 output", "Dequantized logit", "FP32 logit"],
                    [[i, ex["int8_output"][i], f"{ex['dequantized_logits'][i]:.4f}", f"{ex['fp32_logits'][i]:.4f}"]
                     for i in range(len(ex["int8_output"]))])


def ablation_tables(rows, abl, tdir, model):
    def t(name, header, data):
        if data:
            write_table(os.path.join(tdir, f"ablation_{name}"), header, data)

    t("1_recovery_vs_none", ["Row", "Accuracy before recovery (%)", "Accuracy after recovery (%)", "Gain (pp)"],
      [[ROW_LABELS[k], f"{v[0]['accuracy_no_recovery']:.2f}", f"{v[0]['accuracy']:.2f}",
        f"{v[0]['accuracy'] - v[0]['accuracy_no_recovery']:.2f}"]
       for k, v in rows.items() if 0 in v and v[0].get("accuracy_no_recovery") is not None])
    t("recovery_recipe", ["Recipe", "Distillation", "Validation acc (%)", "Test acc (%)"],
      [[a["mode"], "KD" if a["kd"] else "CE", f"{a['val_acc']:.2f}", f"{a['accuracy']:.2f}"]
       for k, a in sorted(abl.items()) if k.startswith("recovery_")])
    t("oneshot_vs_iterative_75", ["Method", "Schedule", "Validation acc (%)", "Test acc (%)", "Parameter sparsity (%)"],
      [[a["row"], a["schedule"], f"{a['val_acc']:.2f}", f"{a['accuracy']:.2f}", f"{a['sparsity']:.2f}"]
       for k, a in sorted(abl.items()) if k.startswith("schedule_")])
    if model == "tinycnn":
        data = []
        for s in (50, 75):
            if f"layerwise_{s}" in abl and f"unstructured_{s}" in rows:
                data.append([s, f"{rows[f'unstructured_{s}'][0]['accuracy']:.2f}", f"{abl[f'layerwise_{s}']['accuracy']:.2f}"])
        t("2_global_vs_layerwise", ["Sparsity (%)", "Global (%)", "Layer-wise (%)"], data)
    if "structured_50_random" in abl and "structured_50" in rows:
        t("3_l1_vs_random", ["Criterion", "Accuracy before recovery (%)", "Accuracy (%)"],
          [["L1-norm", f"{rows['structured_50'][0]['accuracy_no_recovery']:.2f}", f"{rows['structured_50'][0]['accuracy']:.2f}"],
           ["Random", f"{abl['structured_50_random']['accuracy_no_recovery']:.2f}", f"{abl['structured_50_random']['accuracy']:.2f}"]])
    t("4_kmeans_init", ["Bits", "Initialisation", "Accuracy, no recovery (%)", "Weight MSE"],
      [[a["bits"], a["init"], f"{a['accuracy']:.2f}", f"{a['weight_mse']:.3e}"]
       for k, a in sorted(abl.items()) if k.startswith("kmeans_init_")])
    t("5_6_int8_pytorch", ["Weights", "Observer", "Calibration images", "Accuracy (%)"],
      [["per-channel" if a["per_channel"] else "per-tensor", a["observer"], a["calib_images"], f"{a['accuracy']:.2f}"]
       for k, a in sorted(abl.items(), key=lambda kv: (kv[1].get("per_channel", 0), kv[1].get("observer", ""), kv[1].get("calib_images", 0)))
       if k.startswith("int8_")])
    t("5_6_int8_own_engine", ["Weight scheme", "Range", "Calibration images", "Accuracy (%)", "Storage (bytes)"],
      [[a["scheme"].replace("_", " "), a["method"], a["calib_images"], f"{a['accuracy']:.2f}", a["storage_bytes"]]
       for k, a in sorted(abl.items(), key=lambda kv: (kv[1].get("scheme", ""), kv[1].get("method", ""), kv[1].get("calib_images", 0)))
       if k.startswith("engine_")])
    asym = [a for k, a in abl.items() if k.startswith("engine_per_tensor_asymmetric")]
    if asym:
        a = asym[0]
        write_table(os.path.join(tdir, "A4_weight_zero_points"), ["Tensor", "Scale", "Zero point", "Weight scale", "Weight zero point"],
          [[q["tensor"], f"{q['scale']:.6g}", q["zero_point"],
            f"{q['weight_scale_min']:.4g}" if "weight_scale_min" in q else "-",
            q.get("weight_zero_point_min", "-")] for q in a["qparam_table"]]
          + [["Integer vs simulation, max difference (LSB)", a["int_vs_sim_max_lsb"], "", "", ""],
             ["Test accuracy (%)", f"{a['accuracy']:.2f}", "", "", ""]])
    if "sensitivity" in abl:
        sc = abl["sensitivity"]["scan"]
        sps = list(next(iter(sc.values())).keys())
        t("7_sensitivity", ["Layer"] + [f"{float(s) * 100:.0f}% pruned" for s in sps],
          [[layer] + [f"{v[s]:.2f}" for s in sps] for layer, v in sc.items()])
    if "combined_prune50_kmeans4" in abl:
        a = abl["combined_prune50_kmeans4"]
        t("8_combined", ["Pipeline", "Accuracy (%)", "Size (MB)", "Compression (x)", "Weight sparsity (%)"],
          [["50% pruning + 4-bit k-means", f"{a['accuracy']:.2f}", f"{a['size_mb']:.4f}", f"{a['compression_ratio']:.2f}",
            f"{a['weight_sparsity_pct']:.2f}"]])
    multi = {k: v for k, v in rows.items() if len(v) > 1}
    t("seed_variability", ["Row", "Seeds", "Accuracies (%)", "Mean ± std (%)"],
      [[ROW_LABELS[k], ",".join(str(s) for s in sorted(v)), ", ".join(f"{v[s]['accuracy']:.2f}" for s in sorted(v)),
        fmt_ms(*ms([r["accuracy"] for r in v.values()]), len(v))] for k, v in multi.items() if k in ROW_LABELS])


# ---------------------------------------------------------------- figures
def _series(rows, method):
    xs, m, s, nr = [], [], [], []
    for sp in (25, 50, 75):
        row = f"{method}_{sp}"
        if row in rows:
            accs = [r["accuracy"] for r in rows[row].values()]
            a, d = ms(accs)
            xs.append(sp); m.append(a); s.append(d)
            nr.append(ms([r["accuracy_no_recovery"] for r in rows[row].values()])[0])
    return xs, m, s, nr


def fig_acc_vs_sparsity(rows, fdir, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, c in (("unstructured", BLUE), ("structured", ORANGE)):
        xs, m, s, nr = _series(rows, method)
        if not xs:
            continue
        ax.errorbar(xs, m, yerr=s, color=c, marker="o", capsize=3, label=f"{method}, after recovery")
        ax.plot(xs, nr, color=c, marker="o", linestyle="--", alpha=0.7, label=f"{method}, before recovery")
        ax.annotate(method, (xs[-1], m[-1]), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
    fp = ms([r["accuracy"] for r in rows["fp32"].values()])[0]
    ax.axhline(fp, color=GRAY, linewidth=1)
    ax.annotate(f"FP32 {fp:.1f}%", (25, fp), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8)
    ax.set(xlabel="Target sparsity (%)", ylabel="Test accuracy (%)", title=title, xticks=[25, 50, 75])
    ax.legend(fontsize=8, loc="lower left")
    save(fig, os.path.join(fdir, "accuracy_vs_sparsity.png"))


def fig_acc_vs_bits(rows, fdir, title):
    bits = [b for b in (2, 4, 8) if f"kmeans_{b}" in rows]
    if not bits:
        return
    after = [ms([r["accuracy"] for r in rows[f"kmeans_{b}"].values()]) for b in bits]
    before = [ms([r["accuracy_no_recovery"] for r in rows[f"kmeans_{b}"].values()])[0] for b in bits]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar(bits, [a[0] for a in after], yerr=[a[1] for a in after], color=BLUE, marker="o", capsize=3,
                label="after centroid fine-tuning")
    ax.plot(bits, before, color=BLUE, marker="o", linestyle="--", alpha=0.7, label="before fine-tuning")
    fp = ms([r["accuracy"] for r in rows["fp32"].values()])[0]
    ax.axhline(fp, color=GRAY, linewidth=1)
    ax.annotate(f"FP32 {fp:.1f}%", (bits[0], fp), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8)
    ax.set(xlabel="Bits per weight", ylabel="Test accuracy (%)", title=title, xticks=bits)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, os.path.join(fdir, "accuracy_vs_bits.png"))


def fig_acc_vs_size(rows, fdir, title):
    groups = {"Pruning": (BLUE, "o"), "K-means": (ORANGE, "s"), "INT8": (AQUA, "^"), "FP32": (INK, "D")}
    def grp(row):
        return ("Pruning" if "structured" in row else "K-means" if row.startswith("kmeans")
                else "INT8" if row.startswith("int8") else "FP32")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    seen = set()
    for row in MAIN_ROWS:
        if row not in rows:
            continue
        r0 = rows[row].get(0, next(iter(rows[row].values())))
        acc = ms([r["accuracy"] for r in rows[row].values()])[0]
        g = grp(row)
        c, mk = groups[g]
        ax.scatter(r0["size_mb"], acc, color=c, marker=mk, s=45, edgecolor="white", linewidth=1.5,
                   label=g if g not in seen else None, zorder=3)
        seen.add(g)
        short = row.replace("unstructured_", "U").replace("structured_", "S").replace("kmeans_", "K").replace("int8_", "")
        ax.annotate(short, (r0["size_mb"], acc), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set(xlabel="Model size (MB, log scale)", ylabel="Test accuracy (%)", title=title)
    ax.legend(fontsize=8)
    save(fig, os.path.join(fdir, "accuracy_vs_size.png"))


def fig_latency(rows, fdir, title):
    data = [(ROW_LABELS[r].replace("Linear quantization ", "").replace(" quantization", ""),
             rows[r][0]["latency_ms_cpu"]) for r in MAIN_ROWS
            if r in rows and 0 in rows[r] and rows[r][0].get("latency_ms_cpu") is not None]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(data) + 1))
    names, vals = zip(*data)
    base = data[0][1]
    ax.barh(range(len(vals)), vals, color=BLUE, height=0.6)
    ax.axvline(base, color=GRAY, linewidth=1)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f} ms", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="CPU latency, batch 1 (ms, median)", title=title)
    ax.grid(axis="y", visible=False)
    save(fig, os.path.join(fdir, "latency_cpu.png"))


def fig_per_layer_sparsity(rows, fdir, title):
    if "unstructured_75" not in rows:
        return
    pl = rows["unstructured_75"][0]["sparsity"]["per_layer_sparsity_pct"]
    names, vals = list(pl), list(pl.values())
    fig, ax = plt.subplots(figsize=(max(5, 0.12 * len(names) + 3), 3.8))
    ax.bar(range(len(vals)), vals, color=BLUE, width=0.7)
    ax.axhline(75, color=GRAY, linewidth=1)
    ax.annotate("overall target 75%", (0, 75), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
    if len(names) <= 12:
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    else:
        ax.set_xlabel("Layer index (input -> output)")
    ax.set(ylabel="Weights pruned (%)", title=title, ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    save(fig, os.path.join(fdir, "per_layer_sparsity_75.png"))


def fig_sensitivity(abl, fdir, title):
    if "sensitivity" not in abl:
        return
    sc = abl["sensitivity"]["scan"]
    colors = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (layer, v) in enumerate(sc.items()):
        xs = [float(s) * 100 for s in v]
        ax.plot(xs, list(v.values()), marker="o", color=colors[i % len(colors)], label=layer)
    ax.axhline(abl["sensitivity"]["val_baseline"], color=GRAY, linewidth=1)
    ax.set(xlabel="Weights pruned in this layer only (%)", ylabel="Validation accuracy (%)", title=title)
    ax.legend(fontsize=8)
    save(fig, os.path.join(fdir, "layer_sensitivity.png"))


def fig_weight_hist(rows, ckpt_dir, layer, fdir, title):
    need = ("fp32", "unstructured_50", "kmeans_4")
    if not all(k in rows and 0 in rows[k] for k in need):
        return
    paths = {k: os.path.join(ckpt_dir, "s0", f"{k}.pt") for k in need}
    if not all(os.path.exists(p) for p in paths.values()):
        return
    get = lambda p: dict(torch.load(p, map_location="cpu", weights_only=False).named_modules())[layer].weight.detach().flatten().numpy()
    w0, wp, wk = get(paths["fp32"]), get(paths["unstructured_50"]), get(paths["kmeans_4"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    bins = np.linspace(w0.min(), w0.max(), 80)
    axes[0].hist(w0, bins=bins, color=BLUE); axes[0].set_title("Original (FP32)")
    axes[1].hist(wp[wp != 0], bins=bins, color=BLUE); axes[1].set_title("50% pruned (non-zero weights)")
    axes[2].hist(wk, bins=bins, color=BLUE)
    for c in np.unique(wk):
        axes[2].axvline(c, color=ORANGE, linewidth=0.8)
    axes[2].set_title("4-bit k-means (centroids in orange)")
    for a in axes:
        a.set_xlabel("Weight value"); a.grid(axis="x", visible=False)
    axes[0].set_ylabel("Count")
    fig.suptitle(title, fontsize=11)
    save(fig, os.path.join(fdir, "weight_histograms.png"))


def fig_int8_scatter(res_dir, rows, fdir, title):
    if "int8_int" not in rows or 0 not in rows["int8_int"]:
        return
    p_fp = os.path.join(res_dir, "s0", "preds", "fp32.pt")
    p_q = os.path.join(res_dir, "s0", "preds", "int8_int.pt")
    if not (os.path.exists(p_fp) and os.path.exists(p_q)):
        return
    a = torch.load(p_fp, weights_only=False)["fixed_logits"].flatten().numpy()
    b = torch.load(p_q, weights_only=False)["fixed_logits"].flatten().numpy()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(a, b, s=8, color=BLUE, alpha=0.6, edgecolor="none")
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    ax.plot([lo, hi], [lo, hi], color=GRAY, linewidth=1)
    ax.set(xlabel="FP32 logit", ylabel="INT8 logit (dequantized)", title=title)
    save(fig, os.path.join(fdir, "int8_vs_fp32_logits.png"))
    sq = rows["int8_int"][0].get("layer_sqnr_db")
    if sq:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.bar(list(sq), list(sq.values()), color=BLUE, width=0.6)
        for i, v in enumerate(sq.values()):
            ax.annotate(f"{v:.1f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set(ylabel="SQNR (dB)", title="Signal-to-quantization-noise per layer")
        ax.grid(axis="x", visible=False)
        save(fig, os.path.join(fdir, "int8_layer_sqnr.png"))


def fig_confusion_diff(res_dir, rows, labels, fdir, title):
    cands = [r for r in MAIN_ROWS if r != "fp32" and r in rows and 0 in rows[r]]
    if not cands or labels is None:
        return
    worst = min(cands, key=lambda r: rows[r][0]["accuracy"])
    def cm(row):
        p = torch.load(os.path.join(res_dir, "s0", "preds", f"{row}.pt"), weights_only=False)["preds"]
        m = torch.zeros(10, 10)
        m.index_put_((labels[:p.numel()], p), torch.ones(p.numel()), accumulate=True)
        return (m / m.sum(1, keepdim=True).clamp(min=1) * 100).numpy()
    d = cm(worst) - cm("fp32")
    v = max(abs(d).max(), 1e-6)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(d, cmap="RdBu_r", vmin=-v, vmax=v)  # diverging, neutral midpoint
    classes = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    ax.set_xticks(range(10), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), classes, fontsize=8)
    ax.set(xlabel="Predicted", ylabel="True", title=f"{title}\n{ROW_LABELS[worst]} minus FP32 (percentage points)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, os.path.join(fdir, "confusion_difference.png"))


def fig_feature_maps(rows, ckpt_dir, image, fdir):
    """TinyCNN conv1 feature maps for one test image: FP32, 75% unstructured, INT8 engine."""
    from tinyml import int8_engine
    if not all(k in rows and 0 in rows[k] for k in ("fp32", "unstructured_75", "int8_int")):
        return
    paths = [os.path.join(ckpt_dir, "s0", f) for f in ("fp32.pt", "unstructured_75.pt", "int8_engine_spec.pt")]
    if not all(os.path.exists(p) for p in paths):
        return
    fp = torch.load(paths[0], weights_only=False).eval()
    pr = torch.load(paths[1], weights_only=False).eval()
    spec = torch.load(paths[2], weights_only=False)
    with torch.no_grad():
        f0 = torch.relu(fp.features[0](image))[0]
        f1 = torch.relu(pr.features[0](image))[0]
        _, inter = int8_engine.int_forward(spec, image, return_intermediates=True)
        L = spec[0]
        f2 = int8_engine.dequantize(inter["conv1"], L["S_out"], L["Z_out"])[0].float()
    maps = [("FP32", f0), ("75% unstructured", f1), ("INT8 integer engine", f2)]
    n = min(8, f0.shape[0])
    fig, axes = plt.subplots(3, n + 1, figsize=(1.3 * (n + 1), 4.3))
    for r, (name, f) in enumerate(maps):
        axes[r, 0].imshow(image[0].permute(1, 2, 0).numpy())
        axes[r, 0].set_ylabel(name, fontsize=8)
        for c in range(n):
            axes[r, c + 1].imshow(f[c].numpy(), cmap="Blues")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
    fig.suptitle("First-layer feature maps (first 8 channels) for one test image", fontsize=10)
    save(fig, os.path.join(fdir, "feature_maps_conv1.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["tinycnn", "resnet50"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    base = os.path.join(args.out, "smoke_run") if args.smoke else args.out
    res_dir = os.path.join(base, "results", args.model)
    ckpt_dir = os.path.join(base, "checkpoints", args.model)
    rdir = os.path.join(base, "reports", args.model)
    tdir, fdir = os.path.join(rdir, "tables"), os.path.join(rdir, "figures")
    if os.path.isdir(rdir):
        try:
            shutil.rmtree(rdir)  # generated folder: rebuilt from scratch so no old file survives
        except PermissionError as e:
            raise SystemExit(f"Cannot replace {rdir}: a file in it is open ({e.filename}). "
                             "Close it (Excel, an image viewer) and run this again.")
    rows, fp32 = load_rows(res_dir)
    abl = load_ablations(res_dir, fp32)
    if "fp32" not in rows:
        raise SystemExit(f"No results in {res_dir}. Run run.py first.")
    missing = [ROW_LABELS[r] for r in MAIN_ROWS if r not in rows]
    if missing:
        print("NOTE - rows not computed yet:", "; ".join(missing))
    no_time = [ROW_LABELS[r] for r in MAIN_ROWS if r in rows and 0 in rows[r]
               and rows[r][0].get("latency_ms_cpu") is None]
    if no_time:
        print("NOTE - no inference time yet (run the latency stage last):", "; ".join(no_time))
    name = "TinyCNN" if args.model == "tinycnn" else "ResNet-50"

    main_table(rows, args.model, tdir)
    if args.model == "tinycnn":
        tinycnn_part_a(rows, tdir)
    ablation_tables(rows, abl, tdir, args.model)

    try:
        from tinyml.data import CIFAR10Data
        d = CIFAR10Data(args.data, "cpu", smoke=args.smoke)
        labels = d.y["test"]
        image = d.images("test", 1, "cpu")[0]
    except Exception as e:
        print("test labels unavailable (confusion/feature-map figures skipped):", e)
        labels, image = None, None

    figures = [
        lambda: fig_acc_vs_sparsity(rows, fdir, f"{name}: accuracy vs sparsity"),
        lambda: fig_acc_vs_bits(rows, fdir, f"{name}: k-means accuracy vs bit-width"),
        lambda: fig_acc_vs_size(rows, fdir, f"{name}: accuracy vs model size"),
        lambda: fig_latency(rows, fdir, f"{name}: CPU inference time"),
        lambda: fig_per_layer_sparsity(rows, fdir, f"{name}: per-layer sparsity, global pruning at 75%"),
        lambda: fig_sensitivity(abl, fdir, f"{name}: layer sensitivity to pruning"),
        lambda: fig_weight_hist(rows, ckpt_dir, "classifier.0" if args.model == "tinycnn" else "layer3.0.conv2", fdir,
                                f"{name}: weight distribution of {'fc1' if args.model == 'tinycnn' else 'layer3.0.conv2'}"),
        lambda: fig_int8_scatter(res_dir, rows, fdir, f"{name}: INT8 vs FP32 logits"),
        lambda: fig_confusion_diff(res_dir, rows, labels, fdir, f"{name}: change in confusion"),
    ]
    if args.model == "tinycnn" and image is not None:
        figures.append(lambda: fig_feature_maps(rows, ckpt_dir, image, fdir))
    for make in figures:
        try:
            make()
        except Exception as e:  # one bad figure must not stop the others
            print(f"WARNING - a figure could not be drawn: {type(e).__name__}: {e}")
            plt.close("all")
    print(f"Tables -> {tdir}\nFigures -> {fdir}")


if __name__ == "__main__":
    main()
