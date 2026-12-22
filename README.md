# TinyML compression project: TinyCNN and ResNet-50 on CIFAR-10

This code produces every number, table and figure for the project: Part A (TinyCNN) and
Part B (ResNet-50), the ablation studies, and the report assets. It is written for Windows +
Anaconda + an RTX 4060 (8 GB), and it was tested end to end on PyTorch 2.5.1.

## What is in this repository

- The code: `run.py`, the `tinyml\` package and the helper scripts.
- The results of our runs: `results\<model>\` has one JSON file per row, `reports\<model>\tables\`
  and `reports\<model>\figures\` have the tables and figures for the report, and `logs\` has the
  run logs. The two main tables are `reports\tinycnn\tables\main_table.md` (Part A) and
  `reports\resnet50\tables\main_table.md` (Part B).
- Not included: the CIFAR-10 dataset (download it as in step 1) and the saved models in
  `checkpoints\` (about 1.3 GB, too big for GitHub). The real runs in step 3 recreate them.
  `verify_results.py --recompute` and the diagnostic scripts in section 3c read those saved
  models, so do the real runs first.

## 1. Set up (once, in Anaconda Prompt)

```
conda create -n tinyml python=3.11 -y
conda activate tinyml
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Get CIFAR-10. The automatic download is slow, so download it in a browser instead:
1. Download `cifar-10-python.tar.gz` from https://www.cs.toronto.edu/~kriz/cifar.html
2. Put it in `data\cifar10\` inside this folder. The code extracts it the first time it runs.

Then check everything:

```
python check_setup.py
```

It checks the versions, the GPU and the integer maths. It audits the data split for leakage, then runs a
ResNet-50 training step on your GPU and tells you the memory use and the expected time per epoch.
Fix anything marked `[FAIL]` before going on.

## 2. Quick tests (do these before the real runs)

```
python verify_results.py --unit
python run.py --model tinycnn --stage all --smoke
python run.py --model resnet50 --stage all --smoke
python verify_results.py --model tinycnn --smoke --recompute
python verify_results.py --model resnet50 --smoke --recompute
python make_report_assets.py --model tinycnn --smoke
```

`verify_results.py --unit` tests every component on its own: pruning, k-means, the integer
engine, data split, augmentation and training rules. It runs 45 checks in about 2 minutes,
and every one must say PASS.

These run every stage on a tiny fake dataset, on your GPU, and write to `smoke_run\`. They take a
few minutes each. They prove the whole pipeline works on your machine, including the GPU code
paths, before any long run. Their accuracies mean nothing.

## 3. The real runs

Run these in order. Every command can be stopped and run again: finished rows are skipped.

| Step | Command | Time measured on our RTX 4060 laptop |
| --- | --- | --- |
| 1 | `python run.py --model tinycnn --stage all` | 14 minutes (3 seeds, all ablations) |
| 2 | `python make_report_assets.py --model tinycnn` | 1 minute |
| 3 | `python run.py --model resnet50 --stage baseline` | 24 minutes |
| 4 | `python run.py --model resnet50 --stage select` | 57 minutes |
| 5 | `python run.py --model resnet50 --stage prune` | 86 minutes |
| 6 | `python run.py --model resnet50 --stage kmeans` | 28 minutes |
| 7 | `python run.py --model resnet50 --stage int8` | 34 minutes (mostly CPU) |
| 8 | `python run.py --model resnet50 --stage ablations` | 42 minutes |
| 9 | `python run.py --model resnet50 --stage seeds` | 62 minutes |
| 10 | `python run.py --model resnet50 --stage latency` | 3 minutes |
| 11 | `python make_report_assets.py --model resnet50` | 1 minute |

`--stage all` runs steps 3-10 in one go; on our laptop that took 5.6 hours. Every stage writes a
log to `logs\<model>.log`.

Before the latency stage: plug the laptop in, use the best-performance power mode, and close
other programs. Every row is timed in that one sitting, on the same CPU with the same 4 threads.
`--stage all` times at the very end of a long run, possibly while the laptop is in use. So when
all runs are finished, re-time every row once with the laptop idle (this never retrains):

```
python run.py --model tinycnn --stage latency --force
python run.py --model resnet50 --stage latency --force
```

Useful options:
- `--threads 6`: CPU threads for the latency stage (default 4). It only affects timing; use one
  number for the whole latency stage.
- `--resolution 160`: if ResNet-50 is too slow. Decide this BEFORE the ResNet-50 baseline and pass
  it to every ResNet-50 command. Changing it later makes every ResNet-50 row recompute.
- `--batch 32`: only if `check_setup.py` says batch 64 does not fit. Decide it before the first
  ResNet-50 command and pass it every time; changing it later makes rows recompute. (A rare
  out-of-memory error during a run is handled anyway: that run halves its batch and retries.)
- `--force`: recompute rows even if results exist. Rarely needed.

**For long and overnight runs on Windows:**
- **Do not click inside the Anaconda Prompt window while a run is going.** Windows "QuickEdit"
  then pauses the program silently until you press a key. If the window title starts with
  "Select", press Esc and the run continues.
- **Stop the laptop from sleeping:** in Settings > System > Power (called "Power & battery" on
  Windows 11, "Power & sleep" on Windows 10), set sleep when plugged in to Never.
- **Pause Windows Update for a week**, so it does not restart the laptop overnight.
- If a run is interrupted anyway, run the same command again. It continues from the last
  finished row.

## 3b. Check the results before writing the report

```
python verify_results.py --model tinycnn --recompute
python verify_results.py --model resnet50 --recompute
```

This audits every saved result:
- every row and number the brief asks for is present;
- every row comes from the current baseline;
- drops, sizes and ratios add up;
- every choice was made on validation;
- every row has its timing.

With `--recompute` it also re-measures accuracy, size and sparsity from the saved models with
a separate evaluation loop. FAIL means something must be fixed. WARN means a number worth a
second look. `--recompute` needs the saved models in `checkpoints\`, which are not in this
repository, so run step 3 first. On our results the audits gave 207 PASS for TinyCNN and
133 PASS for ResNet-50, with no FAIL or WARN.

## 3c. Diagnostic scripts

You don't need these to produce the results. Each one answers a question that came up during
the project, and none of them changes any result.

| Script | What it shows | Needs |
| --- | --- | --- |
| `python speed_diag.py` | Times one ResNet-50 training step with five GPU settings (memory layout, cuDNN autotune, TF32). On our Windows setup the channels_last layout was about 7x slower, so the code uses the standard layout. | GPU |
| `python layout_check.py` | The two memory layouts give the same predictions and the same gradients, so the layout only changes speed. | GPU |
| `python diag_inputs.py` | Why images are turned into floats with a lookup table: dividing by 255 on the GPU and on the CPU gives slightly different numbers, and that changed INT8 results. | GPU, the smoke results from section 2 |
| `python diag_bn.py` | Why k-means and structured pruning drop ResNet-50 to about 10% before recovery. Re-estimating only the BatchNorm statistics brings 8-bit k-means back to about 97%. | The saved ResNet-50 model |
| `python diag_zero.py` | The cause: k-means gives near-zero filters a small non-zero value, and BatchNorm amplifies it. With one centroid pinned at exactly 0, 8-bit k-means keeps 98% with no retraining. | The saved ResNet-50 model |

Our outputs of the last two are in `reports\resnet50\diag_bn.txt` and
`reports\resnet50\diag_zero.txt`. Both use validation images only.

## 4. What the outputs answer

All in `reports\<model>\` after `make_report_assets.py`.

| Rubric item | File |
| --- | --- |
| A1 baseline: shapes, parameters, size, time | `tables\A1_layers`, `tables\A1_summary` |
| A2 pruning: actual sparsity, non-zeros, size, correctness | `tables\A2_pruning` |
| A3 k-means: centroids, unique weights, codebook, index storage, size, ratio, correctness | `tables\A3_kmeans`, `tables\A3_kmeans_per_layer` |
| A4 integer INT8: scale, zero point, output tensor, error, correctness | `tables\A4_scales_zero_points`, `tables\A4_example_output`, `tables\A4_errors_and_checks`, `tables\A4_weight_zero_points` |
| Part B table | `reports\resnet50\tables\main_table` (also built for TinyCNN) |
| Ablations | `tables\ablation_*` |
| Figures | `figures\*.png` |

Raw numbers for every row are in `results\<model>\s<seed>\<row>.json`.

## 5. How the results are kept honest

- **Fixed splits.** Validation is 5,000 images from the CIFAR-10 training set. It uses the same
  split seed in every run and is never trained on. Test is the official 10,000 images.
  `check_setup.py` checks that train and validation never overlap.
- **The test set is only for reporting.** Everything that is chosen uses the validation set:
  best epoch, recovery recipe, one-shot vs iterative at 75%, INT8 calibration images,
  sensitivity scan.
- **The same inputs for every model.** ResNet-50 preprocessing (resize to 224, ImageNet
  normalisation) is outside the model, so every compressed model sees identical images.
- **Pure FP32 accuracy.** TF32 is switched off, so the FP32 rows are measured at full precision.
- **No stale results.** Every result remembers which baseline it came from and the settings it was
  made with. If a baseline is retrained or a setting changes, every result that depends on it is
  recomputed, and the validation-based choices are re-made.
- **Recovery can't make a model worse.** Each recovery run keeps its best epoch by validation
  accuracy, and that includes the starting point. The log warns when training didn't help.
- **Actual sparsity is measured against the original FP32 model**, for both unstructured pruning
  (zeros inside same-size layers) and structured pruning (smaller layers).
- **Fair budgets.** Both pruning methods get the same recovery epochs, and one-shot and iterative
  pruning get the same total epochs.
- **Fair timing.** Every float model is stored in the same memory layout before it is timed.
- **Sparsity is checked after training.** The run stops if a pruned model's sparsity drifted
  during recovery. After k-means, every layer is checked for at most 2^b unique values.
- **Correctness checks on every row:** output shape, no NaN or Inf, top-1 agreement with
  FP32 on the full test set, and logit error on a fixed batch.
- **The integer maths is verified twice.** Our INT8 engine matches a float simulation with the same scales.
  A second integer-only re-execution of PyTorch's INT8 model also matches PyTorch's own kernels.
- **One machine for all timing.** Every latency comes from one CPU, in one sitting.

One caveat to state in the report: CIFAR-10 contains a few test images that are near-duplicates of
training images. This is a property of the dataset, the same for every published CIFAR-10 result.
`check_setup.py` counts exact duplicates.

## 6. Methods (what each stage does)

- **baseline**: TinyCNN trained from scratch (60 epochs, 3 seeds). ResNet-50 fine-tuned from
  ImageNet weights (10 epochs, mixed precision).
- **select**: tries four recovery recipes on unstructured 50% pruning and keeps the best on
  validation. The recipes are fine-tuning (constant LR) or learning-rate rewinding (cosine from the
  base LR, Renda et al. 2020), each with or without knowledge distillation from the FP32 model
  (Hinton et al. 2015, T = 4, alpha = 0.9).
- **prune**: two methods at 25/50/75% sparsity.
  - Global magnitude pruning, unstructured.
  - L1-norm filter pruning, structured (Li et al. 2017); Torch-Pruning/DepGraph for ResNet-50.
  - At 75%, both one-shot and 3-round iterative pruning are run, and validation picks between them.
- **kmeans**: per-layer k-means with linear initialisation and centroid fine-tuning (Han et al.
  2016).
- **int8**: a simulated PTQ row and an integer-arithmetic row built from the SAME scales and zero
  points, plus a QAT row.
  - TinyCNN: the integer row is our own engine: zero points, INT32 bias and accumulation,
    fixed-point requantization (Jacob et al. 2018). PyTorch's INT8 model is run as a cross-check.
  - ResNet-50: PyTorch x86 INT8 kernels, checked against our own integer-only re-execution.
- **ablations**:
  - global vs layer-wise pruning;
  - L1 vs random filters;
  - linear vs random k-means initialisation;
  - weight scheme: per-channel symmetric, per-tensor symmetric, and per-tensor asymmetric with a
    weight zero point (the original Jacob et al. scheme, so zero points are handled on both inputs);
  - calibration size and observer;
  - layer sensitivity;
  - pruning followed by k-means.
- **seeds**: ResNet-50 rows unstructured 50%, structured 50% and 4-bit k-means repeated with
  2 more seeds.
- **latency**: CPU time for every row, batch 1, median of many runs. Float rows also get a
  GPU time.

## 7. If something goes wrong

| Problem | Fix |
| --- | --- |
| `CUDA is not available` | Reinstall PyTorch with the `--index-url .../cu124` line; check `nvidia-smi` works |
| Out of GPU memory | Handled automatically; or pass `--batch 32` |
| Very slow ResNet-50 epochs | Check `check_setup.py` output; use `--resolution 160` for all ResNet-50 stages, or the 80 GB server for the training stages (then do `int8` and `latency` on the laptop) |
| A stage crashed | Run the same command again; it continues from the last finished row |
| `choices.json missing or out of date` | Run the `select` stage (or `--stage all`); it happens after a baseline is retrained |
| You retrained a baseline by mistake | Nothing breaks: dependent rows are recomputed automatically on the next run |
| You changed a setting in `tinyml\configs.py` | Rows made with old settings are recomputed automatically |
