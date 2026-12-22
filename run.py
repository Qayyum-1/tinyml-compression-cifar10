"""Runs the whole project, or one stage at a time. Safe to re-run: finished rows are skipped.

Examples (Anaconda Prompt, inside the project folder):
  python run.py --model tinycnn --stage all
  python run.py --model resnet50 --stage baseline
  python run.py --model resnet50 --stage all
  python run.py --model tinycnn --stage all --smoke      (2-minute test on fake data)
"""
import argparse
import os
import sys
import time

import torch

from tinyml import experiments as E
from tinyml.configs import CONFIGS, SMOKE_OVERRIDES

STAGES = ["baseline", "select", "prune", "kmeans", "int8", "ablations", "seeds", "latency"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CONFIGS), required=True)
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--data", default="data/cifar10", help="folder holding cifar-10-batches-py")
    ap.add_argument("--out", default=".", help="where results/, checkpoints/ and logs/ go")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="tiny fake-data run to test the pipeline")
    ap.add_argument("--force", action="store_true", help="recompute rows even if results exist")
    ap.add_argument("--batch", type=int, help="override training batch size (e.g. 32 if out of memory)")
    ap.add_argument("--resolution", type=int, help="override ResNet-50 input size (default 224)")
    ap.add_argument("--threads", type=int, help="CPU threads for latency (default 4)")
    args = ap.parse_args()

    cfg = dict(CONFIGS[args.model])
    if args.smoke:
        cfg.update(SMOKE_OVERRIDES[args.model])
    if args.batch:
        cfg["batch"] = args.batch
    if args.resolution:
        cfg["resolution"] = args.resolution
    if args.threads:
        cfg["latency_threads"] = args.threads

    if args.device == "cuda":
        if not torch.cuda.is_available():
            sys.exit("CUDA is not available. Check the PyTorch install (see README).")
        torch.backends.cudnn.benchmark = True
    # FP32 accuracy is measured in true FP32: no TF32 shortcuts in matmuls or convolutions
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    out = args.out if not args.smoke else os.path.join(args.out, "smoke_run")
    ctx = E.Ctx(args.model, cfg, args.data, out, args.device, smoke=args.smoke, force=args.force)
    seeds = cfg["seeds"]
    stages = STAGES if args.stage == "all" else [args.stage]
    t0 = time.time()
    for st in stages:
        ts = time.time()
        ctx.log(f"##### stage {st}")
        if st == "baseline":
            E.stage_baseline(ctx, seeds)
        elif st == "select":
            E.stage_select(ctx)
        elif st == "prune":
            E.stage_prune(ctx, seeds)
        elif st == "kmeans":
            E.stage_kmeans(ctx, seeds)
        elif st == "int8":
            E.stage_int8(ctx, seeds)
        elif st == "ablations":
            E.stage_ablations(ctx)
        elif st == "seeds":
            E.stage_seeds(ctx)
        elif st == "latency":
            E.stage_latency(ctx)
        ctx.log(f"##### stage {st} done in {(time.time() - ts) / 60:.1f} min")
    ctx.log(f"All requested stages finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
