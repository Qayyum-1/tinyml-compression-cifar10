"""Run this first:  python check_setup.py
Checks the environment, the GPU, the dataset and data leakage, and measures one ResNet-50
training step on your GPU (memory + speed) so the long runs will not fail half-way."""
import argparse
import hashlib
import os
import platform
import sys
import time

import torch

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"
problems = []


def check(cond, msg, fix=""):
    print(f"{OK if cond else BAD} {msg}")
    if not cond:
        problems.append(f"{msg} -> {fix}")
    return cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cifar10")
    ap.add_argument("--skip-gpu-probe", action="store_true")
    args = ap.parse_args()

    print("=== Software")
    import torchvision
    print(f"       Python {platform.python_version()} | {platform.system()} {platform.release()}")
    print(f"       torch {torch.__version__} | torchvision {torchvision.__version__}")
    check(sys.version_info[:2] == (3, 11), f"Python 3.11 (found {platform.python_version()})",
          "create the environment with: conda create -n tinyml python=3.11 -y")
    import shutil as _sh
    free_gb = _sh.disk_usage(os.path.abspath(".")).free / 1e9
    check(free_gb > 6, f"free disk space {free_gb:.0f} GB (needs about 6 GB for data, checkpoints and results)",
          "free up disk space or move the project to a larger drive")
    check(torch.__version__.startswith("2.5.1"), "PyTorch 2.5.1 (the tested version)",
          "pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124")
    try:
        import torch_pruning as tp
        print(f"       torch-pruning {tp.__version__}")
        check(tp.__version__.startswith("1.6"), "Torch-Pruning 1.6.x", "pip install torch-pruning==1.6.0")
    except ImportError:
        check(False, "Torch-Pruning installed", "pip install torch-pruning==1.6.0")
    for mod in ["torchprofile", "matplotlib", "numpy"]:
        try:
            __import__(mod)
            check(True, f"{mod} installed")
        except ImportError:
            check(False, f"{mod} installed", f"pip install {mod}")
    engines = torch.backends.quantized.supported_engines
    check("x86" in engines or "fbgemm" in engines, f"INT8 CPU backend available {engines}",
          "use the official PyTorch wheel for an x86 CPU")
    a = torch.randint(-127, 127, (64, 300), dtype=torch.int32)
    b = torch.randint(0, 255, (300, 32), dtype=torch.int32)
    try:
        ok = torch.equal((a @ b).long(), a.long() @ b.long())
        check(ok, "INT32 matrix multiply on the CPU is exact")
    except RuntimeError:
        print(f"{WARN} INT32 matmul not supported; the engine falls back to INT64 with an overflow check")

    print("=== GPU")
    if not check(torch.cuda.is_available(), "CUDA available",
                 "install the CUDA build of PyTorch (see README); check the NVIDIA driver with nvidia-smi"):
        cuda = False
    else:
        cuda = True
        p = torch.cuda.get_device_properties(0)
        print(f"       {p.name} | {p.total_memory / 1e9:.1f} GB | compute capability {p.major}.{p.minor}")
        check(p.total_memory > 7e9, "GPU memory >= 8 GB")
        x = torch.randn(4096, 4096, device="cuda")
        for _ in range(3):
            x @ x  # warm-up (cuBLAS initialisation)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            x @ x
        torch.cuda.synchronize()
        print(f"       FP32 matmul ~ {10 * 2 * 4096 ** 3 / (time.time() - t) / 1e12:.1f} TFLOP/s")

    print("=== Dataset and leakage audit")
    folder = os.path.join(args.data, "cifar-10-batches-py")
    tarball = os.path.join(args.data, "cifar-10-python.tar.gz")
    check(os.path.isdir(folder) or os.path.isfile(tarball), f"CIFAR-10 present in {args.data}",
          "download cifar-10-python.tar.gz from https://www.cs.toronto.edu/~kriz/cifar.html "
          f"into {args.data} (it is extracted automatically)")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tinyml.data import CIFAR10Data
    try:
        d = CIFAR10Data(args.data, "cpu")
    except Exception as e:
        check(False, f"CIFAR-10 loads ({type(e).__name__}: {e})",
              "download cifar-10-python.tar.gz manually into the data folder (see README)")
        return finish()
    sizes = d.sizes()
    check(sizes == {"train": 45000, "val": 5000, "test": 10000}, f"split sizes {sizes}")
    check(len(set(d.train_idx.tolist()) & set(d.val_idx.tolist())) == 0, "train and validation indices are disjoint")
    d2 = CIFAR10Data(args.data, "cpu")
    check(torch.equal(d.val_idx, d2.val_idx), "validation split is identical on every run (fixed split seed)")
    counts = torch.bincount(d.y["val"], minlength=10).tolist()
    check(min(counts) > 350, f"validation set covers all classes {counts}")

    def hashes(x):
        return {hashlib.md5(img.numpy().tobytes()).hexdigest() for img in x}
    tr, va, te = hashes(d.x["train"]), hashes(d.x["val"]), hashes(d.x["test"])
    check(len(tr & va) == 0, f"no identical images shared by train and validation ({len(tr & va)})")
    dup = len(tr & te) + len(va & te)
    print(f"{OK if dup == 0 else WARN} identical images shared by the training data and the test set: {dup}")
    if dup:
        print("       (a property of CIFAR-10 itself, the same for every published result;"
              " we report it rather than change the benchmark)")

    if cuda and not args.skip_gpu_probe:
        gpu_probe()

    finish()


def _time(fn, warmup=3, runs=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / runs


def gpu_probe():
    """Measures the real training settings (AMP, channels_last, cuDNN autotune) at three image
    sizes and estimates the hours for the WHOLE ResNet-50 plan at each."""
    print("=== ResNet-50 speed probe (real settings: mixed precision, cuDNN autotune)")
    print("       Plug the laptop in and use the best-performance power mode before this step.")
    from tinyml.configs import CONFIGS
    from tinyml.data import Preprocess
    from tinyml.models import resnet50_cifar
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CONFIGS["resnet50"]
    bs = cfg["batch"]
    steps = 45000 // bs
    E, K, Q = cfg["base_epochs"], cfg["kmeans_epochs"], cfg["qat_epochs"]
    R = cfg["recovery_epochs"]
    n_seed_rows = len(cfg["seed_rows"]) * len(cfg["extra_seeds"])
    # epochs in the plan (distillation assumed on for recovery = the slower case)
    ce_epochs = E + 2 * R                                    # baseline + the two CE recipes
    kd_epochs = 2 * R + 8 * R + 3 * K + (R + K) + n_seed_rows * R  # select KD, prune (+2 iterative), kmeans, ablations, seeds
    fmt = torch.channels_last if cfg["channels_last"] else torch.contiguous_format
    m = resnet50_cifar(pretrained=False).cuda().to(memory_format=fmt).train()
    teacher = resnet50_cifar(pretrained=False).cuda().to(memory_format=fmt).eval()
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda")
    y = torch.randint(0, 10, (bs,), device="cuda")
    results = {}
    for res in (224, 160, 128):
        prep = Preprocess(res, channels_last=cfg["channels_last"])
        x = prep(torch.rand(bs, 3, 32, 32, device="cuda"))
        torch.cuda.reset_peak_memory_stats()

        def step():
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(m(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        def teach():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                teacher(x)

        xe = prep(torch.rand(100, 3, 32, 32, device="cuda"))

        def evaluate():
            with torch.inference_mode():
                m.eval()
                m(xe)
                m.train()

        try:
            t_step, t_teach, t_eval = _time(step), _time(teach), _time(evaluate, 2, 5)
        except torch.cuda.OutOfMemoryError:
            print(f"[WARN] {res}x{res}: batch {bs} does not fit - use --batch 32")
            torch.cuda.empty_cache()
            continue
        peak = torch.cuda.max_memory_allocated() / 1e9
        ep_ce = steps * t_step / 60
        ep_kd = steps * (t_step + t_teach) / 60
        val_pass = 50 * t_eval / 60                       # 5,000 images
        hours = (ce_epochs * (ep_ce + val_pass) + kd_epochs * (ep_kd + val_pass)
                 + 2 * Q * (ep_kd + val_pass)              # QAT: fp32, about twice as slow
                 + 200 * val_pass) / 60                     # test evaluations, sensitivity scan
        cpu_hours = 2.5 * (res / 224) ** 2                  # INT8 calibration/evaluation + timing on the CPU
        results[res] = (ep_ce, ep_kd, hours + cpu_hours, peak)
        print(f"[ OK ] {res}x{res}: {ep_ce:.1f} min/epoch, {ep_kd:.1f} with distillation, peak memory {peak:.1f} GB "
              f"-> whole ResNet-50 plan ~{hours + cpu_hours:.0f} hours")
    del m, teacher, opt
    torch.cuda.empty_cache()
    if results:
        fits = [r for r, v in results.items() if v[2] <= 20]
        if 224 in fits:
            print("       224x224 fits in 20 hours: run as planned.")
        elif fits:
            print(f"       224x224 does not fit in 20 hours. Largest size that fits: {max(fits)}x{max(fits)} "
                  f"(pass --resolution {max(fits)} to EVERY ResNet-50 command), or train on the 80 GB server.")
        else:
            print("[WARN] no size fits in 20 hours locally: train ResNet-50 on the 80 GB server.")


def finish():
    print("=== Summary")
    if problems:
        print("Fix these before running:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("Everything needed is in place. Next: python run.py --model tinycnn --stage all")


if __name__ == "__main__":
    main()
