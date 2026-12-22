"""3-minute GPU speed diagnostic for ResNet-50 training (224x224, batch 64, mixed precision).

  python speed_diag.py

Times one training step under different settings and splits it into forward / backward /
optimizer, to find out why training is much slower than inference on this machine.
Nothing is saved; it does not touch your results.
"""
import time

import torch
import torch.nn.functional as F

from tinyml.models import resnet50_cifar


def sync():
    torch.cuda.synchronize()


def measure(channels_last, benchmark, tf32, bs=64, res=224, runs=8):
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    m = resnet50_cifar(pretrained=False).cuda().to(memory_format=fmt).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(bs, 3, res, res, device="cuda").contiguous(memory_format=fmt)
    y = torch.randint(0, 10, (bs,), device="cuda")
    t_f = t_b = t_o = 0.0
    for i in range(3 + runs):
        sync(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x).float(), y)
        sync(); t1 = time.time()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        sync(); t2 = time.time()
        scaler.step(opt)
        scaler.update()
        sync(); t3 = time.time()
        if i >= 3:
            t_f += t1 - t0; t_b += t2 - t1; t_o += t3 - t2
    t_f, t_b, t_o = t_f / runs, t_b / runs, t_o / runs
    step = t_f + t_b + t_o
    del m, opt
    torch.cuda.empty_cache()
    return step, t_f, t_b, t_o, (45000 // bs) * step / 60


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name} | {p.total_memory / 1e9:.1f} GB | torch {torch.__version__} | cuDNN {torch.backends.cudnn.version()}")
    variants = [
        ("current settings (channels_last, autotune, no TF32)", True, True, False),
        ("standard layout (contiguous), autotune, no TF32", False, True, False),
        ("channels_last, NO autotune, no TF32", True, False, False),
        ("standard layout, autotune, TF32 allowed", False, True, True),
        ("channels_last, autotune, TF32 allowed", True, True, True),
    ]
    rows = []
    for name, cl, bm, tf in variants:
        try:
            r = measure(cl, bm, tf)
        except torch.cuda.OutOfMemoryError:
            print(f"{name}: out of memory")
            torch.cuda.empty_cache()
            continue
        rows.append((name, r))
        step, f, b, o, ep = r
        print(f"{name:55s} step {step:.3f}s = fwd {f:.3f} + bwd {b:.3f} + opt {o:.3f} -> {ep:.1f} min/epoch "
              f"({64 / step:.0f} img/s)")
    best = min(rows, key=lambda r: r[1][0])
    print(f"\nFastest: {best[0]} ({best[1][4]:.1f} min/epoch). Paste this whole output into the chat.")


if __name__ == "__main__":
    main()
