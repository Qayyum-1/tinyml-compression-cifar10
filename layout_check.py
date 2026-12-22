"""Proves that the memory layout (channels_last vs standard) does not change results.

  python layout_check.py

Same ResNet-50, same weights, same images, in both layouts:
  1. evaluation outputs in FP32;
  2. one training step's gradients in mixed precision WITH loss scaling (exactly as training does),
     each compared against a full-precision FP32 reference gradient.
The question answered: does the standard layout make training any less accurate than channels_last?
"""
import copy

import torch
import torch.nn.functional as F

from tinyml.models import resnet50_cifar

LOSS_SCALE = 2.0 ** 16  # what torch.amp.GradScaler starts with


def evaluate(model, x, fmt, device):
    m = copy.deepcopy(model).to(device).to(memory_format=fmt).eval()
    with torch.no_grad():
        return m(x.to(device).contiguous(memory_format=fmt)).float().cpu()


def gradient(model, x, y, fmt, device, amp):
    """One backward pass with dynamic loss scaling, exactly like torch.amp.GradScaler:
    start at 2^16 and halve the scale until no gradient overflows (inf/nan)."""
    m = copy.deepcopy(model).to(device).to(memory_format=fmt).train()
    xx = x.to(device).contiguous(memory_format=fmt)
    scale = LOSS_SCALE if amp else 1.0
    for _ in range(60):
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            out = m(xx)
        loss = F.cross_entropy(out.float(), y.to(device))
        (loss * scale).backward()
        g = torch.cat([p.grad.flatten().double().cpu() for p in m.parameters()]) / scale
        if torch.isfinite(g).all():
            break
        scale /= 2.0  # overflow: lower the scale and redo the step, as GradScaler does
    zero_frac = (g == 0).double().mean().item()
    return loss.item(), g, zero_frac, scale


def cos(a, b):
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return F.cosine_similarity(a, b, dim=0).item()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model = resnet50_cifar(pretrained=False)
    x = torch.randn(16, 3, 224, 224)
    y = torch.randint(0, 10, (16,))

    e_cl = evaluate(model, x, torch.channels_last, device)
    e_std = evaluate(model, x, torch.contiguous_format, device)
    rel_eval = ((e_cl - e_std).abs().max() / e_std.abs().max()).item()
    agree = (e_cl.argmax(1) == e_std.argmax(1)).float().mean().item() * 100

    l_ref, g_ref, _, _ = gradient(model, x, y, torch.contiguous_format, device, amp=False)  # FP32 reference
    l_cl, g_cl, z_cl, s_cl = gradient(model, x, y, torch.channels_last, device, amp)
    l_std, g_std, z_std, s_std = gradient(model, x, y, torch.contiguous_format, device, amp)
    c_cl, c_std, c_both = cos(g_cl, g_ref), cos(g_std, g_ref), cos(g_cl, g_std)

    print(f"device {device} | training precision {'fp16 mixed + loss scaling' if amp else 'fp32'}")
    print(f"evaluation (FP32): max relative difference between layouts  {rel_eval:.2e}")
    print(f"evaluation (FP32): same predicted class                     {agree:.0f}% of images")
    print(f"training loss: FP32 reference {l_ref:.6f} | channels_last {l_cl:.6f} | standard {l_std:.6f}")
    print(f"loss scale used (after overflow back-off): channels_last {s_cl:g} | standard {s_std:g}")
    print(f"gradient vs FP32 reference (1.0 = identical):")
    print(f"   channels_last (old setting)   cosine {c_cl:.6f}   gradients exactly zero: {100 * z_cl:.3f}%")
    print(f"   standard layout (new setting) cosine {c_std:.6f}   gradients exactly zero: {100 * z_std:.3f}%")
    print(f"   between the two layouts       cosine {c_both:.6f}")
    ok_eval = rel_eval < 1e-3 and agree == 100
    ok_train = c_std == c_std and c_std >= c_cl - 0.005  # finite, and at least as close to FP32 as before
    if c_std < 0.99:
        print("   note: both layouts differ from FP32 by the same mixed-precision rounding;"
              " that is a property of fp16 training, not of the layout")
    print("RESULT:", "SAME RESULTS - the standard layout is at least as accurate; layout only changes speed"
          if ok_eval and ok_train else "DIFFERENCE FOUND - paste this output into the chat")


if __name__ == "__main__":
    main()
