"""Training (with optional knowledge distillation) and evaluation loops."""
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, y, alpha, T):
    """Hinton et al. 2015: (1 - alpha) * CE(labels) + alpha * T^2 * KL(teacher_T || student_T)."""
    ce = F.cross_entropy(student_logits, y)
    kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean") * (T * T)
    return (1.0 - alpha) * ce + alpha * kl


@torch.inference_mode()
def evaluate(model, loader, device, preprocess=None, return_preds=False, forward=None):
    """Top-1 accuracy (%) in FP32 (no autocast), so float rows are measured at full precision.
    `forward` lets a plain function (our integer engine) be evaluated the same way."""
    device = torch.device(device)
    if isinstance(model, nn.Module):
        model.eval()
    correct, total, preds = 0, 0, []
    for x, y in loader:
        # non_blocking only for host -> GPU copies. A GPU -> CPU copy with non_blocking=True
        # can be read before it has finished (INT8 models run on the CPU while the data lives
        # on the GPU), which silently corrupts images and labels.
        nb = device.type == "cuda"
        x, y = x.to(device, non_blocking=nb), y.to(device, non_blocking=nb)
        if forward is not None:
            out = forward(x)
        else:
            out = model(preprocess(x) if preprocess is not None else x)
        p = out.argmax(1)
        correct += (p == y).sum().item()
        total += y.numel()
        if return_preds:
            preds.append(p.cpu())
    acc = 100.0 * correct / max(total, 1)
    return (acc, torch.cat(preds)) if return_preds else acc


@torch.inference_mode()
def logits_on(model, x, device, preprocess=None, forward=None):
    device = torch.device(device)
    x = x.to(device)
    if forward is not None:
        return forward(x).float().cpu()
    model.eval()
    return model(preprocess(x) if preprocess is not None else x).float().cpu()


def train(model, loader, device, epochs, lr, schedule="cosine", weight_decay=5e-4, momentum=0.9,
          preprocess=None, amp=False, teacher=None, kd_alpha=0.9, kd_T=4.0, after_step=None,
          val_loader=None, keep_best=False, log=print, tag="", channels_last=False):
    """SGD training.

    schedule: "cosine"   - cosine from lr to 0 over all steps (stepped per batch, T_max = all steps)
              "constant" - fixed lr (classic small-LR fine-tuning)
    teacher:  if given, the loss is knowledge distillation from the teacher's logits.
    after_step: called after every optimizer step (re-apply k-means codebook, etc.).
    keep_best: restore the weights with the best validation accuracy (validation, never test).
    """
    device = torch.device(device)
    model.to(device)
    if channels_last and device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    if teacher is not None:
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
             if schedule == "cosine" else None)
    use_amp = bool(amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_acc, best_state, history = -1.0, None, []
    if keep_best and val_loader is not None:
        # the starting point counts as a candidate: training can never return something worse
        start = evaluate(model, val_loader, device, preprocess)
        best_acc, best_state = start, copy.deepcopy(model.state_dict())
        history.append({"epoch": 0, "val_acc": start})
        log(f"  [{tag}] start val {start:.2f}%")
    bad_steps = 0
    for ep in range(epochs):
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for x, y in loader:
            nb = torch.device(device).type == "cuda"  # see evaluate(): never async into CPU memory
            x, y = x.to(device, non_blocking=nb), y.to(device, non_blocking=nb)
            if preprocess is not None:
                x = preprocess(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    loss = kd_loss(out.float(), t_out.float(), y, kd_alpha, kd_T)
                else:
                    loss = F.cross_entropy(out.float(), y)
            if not torch.isfinite(loss):
                # a rare fp16 overflow is skipped (as GradScaler does); a persistent one is a real problem
                bad_steps += 1
                if bad_steps > 20:
                    raise FloatingPointError(f"{tag}: loss is {loss.item()} for 20+ steps - lower the learning rate")
                continue
            bad_steps = 0
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            if after_step is not None:
                with torch.no_grad():
                    after_step()
            run_loss += loss.item() * y.numel()
            seen += y.numel()
        rec = {"epoch": ep + 1, "train_loss": run_loss / max(seen, 1), "sec": round(time.time() - t0, 1)}
        if val_loader is not None:
            rec["val_acc"] = evaluate(model, val_loader, device, preprocess)
            if keep_best and rec["val_acc"] > best_acc:
                best_acc = rec["val_acc"]
                best_state = copy.deepcopy(model.state_dict())
        history.append(rec)
        log(f"  [{tag}] epoch {ep + 1}/{epochs} loss {rec['train_loss']:.4f}"
            + (f" val {rec['val_acc']:.2f}%" if "val_acc" in rec else "") + f" ({rec['sec']}s)")
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
        trained = [h["val_acc"] for h in history if h["epoch"] > 0]
        if history and history[0]["epoch"] == 0 and trained and max(trained) <= history[0]["val_acc"]:
            log(f"  WARNING [{tag}]: training never beat the starting validation accuracy "
                f"({history[0]['val_acc']:.2f}%); kept the starting weights. Consider a lower learning rate.")
    return history
