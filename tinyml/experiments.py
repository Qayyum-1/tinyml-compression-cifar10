"""Every experiment in the plan. Each row writes results/<model>/s<seed>/<row>.json.

Order of stages (run.py --stage all does this):
  baseline -> select -> prune -> kmeans -> int8 -> ablations -> seeds -> latency
Rows that already exist with the same configuration are skipped (safe to re-run after a crash).
"""
import copy
import hashlib
import json
import os
import time
import uuid

import torch
import torch.nn as nn

from . import fx_quant, int8_engine, metrics
from .data import CIFAR10Data, Preprocess, seed_all
from .int_interpreter import run_integer
from .kmeans import KMeansQuantizer
from .models import TinyCNN, resnet50_cifar, to_flat
from .pruning import (finalize_pruning, iterative_schedule, resnet_structured, sensitivity_scan,
                      tinycnn_structured, tinycnn_widths_for_sparsity, tinycnn_zero_masked,
                      unstructured_prune)
from .train_eval import evaluate, logits_on, train


def train_oom_safe(ctx, model, batch, make_loader, log_tag, **kw):
    """Runs train(); on CUDA out-of-memory restores the weights, halves the batch and retries."""
    state = copy.deepcopy(model.state_dict())
    while True:
        try:
            return train(model, make_loader(batch), ctx.device, **kw)
        except torch.cuda.OutOfMemoryError:
            if batch <= 8:
                raise
            batch //= 2
            ctx.log(f"  OUT OF GPU MEMORY in [{log_tag}] - retrying with batch {batch}")
            model.load_state_dict(state)
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()


class Ctx:
    def __init__(self, model_name, cfg, root, out, device, smoke=False, force=False):
        self.name, self.cfg, self.smoke, self.force = model_name, cfg, smoke, force
        self.device = torch.device(device)
        self.res_dir = os.path.join(out, "results", model_name)
        self.ckpt_dir = os.path.join(out, "checkpoints", model_name)
        self.log_path = os.path.join(out, "logs", f"{model_name}.log")
        for d in (self.res_dir, self.ckpt_dir, os.path.dirname(self.log_path)):
            os.makedirs(d, exist_ok=True)
        self.data = CIFAR10Data(root, self.device, val_size=cfg["val_size"], smoke=smoke)
        self.is_resnet = model_name == "resnet50"
        r = cfg["resolution"]
        self.prep_gpu = Preprocess(r, channels_last=cfg["channels_last"]) if self.is_resnet else None
        self.prep_cpu = Preprocess(r, channels_last=False) if self.is_resnet else None
        self.example = torch.rand(1, 3, r, r) if self.is_resnet else torch.rand(1, 3, 32, 32)
        self._fp32_cache = {}
        self.log(f"=== {model_name} | device {self.device} | smoke={smoke} | data {self.data.sizes()}")

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        print(msg, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    # settings that only affect how fast/how something is measured, never a result value
    NOT_IN_HASH = {"latency_threads", "latency_runs", "latency_warmup", "eval_batch", "cpu_eval_batch"}

    def cfg_hash(self):
        """Fingerprint of every setting that can change a result (training, data, compression).
        Timing and evaluation-batch settings are excluded, so e.g. --threads never invalidates rows."""
        relevant = {k: v for k, v in self.cfg.items() if k not in self.NOT_IN_HASH}
        return hashlib.md5(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:10]

    def row_path(self, seed, row, ablation=False):
        sub = "ablations" if ablation else f"s{seed}"
        return os.path.join(self.res_dir, sub, f"{row}.json")

    def ckpt(self, seed, row, ext="pt"):
        d = os.path.join(self.ckpt_dir, f"s{seed}")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{row}.{ext}")

    def baseline_id(self, base_seed):
        """Unique id of the current FP32 baseline for that seed (None if not trained yet)."""
        p = self.row_path(base_seed, "fp32")
        if not os.path.exists(p):
            return None
        return metrics.load_result(p).get("run_id")

    def done(self, path):
        """A result counts as done only if it was made with the same settings AND from the
        current baseline; otherwise it is recomputed (no stale rows can mix into the tables)."""
        if self.force or not os.path.exists(path):
            return False
        try:
            r = metrics.load_result(path)
        except Exception:
            return False
        if r.get("cfg_hash") != self.cfg_hash() or r.get("smoke") != self.smoke:
            return False
        if r.get("row") == "fp32" and "ablations" not in path:
            return r.get("run_id") is not None
        return r.get("baseline_run_id") == self.baseline_id(r.get("baseline_seed", 0))

    def save(self, path, data):
        data.setdefault("baseline_seed", 0)
        data.update({"cfg_hash": self.cfg_hash(), "smoke": self.smoke, "model": self.name})
        if data.get("row") != "fp32" or "ablations" in path:
            data["baseline_run_id"] = self.baseline_id(data["baseline_seed"])
        metrics.save_result(path, data)

    def loader(self, split, train=False, seed=0, batch=None):
        b = batch or (self.cfg["batch"] if train else self.cfg["eval_batch"])
        return self.data.loader(split, b, shuffle=train, augment=train, seed=seed)

    def test_loader(self, device):
        """Smaller batches when evaluating on the CPU (INT8 models), to keep RAM use low."""
        cpu = torch.device(device).type == "cpu"
        return self.loader("test", batch=self.cfg["cpu_eval_batch"] if cpu else None)

    def base_seed(self, seed):
        # ResNet-50: the extra seeds repeat recovery from the same fine-tuned baseline
        return seed if not self.is_resnet else 0

    # ------------------------------------------------------------------ models
    def new_model(self):
        return resnet50_cifar(pretrained=not self.smoke) if self.is_resnet else TinyCNN()

    def fp32(self, seed):
        s = self.base_seed(seed)
        if s not in self._fp32_cache:
            path = self.ckpt(s, "fp32")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} missing - run the baseline stage first")
            self._fp32_cache[s] = torch.load(path, map_location="cpu", weights_only=False).eval()
        return copy.deepcopy(self._fp32_cache[s])

    def teacher(self, seed):
        t = self.fp32(seed).to(self.device).eval()
        if self.cfg["channels_last"] and self.device.type == "cuda":
            t.to(memory_format=torch.channels_last)
        return t

    def _choice_key(self):
        return {"cfg_hash": self.cfg_hash(), "smoke": self.smoke, "baseline_run_id": self.baseline_id(0)}

    def choices(self):
        """Choices made on the validation set. Ignored (must be re-made) if the settings or the
        baseline changed since they were made."""
        path = os.path.join(self.res_dir, "choices.json")
        c = metrics.load_result(path) if os.path.exists(path) else {}
        if not c or c.get("key") != self._choice_key():
            raise FileNotFoundError("choices.json missing or out of date - run the select stage first")
        return c

    def choices_valid(self):
        try:
            return "recovery" in self.choices()
        except FileNotFoundError:
            return False

    def set_choice(self, **kw):
        path = os.path.join(self.res_dir, "choices.json")
        c = metrics.load_result(path) if os.path.exists(path) else {}
        if c.get("key") != self._choice_key():
            c = {"key": self._choice_key()}
        c.update(kw)
        metrics.save_result(path, c)

    # ------------------------------------------------------------------ training helpers
    def recover(self, model, seed, epochs, choice=None, after_step=None, weight_decay=None,
                tag="recover", batch=None, amp=None, channels_last=None, lr=None, schedule=None):
        choice = choice or self.choices()["recovery"]
        if lr is None:
            lr = self.cfg["base_lr"] if choice["mode"] == "lr_rewind" else 0.1 * self.cfg["base_lr"]
        if schedule is None:
            schedule = "cosine" if choice["mode"] == "lr_rewind" else "constant"
        teacher = self.teacher(seed) if choice["kd"] else None
        seed_all(1000 + seed)
        b0 = batch or self.cfg["batch"]
        hist = train_oom_safe(self, model, b0,
                     lambda b: self.loader("train", train=True, seed=1000 + seed, batch=b), tag,
                     epochs=epochs, lr=lr, schedule=schedule,
                     weight_decay=self.cfg["weight_decay"] if weight_decay is None else weight_decay,
                     momentum=self.cfg["momentum"],
                     preprocess=self.prep_gpu, amp=self.cfg["amp"] if amp is None else amp,
                     teacher=teacher, kd_alpha=self.cfg["kd_alpha"], kd_T=self.cfg["kd_T"],
                     after_step=after_step, val_loader=self.loader("val"), keep_best=True,
                     log=self.log, tag=tag,
                     channels_last=self.cfg["channels_last"] if channels_last is None else channels_last)
        del teacher
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return hist

    # ------------------------------------------------------------------ evaluation of a row
    def evaluate_row(self, seed, row, model=None, forward=None, device=None, preprocess="auto"):
        """Test accuracy, predictions, and output checks against the FP32 model of this seed."""
        device = torch.device(device or self.device)
        if preprocess == "auto":
            preprocess = self.prep_gpu if device.type == "cuda" else self.prep_cpu
        if model is not None:
            model.to(device).eval()
        acc, preds = evaluate(model, self.test_loader(device), device, preprocess, return_preds=True,
                              forward=forward)
        xb, _ = self.data.images("test", self.cfg["fixed_batch_n"], device)
        logits = logits_on(model, xb, device, preprocess, forward)
        pdir = os.path.join(self.res_dir, f"s{seed}", "preds")
        os.makedirs(pdir, exist_ok=True)
        torch.save({"preds": preds, "fixed_logits": logits}, os.path.join(pdir, f"{row}.pt"))
        ref_path = os.path.join(self.res_dir, f"s{self.base_seed(seed)}", "preds", "fp32.pt")
        if row == "fp32":
            checks = metrics.output_checks(logits, logits, preds, preds)
        elif not os.path.exists(ref_path):
            raise FileNotFoundError(f"{ref_path} missing - the FP32 baseline must be evaluated first")
        else:
            ref = torch.load(ref_path, weights_only=False)
            checks = metrics.output_checks(logits, ref["fixed_logits"], preds, ref["preds"])
        return acc, checks

    def val_acc(self, model, device=None, forward=None):
        device = torch.device(device or self.device)
        prep = self.prep_gpu if device.type == "cuda" else self.prep_cpu
        if model is not None:
            model.to(device)
        return evaluate(model, self.loader("val"), device, prep, forward=forward)

    def fp32_size(self, seed):
        return metrics.size_fp32(self.fp32(seed))

    def macs(self, model):
        try:
            from torchprofile import profile_macs
            m = copy.deepcopy(model).cpu().eval()
            ex = self.prep_cpu(self.example) if self.is_resnet else self.example
            return int(profile_macs(m, ex))
        except Exception as e:  # MACs are a nice-to-have, never block a row
            self.log(f"    (MAC count skipped: {e})")
            return None

    def finish_row(self, seed, row, model, size_bytes, extra, t0, kind="float", ckpt_path=None,
                   acc=None, checks=None, acc_no_recovery=None):
        fp32_bytes = self.fp32_size(seed) if row != "fp32" else size_bytes
        if acc is None:
            acc, checks = self.evaluate_row(seed, row, model)
        if ckpt_path is None and model is not None:
            ckpt_path = self.ckpt(seed, row)
            torch.save(copy.deepcopy(model).cpu().to(memory_format=torch.contiguous_format), ckpt_path)
        ref = metrics.load_result(self.row_path(self.base_seed(seed), "fp32")) if row != "fp32" else None
        res = {
            "row": row, "seed": seed, "baseline_seed": self.base_seed(seed),
            "accuracy": acc, "accuracy_drop_pp": (ref["accuracy"] - acc) if ref else 0.0,
            "accuracy_no_recovery": acc_no_recovery,
            "size_bytes": size_bytes, "size_mb": size_bytes / metrics.MB,
            "compression_ratio": fp32_bytes / size_bytes,
            "checks": checks, "checkpoint": ckpt_path, "checkpoint_kind": kind,
            "minutes": round((time.time() - t0) / 60, 2),
        }
        res.update(extra)
        self.save(self.row_path(seed, row), res)
        self.log(f"  -> {row} s{seed}: acc {acc:.2f}% | size {res['size_mb']:.4f} MB | "
                 f"{res['compression_ratio']:.2f}x | agree {checks.get('test_top1_agree_pct', 100):.2f}%")
        return res


# ====================================================================== stages
def stage_baseline(ctx, seeds):
    cfg = ctx.cfg
    for seed in seeds:
        path = ctx.row_path(seed, "fp32")
        if ctx.done(path):
            ctx.log(f"[baseline s{seed}] exists, skipping")
            continue
        t0 = time.time()
        if os.path.exists(path):
            # the old result must not outlive its checkpoint: a crash below then forces a clean retrain
            os.remove(path)
        ctx.log(f"[baseline s{seed}] training {cfg['base_epochs']} epochs")
        seed_all(seed)
        model = ctx.new_model()
        hist = train_oom_safe(ctx, model, cfg["batch"],
                     lambda b: ctx.loader("train", train=True, seed=seed, batch=b), f"fp32 s{seed}",
                     epochs=cfg["base_epochs"], lr=cfg["base_lr"], schedule="cosine", weight_decay=cfg["weight_decay"],
                     momentum=cfg["momentum"], preprocess=ctx.prep_gpu, amp=cfg["amp"],
                     val_loader=ctx.loader("val"), keep_best=True, log=ctx.log, tag=f"fp32 s{seed}",
                     channels_last=cfg["channels_last"])
        model = model.cpu().eval().to(memory_format=torch.contiguous_format)
        torch.save(model, ctx.ckpt(seed, "fp32"))
        ctx._fp32_cache.pop(seed, None)
        extra = {"run_id": uuid.uuid4().hex, "history": hist, "best_val_acc": max(h["val_acc"] for h in hist),
                 "params": metrics.count_params(model), "macs": ctx.macs(model),
                 "sparsity": metrics.sparsity_report(model)}
        if not ctx.is_resnet:
            extra["layer_table"] = tinycnn_layer_table(model)
        ctx.finish_row(seed, "fp32", model.to(ctx.device), metrics.size_fp32(model), extra, t0,
                       ckpt_path=ctx.ckpt(seed, "fp32"))


def tinycnn_layer_table(model):
    rows, x = [], torch.rand(1, 3, 32, 32)
    layers = list(model.features) + [nn.Flatten()] + list(model.classifier)
    with torch.no_grad():
        for layer in layers:
            x = layer(x)
            rows.append({"layer": repr(layer), "output_shape": list(x.shape),
                         "params": sum(p.numel() for p in layer.parameters())})
    return rows


def _split_epochs(epochs, rounds):
    """Spread the SAME total recovery budget over the rounds (fair one-shot vs iterative)."""
    per = [epochs // rounds + (1 if i < epochs % rounds else 0) for i in range(rounds)]
    return [max(1, e) for e in per]


def _unstructured_run(ctx, seed, target, scope, schedule, choice, epochs, tag):
    """Returns (model finalized, acc_no_recovery, val_acc, history). schedule: oneshot|iterative."""
    model = ctx.fp32(seed).to(ctx.device)
    probe = unstructured_prune(copy.deepcopy(model), target, scope)
    acc_nr = evaluate(probe, ctx.loader("test"), ctx.device, ctx.prep_gpu)
    del probe
    steps = [target] if schedule == "oneshot" else iterative_schedule(target, ctx.cfg["iter_rounds"])
    per = [epochs] if schedule == "oneshot" else _split_epochs(epochs, len(steps))
    hist = []
    for i, s in enumerate(steps):
        unstructured_prune(model, s, scope)
        hist += ctx.recover(model, seed, per[i], choice=choice, tag=f"{tag} round {i + 1}/{len(steps)}")
        finalize_pruning(model)
    sp = metrics.sparsity_report(model)
    assert abs(sp["weight_sparsity_pct"] - 100 * target) < 0.5, f"sparsity drifted: {sp['weight_sparsity_pct']}"
    return model, acc_nr, ctx.val_acc(model), hist


def _structured_run(ctx, seed, target, criterion, schedule, choice, epochs, tag):
    model = ctx.fp32(seed)
    p0 = metrics.count_params(model)
    extra = {}
    if ctx.is_resnet:
        probe, ratio = resnet_structured(model, target, p0, ctx.prep_cpu(ctx.example), criterion, seed, log=ctx.log)
        extra["channel_ratio_oneshot"] = ratio
    else:
        w = tinycnn_widths_for_sparsity(target)
        probe, kept = tinycnn_structured(model, w, criterion, seed)
        masked = tinycnn_zero_masked(model, kept)
        xb, _ = ctx.data.images("test", 256, "cpu")
        with torch.no_grad():
            extra["rebuild_max_abs_diff"] = (probe.eval()(xb) - masked.eval()(xb)).abs().max().item()
        assert extra["rebuild_max_abs_diff"] < 1e-4, "structured rebuild does not match the masked model"
        extra["widths"] = list(w)
    acc_nr = evaluate(probe.to(ctx.device), ctx.loader("test"), ctx.device, ctx.prep_gpu)
    steps = [target] if schedule == "oneshot" else iterative_schedule(target, ctx.cfg["iter_rounds"])
    per = [epochs] if schedule == "oneshot" else _split_epochs(epochs, len(steps))
    hist, current = [], model
    if schedule == "oneshot":
        current = probe
        hist += ctx.recover(current, seed, per[0], choice=choice, tag=f"{tag}")
    else:
        del probe
        for i, s in enumerate(steps):
            if ctx.is_resnet:
                current, _ = resnet_structured(current.cpu(), s, p0, ctx.prep_cpu(ctx.example), criterion, seed, log=ctx.log)
            else:
                current, _ = tinycnn_structured(current.cpu(), tinycnn_widths_for_sparsity(s), criterion, seed)
            hist += ctx.recover(current, seed, per[i], choice=choice, tag=f"{tag} round {i + 1}/{len(steps)}")
    current = current.to(ctx.device)
    return current, acc_nr, ctx.val_acc(current), hist, extra


def stage_select(ctx):
    """Chooses the recovery recipe on the VALIDATION set: {fine-tune, LR rewinding} x {CE, KD},
    on unstructured 50% (seed 0). Test accuracy of every option is kept as an ablation.
    Ties go to the simpler recipe (checked in this order: fine-tune CE, fine-tune KD,
    rewinding CE, rewinding KD); likewise one-shot wins a tie against iterative."""
    if ctx.choices_valid() and not ctx.force:
        ctx.log("[select] recovery recipe already chosen, skipping")
        return
    seed, best = 0, None
    for mode in ["finetune", "lr_rewind"]:
        for kd in [False, True]:
            rid = f"recovery_{mode}_{'kd' if kd else 'ce'}"
            ap = ctx.row_path(seed, rid, ablation=True)
            if ctx.done(ap):
                r = metrics.load_result(ap)
            else:
                t0 = time.time()
                ctx.log(f"[select] {rid}")
                choice = {"mode": mode, "kd": kd}
                m, acc_nr, val, hist = _unstructured_run(ctx, seed, 0.5, "global", "oneshot", choice,
                                                         ctx.cfg["recovery_epochs"], rid)
                acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
                r = {"ablation": "recovery recipe", "row": rid, "mode": mode, "kd": kd, "val_acc": val,
                     "accuracy": acc, "accuracy_no_recovery": acc_nr, "history": hist,
                     "minutes": round((time.time() - t0) / 60, 2)}
                ctx.save(ap, r)
            ctx.log(f"    {rid}: val {r['val_acc']:.2f}% test {r['accuracy']:.2f}%")
            if best is None or r["val_acc"] > best[0]:
                best = (r["val_acc"], {"mode": mode, "kd": kd})
    ctx.set_choice(recovery=best[1])
    ctx.log(f"[select] chosen on validation: {best[1]}")


def stage_prune(ctx, seeds, only_rows=None):
    E = ctx.cfg["recovery_epochs"]
    for seed in seeds:
        for method in ["unstructured", "structured"]:
            for s in ctx.cfg["sparsities"]:
                row = f"{method}_{int(s * 100)}"
                if only_rows and row not in only_rows:
                    continue
                path = ctx.row_path(seed, row)
                if ctx.done(path):
                    ctx.log(f"[prune s{seed}] {row} exists, skipping")
                    continue
                t0 = time.time()
                ctx.log(f"[prune s{seed}] {row}")
                schedules = ["oneshot"]
                if s == max(ctx.cfg["sparsities"]):
                    key = f"schedule_{method}_75"
                    ch = ctx.choices().get(key)  # raises if the recipe was not chosen yet
                    schedules = [ch] if ch else ["oneshot", "iterative"]
                cands = {}
                for sch in schedules:
                    if method == "unstructured":
                        m, acc_nr, val, hist = _unstructured_run(ctx, seed, s, "global", sch, None, E, f"{row} {sch}")
                        ex = {}
                    else:
                        m, acc_nr, val, hist, ex = _structured_run(ctx, seed, s, "l1", sch, None, E, f"{row} {sch}")
                    cands[sch] = (val, m, acc_nr, hist, ex)
                    ctx.log(f"    {row} {sch}: val {val:.2f}%")
                if len(cands) > 1:
                    for sch, (val, m, acc_nr, hist, ex) in cands.items():
                        acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
                        ctx.save(ctx.row_path(seed, f"schedule_{method}_75_{sch}", ablation=True),
                                 {"ablation": "one-shot vs iterative", "row": f"{method}_75", "schedule": sch,
                                  "val_acc": val, "accuracy": acc, "accuracy_no_recovery": acc_nr,
                                  "sparsity": metrics.sparsity_vs_original(m, ctx.fp32(seed))["param_sparsity_pct"]})
                    pick = max(cands, key=lambda k: cands[k][0])
                    ctx.set_choice(**{f"schedule_{method}_75": pick})
                    ctx.log(f"    chosen on validation: {pick}")
                else:
                    pick = schedules[0]
                val, m, acc_nr, hist, ex = cands[pick]
                sp = metrics.sparsity_report(m)
                actual = metrics.sparsity_vs_original(m, ctx.fp32(seed))
                if abs(actual["param_sparsity_pct"] - 100 * s) > 2.0:
                    ctx.log(f"  WARNING {row}: actual parameter sparsity {actual['param_sparsity_pct']:.2f}% "
                            f"is more than 2 points from the {100 * s:.0f}% target")
                size = (metrics.size_sparse_bitmask(m) if method == "unstructured" else metrics.size_fp32(m))
                extra = {"method": method, "target_sparsity_pct": 100 * s, "schedule": pick, "val_acc": val,
                         "actual_sparsity": actual, "sparsity": sp, "nonzero_params": actual["nonzero_params"],
                         "params": metrics.count_params(m), "dense_size_mb": metrics.size_fp32(m) / metrics.MB,
                         "history": hist, "macs": ctx.macs(m) if method == "structured" else None}
                extra.update(ex)
                ctx.finish_row(seed, row, m, size, extra, t0, acc_no_recovery=acc_nr)
                del cands
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()


def stage_kmeans(ctx, seeds, only_rows=None):
    for seed in seeds:
        for b in ctx.cfg["kmeans_bits"]:
            row = f"kmeans_{b}"
            if only_rows and row not in only_rows:
                continue
            path = ctx.row_path(seed, row)
            if ctx.done(path):
                ctx.log(f"[kmeans s{seed}] {row} exists, skipping")
                continue
            t0 = time.time()
            ctx.log(f"[kmeans s{seed}] {row}")
            m = ctx.fp32(seed).to(ctx.device)
            q = KMeansQuantizer(m, b, init="linear", seed=seed)
            acc_nr = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
            hist = ctx.recover(m, seed, ctx.cfg["kmeans_epochs"], after_step=q.callback(m), weight_decay=0.0,
                               tag=row)
            q.apply(m, update_centroids=True)  # centroids = restored weights (best epoch on validation)
            st = q.stats(m)
            assert all(v["unique_values"] <= 2 ** b for v in st.values()), "more unique values than centroids"
            size = metrics.size_kmeans(m, q.bits_by_layer())
            extra = {"bits": b, "centroids_per_layer": 2 ** b, "layers": st,
                     "codebook_bytes_total": sum(v["codebook_bytes"] for v in st.values()),
                     "index_bytes_total": sum(v["index_bytes"] for v in st.values()),
                     "unique_values_total": sum(v["unique_values"] for v in st.values()),
                     "val_acc": ctx.val_acc(m), "history": hist}
            torch.save({"centroids": {k: v["centroids"].cpu() for k, v in q.books.items()}},
                       ctx.ckpt(seed, row + "_codebooks"))
            ctx.finish_row(seed, row, m, size, extra, t0, acc_no_recovery=acc_nr)


def _fx_source(ctx, seed):
    m = ctx.fp32(seed)
    return to_flat(m) if not ctx.is_resnet else m


def _chunked(fn, x, bs):
    """Apply fn to x in chunks and concatenate (keeps CPU memory small on a laptop)."""
    return torch.cat([fn(x[i:i + bs]) for i in range(0, x.shape[0], bs)])


def _interpreter_check(ctx, integer):
    """Our integer-only re-execution of PyTorch's INT8 model vs PyTorch's own kernels."""
    xi, _ = ctx.data.images("test", ctx.cfg["interp_n"], "cpu")
    xi = ctx.prep_cpu(xi) if ctx.is_resnet else xi
    bs = 10 if ctx.is_resnet else 500
    with torch.no_grad():
        ours = _chunked(lambda b: run_integer(integer, b), xi, bs)
        theirs = _chunked(integer, xi, bs)
    out_scale = [m for n, m in integer.named_modules() if hasattr(m, "scale")][-1].scale
    res = {"images": int(xi.shape[0]),
           "top1_agree_pct": 100.0 * (ours.argmax(1) == theirs.argmax(1)).float().mean().item(),
           "max_abs_diff_lsb": ((ours - theirs).abs().max() / out_scale).item()}
    ctx.log(f"    our integer re-execution vs PyTorch INT8 kernels: {res}")
    return res


def _engine_report(ctx, fp, spec):
    """All Part A4 numbers for our engine: exactness vs simulation, error vs FP32, per-layer SQNR."""
    xt, yt = ctx.data.images("test", ctx.data.sizes()["test"], "cpu")
    qi = _chunked(lambda b: int8_engine.int_forward(spec, b), xt, 500)
    qs = _chunked(lambda b: int8_engine.sim_forward(spec, b), xt, 500)
    S, Z = spec[-1]["S_out"], spec[-1]["Z_out"]
    deq = int8_engine.dequantize(qi, S, Z)
    acts = {}
    with torch.no_grad():
        ref = _chunked(lambda b: fp(b), xt, 500).double()
        hooks = [mod.register_forward_hook(lambda m_, i_, o_, n=n: acts.__setitem__(n, o_.detach()))
                 for n, mod in {"conv1": fp.features[1], "conv2": fp.features[4],
                                "fc1": fp.classifier[1], "fc2": fp.classifier[2]}.items()]
        fp(xt[:1000])
        for h in hooks:
            h.remove()
    _, inter = int8_engine.int_forward(spec, xt[:1000], return_intermediates=True)
    layer_sqnr = {L["name"]: metrics.error_metrics(
        int8_engine.dequantize(inter[L["name"]], L["S_out"], L["Z_out"]), acts[L["name"]])["sqnr_db"]
        for L in spec}
    return {
        "qparam_table": int8_engine.qparam_table(spec),
        "int_vs_sim_max_lsb": (qi.double() - qs).abs().max().item(),
        "int_vs_sim_exact_pct": 100.0 * (qi.double() == qs).float().mean().item(),
        "error_vs_fp32": metrics.error_metrics(deq, ref),
        "layer_sqnr_db": layer_sqnr,
        "example": {"label": int(yt[0]), "int8_output": qi[0].tolist(), "dequantized_logits": deq[0].tolist(),
                    "fp32_logits": ref[0].tolist(), "output_scale": S, "output_zero_point": Z},
        "accumulator_dtype": "int32",
    }


def stage_int8(ctx, seeds):
    # Every row stored as TorchScript is scored from the reloaded file, i.e. exactly what is
    # shipped and timed. x86 INT8 kernels can pick a different internal path (oneDNN vs FBGEMM,
    # +-1 LSB) for an in-memory model and its reloaded copy, so scoring the file keeps the
    # reported accuracy and the saved model identical.
    """TinyCNN:  int8_ptq = float simulation with our engine's scales/zero points,
                 int8_int = our integer engine (Part A4), int8_fbgemm = PyTorch INT8 (cross-check).
       ResNet-50: int8_ptq = PyTorch reference (simulated) model, int8_int = PyTorch INT8 kernels,
                 both from ONE calibration, plus our integer re-execution as a cross-check.
       Both: int8_qat (extra). Calibration always uses validation images."""
    cfg = ctx.cfg
    cpu = torch.device("cpu")
    fx_quant.set_backend()
    for seed in seeds:
        calib, _ = ctx.data.images("val", cfg["calib_n"], "cpu")
        ex = ctx.prep_cpu(ctx.example) if ctx.is_resnet else ctx.example

        if not ctx.is_resnet:
            fp = ctx.fp32(seed)
            spec = int8_engine.build_spec(fp, int8_engine.calibrate(fp, calib, "minmax"))
            spec_path = ctx.ckpt(seed, "int8_engine_spec")
            torch.save(spec, spec_path)
            S_o, Z_o = spec[-1]["S_out"], spec[-1]["Z_out"]
            for row, fn, kind in [
                ("int8_ptq", lambda x: int8_engine.sim_forward(spec, x).sub(Z_o).mul(S_o).float(), "sim"),
                # integer inference; dequantize only at the very end, to compare with FP32
                ("int8_int", lambda x: int8_engine.dequantize(int8_engine.int_forward(spec, x), S_o, Z_o).float(), "engine"),
            ]:
                if ctx.done(ctx.row_path(seed, row)):
                    continue
                t0 = time.time()
                ctx.log(f"[int8 s{seed}] {row}")
                acc, checks = ctx.evaluate_row(seed, row, None, forward=fn, device=cpu, preprocess=None)
                extra = {"calibration": f"min/max over {cfg['calib_n']} validation images",
                         "weights": "per-channel symmetric int8, activations asymmetric uint8"}
                if row == "int8_ptq":
                    extra["note"] = "float simulation using exactly the scales and zero points of the integer row"
                else:
                    extra.update(_engine_report(ctx, fp, spec))
                    ctx.log(f"    integer vs simulation: max {extra['int_vs_sim_max_lsb']} LSB, "
                            f"exact {extra['int_vs_sim_exact_pct']:.2f}%, SQNR {extra['error_vs_fp32']['sqnr_db']:.1f} dB")
                ctx.finish_row(seed, row, None, int8_engine.storage_bytes(spec), extra, t0, kind=kind,
                               ckpt_path=spec_path, acc=acc, checks=checks)
            if not ctx.done(ctx.row_path(seed, "int8_fbgemm")):
                t0 = time.time()
                ctx.log(f"[int8 s{seed}] PyTorch INT8 cross-check")
                _, integer = fx_quant.ptq(_fx_source(ctx, seed), calib, None)
                ts_path = ctx.ckpt(seed, "int8_fbgemm", "ts")
                fx_quant.save_torchscript(integer, ex, ts_path)
                n_act = sum(1 for n in integer.graph.nodes if n.op == "call_module") + 1
                acc, checks = ctx.evaluate_row(seed, "int8_fbgemm", fx_quant.load_torchscript(ts_path), device=cpu)
                ctx.finish_row(seed, "int8_fbgemm", None, metrics.size_int8_analytic(fp, n_act),
                               {"note": "PyTorch x86/fbgemm INT8 kernels", "qparams": fx_quant.first_layer_qparams(integer),
                                "interpreter_check": _interpreter_check(ctx, integer),
                                "file_size_mb": metrics.file_size(ts_path) / metrics.MB}, t0,
                               kind="torchscript", ckpt_path=ts_path, acc=acc, checks=checks)
        else:
            need = [r for r in ["int8_ptq", "int8_int"] if not ctx.done(ctx.row_path(seed, r))]
            if need:
                t0 = time.time()
                ctx.log(f"[int8 s{seed}] calibrating on {cfg['calib_n']} validation images")
                reference, integer = fx_quant.ptq(_fx_source(ctx, seed), calib, ctx.prep_cpu)
                ts_path = ctx.ckpt(seed, "int8_int", "ts")
                fx_quant.save_torchscript(integer, ex, ts_path)
                n_act = sum(1 for n in integer.graph.nodes if n.op == "call_module") + 1
                size_an = metrics.size_int8_analytic(ctx.fp32(seed), n_act)
                qrows = fx_quant.first_layer_qparams(integer)
                interp = _interpreter_check(ctx, integer)
                acc, checks = ctx.evaluate_row(seed, "int8_ptq", reference, device=cpu)
                ctx.finish_row(seed, "int8_ptq", None, size_an,
                               {"note": "simulated INT8: quantize/dequantize around FP32 ops, same scales as the integer row",
                                "qparams": qrows[:6]}, t0, kind="none", ckpt_path="", acc=acc, checks=checks)
                acc, checks = ctx.evaluate_row(seed, "int8_int", fx_quant.load_torchscript(ts_path), device=cpu)
                ctx.finish_row(seed, "int8_int", None, size_an,
                               {"note": "PyTorch x86/fbgemm INT8 kernels (int8 x int8 -> int32, requantize)",
                                "file_size_mb": metrics.file_size(ts_path) / metrics.MB,
                                "qparams": qrows, "interpreter_check": interp}, t0,
                               kind="torchscript", ckpt_path=ts_path, acc=acc, checks=checks)

        # ---------------- QAT (extra row, both models)
        if not ctx.done(ctx.row_path(seed, "int8_qat")):
            t0 = time.time()
            ctx.log(f"[int8 s{seed}] quantization-aware training")
            prepared = fx_quant.qat_prepare(_fx_source(ctx, seed), ex).to(ctx.device)
            hist = ctx.recover(prepared, seed, cfg["qat_epochs"], tag="int8_qat", batch=cfg["qat_batch"],
                               amp=False, channels_last=False, lr=0.1 * cfg["base_lr"], schedule="cosine")
            integer = fx_quant.qat_convert(prepared)
            ts_path = ctx.ckpt(seed, "int8_qat", "ts")
            fx_quant.save_torchscript(integer, ex, ts_path)
            n_act = sum(1 for n in integer.graph.nodes if n.op == "call_module") + 1
            acc, checks = ctx.evaluate_row(seed, "int8_qat", fx_quant.load_torchscript(ts_path), device=cpu)
            ctx.finish_row(seed, "int8_qat", None, metrics.size_int8_analytic(ctx.fp32(seed), n_act),
                           {"history": hist, "file_size_mb": metrics.file_size(ts_path) / metrics.MB}, t0,
                           kind="torchscript", ckpt_path=ts_path, acc=acc, checks=checks)


# ====================================================================== ablations
def stage_ablations(ctx):
    cfg, seed, cpu = ctx.cfg, 0, torch.device("cpu")
    A = lambda rid: ctx.row_path(seed, rid, ablation=True)

    # 2. global vs layer-wise magnitude pruning (TinyCNN)
    if not ctx.is_resnet:
        for s in [0.5, 0.75]:
            rid = f"layerwise_{int(s * 100)}"
            if ctx.done(A(rid)):
                continue
            ctx.log(f"[ablation] {rid}")
            m, acc_nr, val, _ = _unstructured_run(ctx, seed, s, "layerwise", "oneshot", None,
                                                  cfg["recovery_epochs"], rid)
            acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
            ctx.save(A(rid), {"ablation": "global vs layer-wise", "row": rid, "accuracy": acc, "val_acc": val,
                              "accuracy_no_recovery": acc_nr,
                              "per_layer_sparsity": metrics.sparsity_report(m)["per_layer_sparsity_pct"]})

    # 3. L1 vs random filter selection, structured 50%
    rid = "structured_50_random"
    if not ctx.done(A(rid)):
        ctx.log(f"[ablation] {rid}")
        m, acc_nr, val, _, _ = _structured_run(ctx, seed, 0.5, "random", "oneshot", None,
                                               cfg["recovery_epochs"], rid)
        acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
        ctx.save(A(rid), {"ablation": "L1 vs random filters", "row": rid, "accuracy": acc, "val_acc": val,
                          "accuracy_no_recovery": acc_nr})

    # 4. linear vs random centroid initialisation, no recovery
    for b in [2, 4]:
        for init in ["linear", "random"]:
            rid = f"kmeans_init_{init}_{b}"
            if ctx.done(A(rid)):
                continue
            m = ctx.fp32(seed).to(ctx.device)
            orig = {n: p.detach().clone() for n, p in m.named_parameters()}
            KMeansQuantizer(m, b, init=init, seed=seed)
            mse = sum(((p - orig[n]) ** 2).sum().item() for n, p in m.named_parameters() if p.dim() > 1)
            nw = sum(p.numel() for p in m.parameters() if p.dim() > 1)
            acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
            ctx.save(A(rid), {"ablation": "k-means init", "row": rid, "bits": b, "init": init,
                              "accuracy": acc, "weight_mse": mse / nw})
            ctx.log(f"[ablation] {rid}: {acc:.2f}%")

    # 5 + 6. INT8 granularity and calibration (PyTorch INT8)
    fx_quant.set_backend()
    src = _fx_source(ctx, seed)
    for per_channel in [True, False]:
        for obs in ["histogram", "minmax"]:
            for n in [100, 500, cfg["calib_n"]]:
                if not per_channel and (obs != "histogram" or n != cfg["calib_n"]):
                    continue
                rid = f"int8_{'perchannel' if per_channel else 'pertensor'}_{obs}_{n}"
                if ctx.done(A(rid)):
                    continue
                calib, _ = ctx.data.images("val", n, "cpu")
                _, integer = fx_quant.ptq(src, calib, ctx.prep_cpu, per_channel=per_channel, observer=obs)
                acc = evaluate(integer, ctx.test_loader(cpu), cpu, ctx.prep_cpu)
                ctx.save(A(rid), {"ablation": "INT8 granularity/calibration", "row": rid, "per_channel": per_channel,
                                  "observer": obs, "calib_images": n, "accuracy": acc})
                ctx.log(f"[ablation] {rid}: {acc:.2f}%")

    # 5 + 6 on our own engine (TinyCNN): weight scheme, range method, calibration size
    if not ctx.is_resnet:
        fp = ctx.fp32(seed)
        combos = [("per_channel_symmetric", m, n) for m in ["minmax", "percentile"]
                  for n in [100, 500, cfg["calib_n"]]]
        combos += [("per_tensor_symmetric", "minmax", cfg["calib_n"]),
                   ("per_tensor_asymmetric", "minmax", cfg["calib_n"])]
        for scheme, method, n in combos:
            rid = f"engine_{scheme}_{method}_{n}"
            if ctx.done(A(rid)):
                continue
            calib, _ = ctx.data.images("val", n, "cpu")
            spec = int8_engine.build_spec(fp, int8_engine.calibrate(fp, calib, method), scheme)
            acc = evaluate(None, ctx.test_loader(cpu), cpu, None,
                           forward=lambda x, s=spec: int8_engine.int_forward(s, x))
            res = {"ablation": "own engine weight scheme/calibration", "row": rid, "scheme": scheme,
                   "method": method, "calib_images": n, "accuracy": acc,
                   "storage_bytes": int8_engine.storage_bytes(spec)}
            if scheme == "per_tensor_asymmetric":
                # Jacob et al. 2018 style: zero points on weights AND activations; prove exactness too
                xt, _ = ctx.data.images("test", 2000, "cpu")
                res["int_vs_sim_max_lsb"] = (_chunked(lambda b: int8_engine.int_forward(spec, b), xt, 500).double()
                                             - _chunked(lambda b: int8_engine.sim_forward(spec, b), xt, 500)).abs().max().item()
                res["qparam_table"] = int8_engine.qparam_table(spec)
            ctx.save(A(rid), res)
            ctx.log(f"[ablation] {rid}: {acc:.2f}%")

    # 7. layer sensitivity (validation set, no recovery)
    rid = "sensitivity"
    if not ctx.done(A(rid)):
        ctx.log("[ablation] sensitivity scan")
        m = ctx.fp32(seed).to(ctx.device)
        val_loader = ctx.data.loader("val", cfg["eval_batch"], limit=cfg["sens_val_n"])
        scan = sensitivity_scan(m, cfg["sens_layers"], cfg["sens_sparsities"],
                                lambda mm: evaluate(mm, val_loader, ctx.device, ctx.prep_gpu))
        base = evaluate(m, val_loader, ctx.device, ctx.prep_gpu)
        ctx.save(A(rid), {"ablation": "layer sensitivity", "row": rid, "val_baseline": base, "scan": scan,
                          "val_images": cfg["sens_val_n"]})

    # 8. pruning + k-means combined (Deep Compression style)
    rid = "combined_prune50_kmeans4"
    if not ctx.done(A(rid)):
        src_path = ctx.ckpt(seed, "unstructured_50")
        if not (os.path.exists(src_path) and ctx.done(ctx.row_path(seed, "unstructured_50"))):
            ctx.log("[ablation] combined: needs an up-to-date unstructured_50 row - run the prune stage first; skipping")
        else:
            ctx.log(f"[ablation] {rid}")
            m = torch.load(src_path, map_location="cpu", weights_only=False).to(ctx.device)
            q = KMeansQuantizer(m, 4, init="linear", mask_zeros=True, seed=seed)
            acc_nr = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
            ctx.recover(m, seed, cfg["kmeans_epochs"], after_step=q.callback(m), weight_decay=0.0, tag=rid)
            q.apply(m, update_centroids=True)
            sp = metrics.sparsity_report(m)
            size = metrics.size_kmeans(m, q.bits_by_layer(), sparse_layers=True)
            acc = evaluate(m, ctx.loader("test"), ctx.device, ctx.prep_gpu)
            ctx.save(A(rid), {"ablation": "pruning + k-means", "row": rid, "accuracy": acc,
                              "accuracy_no_recovery": acc_nr, "size_mb": size / metrics.MB,
                              "compression_ratio": ctx.fp32_size(seed) / size,
                              "weight_sparsity_pct": sp["weight_sparsity_pct"]})


def stage_seeds(ctx):
    """ResNet-50 only: repeat three representative rows with extra seeds (same baseline)."""
    if not ctx.is_resnet:
        return
    extra = ctx.cfg["extra_seeds"]
    rows = ctx.cfg["seed_rows"]
    stage_prune(ctx, extra, only_rows=[r for r in rows if r.startswith(("unstructured", "structured"))])
    stage_kmeans(ctx, extra, only_rows=[r for r in rows if r.startswith("kmeans")])


# ====================================================================== latency (one sitting)
def stage_latency(ctx):
    cfg = ctx.cfg
    seed = 0
    ex = ctx.prep_cpu(ctx.example) if ctx.is_resnet else ctx.example
    fx_quant.set_backend()
    rows = sorted(f[:-5] for f in os.listdir(os.path.join(ctx.res_dir, f"s{seed}")) if f.endswith(".json"))
    ctx.log(f"[latency] CPU, batch 1, {cfg['latency_threads']} threads, median of {cfg['latency_runs']} runs")
    for row in rows:
        path = ctx.row_path(seed, row)
        if not ctx.done(path) and not ctx.force:
            ctx.log(f"  {row}: out of date (older baseline or settings) - not timed; rerun its stage")
            continue
        r = metrics.load_result(path)
        kind, ck = r.get("checkpoint_kind"), r.get("checkpoint")
        if kind == "none" or not ck:
            # simulated PTQ has no deployable artefact; it runs float ops plus quant/dequant steps
            fx_ref, _ = fx_quant.ptq(_fx_source(ctx, seed), ctx.data.images("val", 64, "cpu")[0], ctx.prep_cpu)
            fn = fx_ref
        elif kind == "torchscript":
            fn = fx_quant.load_torchscript(ck)
        elif kind == "engine":
            spec = torch.load(ck, weights_only=False)
            fn = lambda x, s=spec: int8_engine.int_forward(s, x)
        elif kind == "sim":
            spec = torch.load(ck, weights_only=False)
            fn = lambda x, s=spec: int8_engine.sim_forward(s, x)
        else:
            fn = torch.load(ck, map_location="cpu", weights_only=False).eval()
            fn = fn.to(memory_format=torch.contiguous_format)  # same layout for every float row
        runs = cfg["latency_runs"] if kind != "engine" else max(10, cfg["latency_runs"] // 5)
        cpu_ms = metrics.cpu_latency_ms(fn, ex, cfg["latency_threads"], cfg["latency_warmup"], runs)
        upd = {"latency_ms_cpu": cpu_ms, "latency_threads": cfg["latency_threads"]}
        if kind == "float" and ctx.device.type == "cuda":
            gm = copy.deepcopy(fn).to(ctx.device)
            upd["latency_ms_gpu"] = metrics.gpu_latency_ms(gm, ex.to(ctx.device), cfg["latency_warmup"], runs)
        metrics.update_result(path, **upd)
        ctx.log(f"  {row}: CPU {cpu_ms:.3f} ms" + (f", GPU {upd['latency_ms_gpu']:.3f} ms" if "latency_ms_gpu" in upd else ""))
