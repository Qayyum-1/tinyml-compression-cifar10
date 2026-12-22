"""PyTorch INT8 (x86 / fbgemm backend): post-training quantization and quantization-aware training.

convert_to_reference_fx -> "INT8 (PTQ)" row: quantize/dequantize around float ops (simulated).
convert_fx             -> "INT8 (integer arithmetic)" row: real int8 x int8 -> int32 kernels.
Both come from the same calibrated model, so they share every scale and zero point.
INT8 models run on the CPU only (that is where PyTorch's INT8 kernels exist).
"""
import copy

import torch
from torch.ao.quantization import QConfig, QConfigMapping, get_default_qat_qconfig_mapping
from torch.ao.quantization.observer import (HistogramObserver, MinMaxObserver,
                                            PerChannelMinMaxObserver)
from torch.ao.quantization.quantize_fx import (convert_fx, convert_to_reference_fx, prepare_fx,
                                               prepare_qat_fx)

BACKEND = "x86"


def set_backend():
    torch.backends.quantized.engine = BACKEND


def qconfig_mapping(per_channel=True, observer="histogram"):
    """Activations: per-tensor affine quint8 (reduce_range=True, as the x86 backend requires).
    Weights: symmetric qint8, per output channel (default) or per tensor (ablation)."""
    act = (HistogramObserver if observer == "histogram" else MinMaxObserver).with_args(
        dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=True)
    if per_channel:
        wt = PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
    else:
        wt = MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    return QConfigMapping().set_global(QConfig(activation=act, weight=wt))


@torch.no_grad()
def ptq(model_fp32, calib_images, preprocess=None, per_channel=True, observer="histogram", batch=64):
    """calib_images: float [0, 1] CPU tensor from the VALIDATION split."""
    set_backend()
    m = copy.deepcopy(model_fp32).cpu().eval()
    ex = calib_images[:1]
    ex = preprocess(ex) if preprocess is not None else ex
    prepared = prepare_fx(m, qconfig_mapping(per_channel, observer), example_inputs=(ex,))
    for i in range(0, calib_images.shape[0], batch):
        x = calib_images[i:i + batch]
        prepared(preprocess(x) if preprocess is not None else x)
    reference = convert_to_reference_fx(copy.deepcopy(prepared))
    integer = convert_fx(prepared)
    return reference.eval(), integer.eval()


def qat_prepare(model_fp32, example):
    """Fake-quantized copy for training (x86 QAT defaults: per-channel weights). Train on GPU."""
    set_backend()
    m = copy.deepcopy(model_fp32).cpu().train()
    return prepare_qat_fx(m, get_default_qat_qconfig_mapping(BACKEND), example_inputs=(example,))


def qat_convert(prepared):
    set_backend()
    m = copy.deepcopy(prepared).cpu().eval()
    return convert_fx(m).eval()


def save_torchscript(model, example, path):
    with torch.no_grad():
        ts = torch.jit.trace(model.eval(), example)
    torch.jit.save(ts, path)
    return path


def load_torchscript(path):
    set_backend()
    return torch.jit.load(path, map_location="cpu").eval()


def first_layer_qparams(int_model):
    """A few scales/zero points from the converted model, for the report."""
    rows = []
    for name, mod in int_model.named_modules():
        if hasattr(mod, "scale") and hasattr(mod, "zero_point") and hasattr(mod, "weight") and callable(mod.weight):
            w = mod.weight()
            ws = (w.q_per_channel_scales() if w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric)
                  else torch.tensor([w.q_scale()]))
            rows.append({"layer": name, "type": type(mod).__name__, "out_scale": float(mod.scale),
                         "out_zero_point": int(mod.zero_point),
                         "w_scale_min": ws.min().item(), "w_scale_max": ws.max().item()})
    return rows
