"""Integer-only re-execution of a PyTorch (fbgemm/x86) INT8 model.

It walks the converted FX graph and recomputes every operation with our own integer maths,
using the model's own int8 weights, scales and zero points: INT32 accumulation, INT32 bias,
fixed-point requantization, integer residual add, integer pooling. Used as an independent
cross-check that PyTorch's INT8 kernels really compute what Jacob et al. describe, on both
TinyCNN and ResNet-50. fbgemm requantizes with a float multiplier while we use M0 * 2^-shift,
so individual values may differ by 1 LSB; predictions should almost always agree.
"""
import torch
import torch.nn.functional as F

from .int8_engine import _int_matmul, quant_multiplier, rounding_rshift


class QT:
    """Quantized value: integer tensor (int32) with its scale and zero point."""

    def __init__(self, q, S, Z):
        self.q, self.S, self.Z = q, float(S), int(Z)


def _bias_int32(bias, S_in, Sw):
    if bias is None:
        return None
    qb = torch.round(bias.detach().double() / (S_in * Sw.double()))
    assert qb.abs().max() < 2 ** 31
    return qb.to(torch.int32)


def _weights(mod):
    w = mod.weight()
    qw = w.int_repr().to(torch.int32)
    if w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
        Sw = w.q_per_channel_scales().double()
        Zw = w.q_per_channel_zero_points()
    else:
        Sw = torch.full((qw.shape[0],), w.q_scale(), dtype=torch.double)
        Zw = torch.full((qw.shape[0],), w.q_zero_point())
    assert (Zw == 0).all(), "expected symmetric weights (zero point 0)"
    return qw, Sw


def _requant(acc, S_in, Sw, S_out, Z_out, relu):
    M0, shift = quant_multiplier(S_in * Sw / S_out)
    shape = [1] * acc.dim()
    shape[1] = -1
    v = rounding_rshift(acc.long() * M0.view(shape), shift.view(shape)) + Z_out
    return v.clamp(Z_out if relu else 0, 255).to(torch.int32)


def _conv(x: QT, mod, relu):
    qw, Sw = _weights(mod)
    assert mod.groups == 1 and tuple(mod.dilation) == (1, 1)
    s, p = mod.stride[0], mod.padding[0]
    xi = F.pad(x.q - x.Z, (p, p, p, p), value=0)
    k = qw.shape[-1]
    cols = xi.unfold(2, k, s).unfold(3, k, s)
    B, C, Ho, Wo = cols.shape[:4]
    cols = cols.permute(0, 2, 3, 1, 4, 5).reshape(B, Ho * Wo, C * k * k)
    acc = _int_matmul(cols, qw.reshape(qw.shape[0], -1).t().contiguous())
    qb = _bias_int32(mod.bias(), x.S, Sw)
    if qb is not None:
        acc = acc + qb
    acc = acc.permute(0, 2, 1).reshape(B, -1, Ho, Wo)
    return QT(_requant(acc, x.S, Sw, mod.scale, mod.zero_point, relu), mod.scale, mod.zero_point)


def _linear(x: QT, mod, relu):
    qw, Sw = _weights(mod)
    acc = _int_matmul(x.q - x.Z, qw.t().contiguous())
    qb = _bias_int32(mod.bias(), x.S, Sw)
    if qb is not None:
        acc = acc + qb
    return QT(_requant(acc, x.S, Sw, mod.scale, mod.zero_point, relu), mod.scale, mod.zero_point)


def _add(a: QT, b: QT, S_out, Z_out, relu, shift=30):
    """out = Z_out + round((S_a (a - Z_a) + S_b (b - Z_b)) / S_out), with integer multipliers."""
    ma = round(a.S / S_out * (1 << shift))
    mb = round(b.S / S_out * (1 << shift))
    acc = (a.q - a.Z).long() * ma + (b.q - b.Z).long() * mb
    v = rounding_rshift(acc, shift) + Z_out
    return QT(v.clamp(Z_out if relu else 0, 255).to(torch.int32), S_out, Z_out)


def _maxpool(x: QT, mod):
    k, s, p = mod.kernel_size, mod.stride, mod.padding
    k = k if isinstance(k, int) else k[0]
    s = s if isinstance(s, int) else s[0]
    p = p if isinstance(p, int) else p[0]
    xi = F.pad(x.q, (p, p, p, p), value=-1)  # below any uint8 value, so padding never wins
    out = xi.unfold(2, k, s).unfold(3, k, s).amax((-1, -2))
    return QT(out, x.S, x.Z)


def _avgpool_global(x: QT):
    n = x.q.shape[2] * x.q.shape[3]
    s = x.q.long().sum((2, 3), keepdim=True)
    return QT(((s + n // 2) // n).to(torch.int32), x.S, x.Z)


@torch.no_grad()
def run_integer(gm, x_float):
    """Executes the converted GraphModule `gm` with integer-only arithmetic.
    Returns dequantized float logits (dequantization happens only at the very end)."""
    env = {}
    mods = dict(gm.named_modules())

    def val(a):
        return env[a.name] if hasattr(a, "name") and a.name in env else a

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            env[node.name] = x_float.cpu()
        elif node.op == "get_attr":
            obj = gm
            for part in node.target.split("."):
                obj = getattr(obj, part)
            env[node.name] = obj.item() if torch.is_tensor(obj) and obj.numel() == 1 else obj
        elif node.op == "call_function":
            name = getattr(node.target, "__name__", str(node.target))
            args = [val(a) for a in node.args]
            if name == "quantize_per_tensor":
                x, S, Z = args[0], float(args[1]), int(args[2])
                q = torch.clamp(torch.round(x.double() / S) + Z, 0, 255).to(torch.int32)
                env[node.name] = QT(q, S, Z)
            elif name in ("add_relu", "add") or "add" in str(node.target):
                relu = "relu" in str(node.target)
                env[node.name] = _add(args[0], args[1], float(args[2]), int(args[3]), relu)
            elif name == "flatten":
                x = args[0]
                env[node.name] = QT(x.q.flatten(1), x.S, x.Z)
            else:
                raise NotImplementedError(f"function {node.target}")
        elif node.op == "call_module":
            mod = mods[node.target]
            x = val(node.args[0])
            t = type(mod).__name__
            if t in ("ConvReLU2d", "Conv2d"):
                env[node.name] = _conv(x, mod, relu=(t == "ConvReLU2d"))
            elif t in ("LinearReLU", "Linear"):
                env[node.name] = _linear(x, mod, relu=(t == "LinearReLU"))
            elif t == "MaxPool2d":
                env[node.name] = _maxpool(x, mod)
            elif t == "AdaptiveAvgPool2d":
                assert tuple(mod.output_size) in ((1, 1), 1) or mod.output_size == 1
                env[node.name] = _avgpool_global(x)
            else:
                raise NotImplementedError(f"module {t}")
        elif node.op == "call_method":
            if node.target == "dequantize":
                x = val(node.args[0])
                env[node.name] = (x.q.double() - x.Z) * x.S
            else:
                raise NotImplementedError(f"method {node.target}")
        elif node.op == "output":
            return val(node.args[0])
    raise RuntimeError("graph had no output")
