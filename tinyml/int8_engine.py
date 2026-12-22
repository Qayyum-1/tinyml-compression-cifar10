"""Our own integer-only INT8 inference for TinyCNN (Jacob et al., CVPR 2018).

Pipeline per layer:  uint8 input (S_in, Z_in) -> subtract Z_in -> int8 weights (per-channel,
symmetric, Z_w = 0) -> INT32 multiply-accumulate -> + INT32 bias (scale S_in*S_w, Z = 0)
-> requantize with a fixed-point multiplier M0 * 2^-shift -> + Z_out -> clamp (fused ReLU)
-> uint8 output. Max-pool and flatten work directly on the integers.

Every tensor operation after the input image is integer: no float maths in the forward pass.
"""
import math

import torch
import torch.nn.functional as F

LAYERS = ["conv1", "conv2", "fc1", "fc2"]


def _modules(model):
    return {"conv1": model.features[0], "conv2": model.features[3],
            "fc1": model.classifier[0], "fc2": model.classifier[2]}


def _act_points(model):
    # where each layer's output is observed (after its ReLU, or the logits for fc2)
    return {"conv1": model.features[1], "conv2": model.features[4],
            "fc1": model.classifier[1], "fc2": model.classifier[2]}


def qparams_from_range(lo, hi):
    """Asymmetric uint8: S = (max - min) / 255, Z = round(-min / S). Range always includes 0."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    S = max(hi - lo, 1e-12) / 255.0
    Z = int(min(255, max(0, round(-lo / S))))
    return S, Z


@torch.no_grad()
def calibrate(model, images, method="minmax", percentile=99.99, batch=500, sample_cap=2_000_000):
    """Activation ranges from calibration images (from the VALIDATION split, never test)."""
    model = model.eval().cpu()
    stats = {k: {"lo": math.inf, "hi": -math.inf, "vals": []} for k in LAYERS}

    def hook(name):
        def f(mod, inp, out):
            st = stats[name]
            st["lo"] = min(st["lo"], out.min().item())
            st["hi"] = max(st["hi"], out.max().item())
            if method == "percentile":
                flat = out.flatten()
                if flat.numel() > 50_000:
                    flat = flat[torch.randint(0, flat.numel(), (50_000,), generator=torch.Generator().manual_seed(0))]
                st["vals"].append(flat)
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in _act_points(model).items()]
    for i in range(0, images.shape[0], batch):
        model(images[i:i + batch].cpu())
    for h in hs:
        h.remove()
    out = {"input": (1.0 / 255.0, 0)}
    for name in LAYERS:
        st = stats[name]
        if method == "percentile":
            v = torch.cat(st["vals"])[:sample_cap]
            lo = torch.quantile(v, 1 - percentile / 100.0).item() if name == "fc2" else 0.0
            hi = torch.quantile(v, percentile / 100.0).item()
            out[name] = qparams_from_range(lo, hi)
        else:
            out[name] = qparams_from_range(st["lo"], st["hi"])
    return out


WEIGHT_SCHEMES = ("per_channel_symmetric", "per_tensor_symmetric", "per_tensor_asymmetric")


def quantize_weight(W, scheme="per_channel_symmetric"):
    """Returns integer weights, per-output-channel scales S_w and zero points Z_w.

    per_channel_symmetric (default): int8 in [-127, 127], Z_w = 0, one scale per output channel.
    per_tensor_symmetric:            int8, Z_w = 0, one scale for the whole layer.
    per_tensor_asymmetric:           uint8 in [0, 255] with its own zero point Z_w, as in
                                     Jacob et al. 2018 (zero points on BOTH operands).
    """
    n = W.shape[0]
    if scheme == "per_channel_symmetric":
        Sw = W.abs().flatten(1).amax(1).clamp(min=1e-12) / 127.0
        Zw = torch.zeros(n, dtype=torch.int32)
        lo_q, hi_q = -127, 127
    elif scheme == "per_tensor_symmetric":
        Sw = (W.abs().max().clamp(min=1e-12) / 127.0).repeat(n)
        Zw = torch.zeros(n, dtype=torch.int32)
        lo_q, hi_q = -127, 127
    elif scheme == "per_tensor_asymmetric":
        lo, hi = min(W.min().item(), 0.0), max(W.max().item(), 0.0)
        S = max(hi - lo, 1e-12) / 255.0
        Sw = torch.full((n,), S, dtype=W.dtype)
        Zw = torch.full((n,), int(min(255, max(0, round(-lo / S)))), dtype=torch.int32)
        lo_q, hi_q = 0, 255
    else:
        raise ValueError(scheme)
    shape = (-1,) + (1,) * (W.dim() - 1)
    q = (torch.round(W / Sw.view(shape)) + Zw.view(shape)).clamp(lo_q, hi_q).to(torch.int32)
    return q, Sw.double(), Zw


def quant_multiplier(M):
    """Real multiplier M (>0, per channel) -> int64 M0 in [2^30, 2^31) and right shift n,
    so that M ~= M0 * 2^-n. Requantization then needs only integer multiply and shift."""
    m, e = torch.frexp(M.double())
    M0 = torch.round(m * (1 << 31)).long()
    over = M0 == (1 << 31)
    M0[over] //= 2
    e[over] += 1
    shift = (31 - e).long()
    assert (shift > 0).all() and (shift < 63).all(), "requantization shift out of range"
    return M0, shift


def rounding_rshift(x, shift):
    return (x + (1 << (shift - 1))) >> shift


@torch.no_grad()
def build_spec(model, calib, scheme="per_channel_symmetric"):
    """All integer parameters of the network, plus the scales/zero points for the report."""
    model = model.eval().cpu()
    mods = _modules(model)
    S_in, Z_in = calib["input"]
    spec = []
    for name in LAYERS:
        m = mods[name]
        qw, Sw, Zw = quantize_weight(m.weight.data.double(), scheme)
        S_out, Z_out = calib[name]
        qb = torch.round(m.bias.data.double() / (S_in * Sw)).to(torch.int64)
        assert qb.abs().max() < 2 ** 31, f"{name}: bias does not fit in INT32"
        # Static proof that the INT32 accumulator can never overflow (PyTorch int matmul would wrap
        # silently): worst case = K products of |x - Z_x| <= 255 and |w - Z_w| <= 255, plus the bias.
        K = qw[0].numel()
        w_max = int((qw - Zw.view((-1,) + (1,) * (qw.dim() - 1))).abs().max())
        worst = K * 255 * w_max + int(qb.abs().max())
        assert worst < 2 ** 31, f"{name}: INT32 accumulator could overflow (worst case {worst})"
        M0, shift = quant_multiplier(S_in * Sw / S_out)
        spec.append({
            "name": name, "conv": name.startswith("conv"), "relu": name != "fc2",
            "qw": qw, "Sw": Sw, "Zw": Zw, "scheme": scheme, "qb": qb.to(torch.int32),
            "S_in": S_in, "Z_in": Z_in, "S_out": S_out, "Z_out": Z_out, "M0": M0, "shift": shift,
            "padding": getattr(m, "padding", (0, 0))[0] if name.startswith("conv") else 0,
            "worst_case_accumulator": worst,
        })
        S_in, Z_in = S_out, Z_out
    return spec


def _int_matmul(a, b):
    """INT32 x INT32 -> INT32 on the CPU, falling back to INT64 with an explicit overflow check."""
    try:
        out = a @ b
    except RuntimeError:
        out64 = a.long() @ b.long()
        assert out64.abs().max() < 2 ** 31, "accumulator overflow beyond INT32"
        out = out64.to(torch.int32)
    return out


def _int_conv3x3(q, L):
    x = q - L["Z_in"]                                         # int32, real zero -> 0
    p = L["padding"]
    x = F.pad(x, (p, p, p, p), value=0)
    B, C, H, W = x.shape
    k = L["qw"].shape[-1]
    cols = x.unfold(2, k, 1).unfold(3, k, 1)                  # B, C, Ho, Wo, k, k
    Ho, Wo = cols.shape[2], cols.shape[3]
    cols = cols.permute(0, 2, 3, 1, 4, 5).reshape(B, Ho * Wo, C * k * k)
    qw = L["qw"] - L["Zw"].view(-1, 1, 1, 1)                  # int32, weight zero point removed
    w = qw.reshape(qw.shape[0], -1).t().contiguous()          # C*k*k, Cout
    acc = _int_matmul(cols, w) + L["qb"]                      # INT32 accumulate + INT32 bias
    return acc.permute(0, 2, 1).reshape(B, -1, Ho, Wo)


def _requant(acc, L):
    shape = [1] * acc.dim()
    shape[1] = -1
    v = rounding_rshift(acc.long() * L["M0"].view(shape), L["shift"].view(shape)) + L["Z_out"]
    lo = L["Z_out"] if L["relu"] else 0                       # fused ReLU = clamp at Z_out
    return v.clamp(lo, 255).to(torch.int32)


def _int_maxpool2(q):
    B, C, H, W = q.shape
    return q.reshape(B, C, H // 2, 2, W // 2, 2).amax((3, 5))


@torch.no_grad()
def int_forward(spec, images, return_intermediates=False):
    """images: float in [0, 1] (exact k/255 values from CIFAR). Returns uint8-valued INT32 logits."""
    q = torch.round(images.cpu().double() * 255.0).to(torch.int32)  # S = 1/255, Z = 0: exact
    inter = {}
    for L in spec:
        if L["conv"]:
            acc = _int_conv3x3(q, L)
            assert acc.dtype == torch.int32
            q = _requant(acc, L)
            inter[L["name"]] = q
            q = _int_maxpool2(q)
        else:
            q = q.reshape(q.shape[0], -1)
            acc = _int_matmul(q - L["Z_in"], (L["qw"] - L["Zw"].view(-1, 1)).t().contiguous()) + L["qb"]
            assert acc.dtype == torch.int32
            q = _requant(acc, L)
            inter[L["name"]] = q
    return (q, inter) if return_intermediates else q


def dequantize(q, S, Z):
    return (q.double() - Z) * S


@torch.no_grad()
def sim_forward(spec, images):
    """Float simulation with the SAME scales and zero points (quantize -> float op -> requantize).
    The integer engine must match this to within +-1 LSB (only fixed-point rounding differs)."""
    x = torch.round(images.cpu().double() * 255.0) / 255.0
    q = None
    for L in spec:
        Sw = L["Sw"]
        shp = (-1,) + (1,) * (L["qw"].dim() - 1)
        w = (L["qw"] - L["Zw"].view(shp)).double() * Sw.view(shp)
        b = L["qb"].double() * L["S_in"] * Sw
        if L["conv"]:
            y = F.conv2d(x, w, b, padding=L["padding"])
        else:
            y = F.linear(x.reshape(x.shape[0], -1), w, b)
        q = torch.clamp(torch.round(y / L["S_out"]) + L["Z_out"], L["Z_out"] if L["relu"] else 0, 255)
        x = (q - L["Z_out"]) * L["S_out"]
        if L["conv"]:
            x = F.max_pool2d(x, 2)
    return q


def qparam_table(spec):
    rows = [{"tensor": "input", "scale": 1 / 255.0, "zero_point": 0}]
    for L in spec:
        rows.append({
            "tensor": f"{L['name']} output", "scale": L["S_out"], "zero_point": L["Z_out"],
            "weight_scheme": L["scheme"],
            "weight_scale_min": L["Sw"].min().item(), "weight_scale_max": L["Sw"].max().item(),
            "weight_zero_point_min": int(L["Zw"].min()), "weight_zero_point_max": int(L["Zw"].max()),
            "M0_example": int(L["M0"][0]), "shift_example": int(L["shift"][0]),
            "int32_bias_min": int(L["qb"].min()), "int32_bias_max": int(L["qb"].max()),
        })
    return rows


def storage_bytes(spec):
    """INT8 weights + INT32 biases + fp32 per-channel weight scales + (S, Z) per activation."""
    total = 0
    for L in spec:
        per_tensor = L["scheme"].startswith("per_tensor")
        n_scales = 1 if per_tensor else L["Sw"].numel()
        n_zps = 1 if L["scheme"] == "per_tensor_asymmetric" else 0
        total += L["qw"].numel() * 1 + L["qb"].numel() * 4 + n_scales * 4 + n_zps * 1
    return total + 5 * (len(spec) + 1)
