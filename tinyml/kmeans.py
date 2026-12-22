"""K-means weight sharing (Han et al., Deep Compression) with centroid fine-tuning."""
import torch

from .metrics import prunable_layers


@torch.no_grad()
def kmeans_1d(w, k, init="linear", iters=100, seed=0):
    """1-D Lloyd k-means. Assignment uses bucketize against midpoints of sorted centroids,
    so no N x K distance matrix is ever built (fits an 8 GB GPU at 8 bits on 2.4M weights).
    init: 'linear' (evenly spaced min..max, best in Deep Compression) or 'random' (Forgy)."""
    w = w.detach().flatten().float()
    k = int(k)
    if init == "linear":
        c = torch.linspace(w.min().item(), w.max().item(), k, device=w.device)
    elif init == "random":
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = w[torch.randint(0, w.numel(), (k,), generator=g).to(w.device)].sort().values
    else:
        raise ValueError(init)
    for _ in range(iters):
        lab = torch.bucketize(w, (c[1:] + c[:-1]) / 2)
        cnt = torch.bincount(lab, minlength=k)
        s = torch.zeros(k, device=w.device).scatter_add_(0, lab, w)
        new = torch.where(cnt > 0, s / cnt.clamp(min=1), c).sort().values
        if torch.equal(new, c):
            break
        c = new
    lab = torch.bucketize(w, (c[1:] + c[:-1]) / 2)
    return c, lab


class KMeansQuantizer:
    """Per-layer codebooks for every Conv2d/Linear weight. Biases and BatchNorm stay FP32.

    mask_zeros=True clusters only the non-zero weights and keeps zeros at exactly 0
    (pruning followed by k-means, as in Deep Compression)."""

    def __init__(self, model, bits, init="linear", mask_zeros=False, seed=0):
        self.bits = int(bits)
        self.mask_zeros = mask_zeros
        self.books = {}
        with torch.no_grad():
            for name, m in prunable_layers(model):
                w = m.weight.data
                mask = (w != 0) if mask_zeros else torch.ones_like(w, dtype=torch.bool)
                c, lab = kmeans_1d(w[mask], 2 ** self.bits, init=init, seed=seed)
                self.books[name] = {"centroids": c, "labels": lab, "mask": mask}
        self.apply(model, update_centroids=False)

    @torch.no_grad()
    def apply(self, model, update_centroids):
        """Optionally move each centroid to the mean of its (just-updated) weights, then snap
        every weight back to its centroid. Called after every optimizer step during recovery."""
        mods = dict(model.named_modules())
        for name, b in self.books.items():
            w = mods[name].weight.data
            mask, lab, c = b["mask"], b["labels"], b["centroids"]
            if update_centroids:
                vals = w[mask].float()
                k = c.numel()
                cnt = torch.bincount(lab, minlength=k)
                s = torch.zeros(k, device=w.device).scatter_add_(0, lab, vals)
                c = torch.where(cnt > 0, s / cnt.clamp(min=1), c)
                b["centroids"] = c
            new = torch.zeros_like(w)
            new[mask] = c[lab].to(w.dtype)
            w.copy_(new)

    def callback(self, model):
        return lambda: self.apply(model, update_centroids=True)

    @torch.no_grad()
    def stats(self, model):
        mods = dict(model.named_modules())
        out = {}
        for name, b in self.books.items():
            w = mods[name].weight.data
            n_idx = int(b["mask"].sum().item())
            out[name] = {
                "weights": w.numel(),
                "centroids": 2 ** self.bits,
                "unique_values": int(torch.unique(w[b["mask"]]).numel()),
                "codebook_bytes": (2 ** self.bits) * 4,
                "index_bits": n_idx * self.bits,
                "index_bytes": n_idx * self.bits / 8,
            }
        return out

    def bits_by_layer(self):
        return {name: self.bits for name in self.books}
