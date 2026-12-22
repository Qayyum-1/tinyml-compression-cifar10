"""CIFAR-10 held entirely in GPU memory, with augmentation done on the GPU.

Why: on Windows, DataLoader worker processes are slow to start and often the bottleneck.
CIFAR-10 is only 150 MB as uint8, so the whole dataset lives on the RTX 4060 and every
batch (random crop + flip) is built with CUDA tensor ops. No CPU data pipeline at all.

Leakage rules enforced here:
  * The train/validation split is fixed (split_seed=0) for every run, seed and model, so
    validation and test images are identical everywhere.
  * Validation = 5,000 images taken from the CIFAR-10 *training* set and never trained on.
    It is used for checkpoint selection, calibration, method selection and sensitivity scans.
  * Test = the official 10,000-image test set, used only to report final numbers.
  * check_disjoint() asserts that train and validation indices never overlap.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_SEED = 0  # never change: keeps validation/test identical across all experiments


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# uint8 -> float [0, 1] through a fixed table, never by dividing on the device: CUDA computes
# x / 255 as x * (1/255), which can differ from the CPU in the last bit. A pixel can then land
# on the other side of an INT8 rounding boundary, so the same INT8 model would score
# differently on GPU-made and CPU-made images. A table lookup gives identical bits everywhere.
_UNIT_LUT = torch.arange(256, dtype=torch.float32) / 255.0  # computed once, on the CPU
_LUT_ON = {}


def to_unit(x_uint8):
    """uint8 images -> float32 in [0, 1], bit-identical on every device."""
    dev = x_uint8.device
    if dev not in _LUT_ON:
        _LUT_ON[dev] = _UNIT_LUT.to(dev)
    return _LUT_ON[dev][x_uint8.long()]


def _to_tensor_uint8(arr):
    # numpy (N, 32, 32, 3) uint8 -> torch (N, 3, 32, 32) uint8
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).contiguous()


class CIFAR10Data:
    def __init__(self, root, device, val_size=5000, smoke=False):
        self.device = torch.device(device)
        if smoke:
            g = torch.Generator().manual_seed(123)
            n_train, n_test, val_size = 1280, 512, 256
            # learnable fake task: each class is a fixed random pattern plus noise
            # smooth (low-frequency) class patterns, so random crops/flips keep them recognisable
            templates = F.interpolate(torch.rand(10, 3, 4, 4, generator=g), size=(32, 32),
                                      mode="bilinear", align_corners=False)

            def make(n):
                y = torch.randint(0, 10, (n,), generator=g)
                x = 0.2 * templates[y] + 0.8 * torch.rand(n, 3, 32, 32, generator=g)
                return (x * 255).round().clamp(0, 255).to(torch.uint8), y
            train_x, train_y = make(n_train)
            test_x, test_y = make(n_test)
        else:
            from torchvision import datasets
            tr = datasets.CIFAR10(root, train=True, download=True)
            te = datasets.CIFAR10(root, train=False, download=True)
            train_x, train_y = _to_tensor_uint8(tr.data), torch.tensor(tr.targets, dtype=torch.long)
            test_x, test_y = _to_tensor_uint8(te.data), torch.tensor(te.targets, dtype=torch.long)

        perm = torch.randperm(train_x.shape[0], generator=torch.Generator().manual_seed(SPLIT_SEED))
        self.val_idx = perm[:val_size]
        self.train_idx = perm[val_size:]
        self.check_disjoint()
        d = self.device
        self.x = {"train": train_x[self.train_idx].to(d), "val": train_x[self.val_idx].to(d),
                  "test": test_x.to(d)}
        self.y = {"train": train_y[self.train_idx].to(d), "val": train_y[self.val_idx].to(d),
                  "test": test_y.to(d)}

    def check_disjoint(self):
        a, b = set(self.train_idx.tolist()), set(self.val_idx.tolist())
        assert not (a & b), "train/validation overlap"
        assert len(a) + len(b) == len(self.train_idx) + len(self.val_idx)

    def sizes(self):
        return {k: int(v.shape[0]) for k, v in self.x.items()}

    def loader(self, split, batch_size, shuffle=False, augment=False, seed=0, drop_last=None,
               limit=None):
        if augment:
            assert split == "train", "augmentation is only for the training split"
        return GPULoader(self.x[split], self.y[split], batch_size, shuffle, augment, seed,
                         drop_last=shuffle if drop_last is None else drop_last, limit=limit)

    def images(self, split, n, device="cpu"):
        """First n images of a split as float [0, 1] on `device` (deterministic)."""
        x = to_unit(self.x[split][:n])
        return x.to(device), self.y[split][:n].to(device)


class GPULoader:
    """Yields (x float in [0, 1], y) batches already on the data device."""

    def __init__(self, x, y, batch_size, shuffle, augment, seed, drop_last, limit=None):
        self.x, self.y = x, y
        self.n = x.shape[0] if limit is None else min(limit, x.shape[0])
        self.batch_size, self.shuffle, self.augment = batch_size, shuffle, augment
        self.drop_last = drop_last
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self):
        return self.n // self.batch_size if self.drop_last else -(-self.n // self.batch_size)

    def __iter__(self):
        idx = torch.randperm(self.n, generator=self.gen) if self.shuffle else torch.arange(self.n)
        idx = idx.to(self.x.device)
        for i in range(len(self)):
            b = idx[i * self.batch_size:(i + 1) * self.batch_size]
            x = to_unit(self.x[b])
            if self.augment:
                x = self._augment(x)
            yield x, self.y[b]

    def _augment(self, x):
        """RandomCrop(32, padding=4) + RandomHorizontalFlip, vectorised on the device."""
        B = x.shape[0]
        off = torch.randint(0, 9, (B, 2), generator=self.gen).to(x.device)
        flip = (torch.rand(B, generator=self.gen) < 0.5).to(x.device)
        p = F.pad(x, (4, 4, 4, 4))
        ar = torch.arange(32, device=x.device)
        rows = (off[:, 0:1] + ar)[:, None, :, None].expand(B, 3, 32, 40)
        p = p.gather(2, rows)
        cols = (off[:, 1:2] + ar)[:, None, None, :].expand(B, 3, 32, 32)
        p = p.gather(3, cols)
        return torch.where(flip[:, None, None, None], p.flip(3), p)


class Preprocess:
    """For ResNet-50: resize 32x32 -> resolution and apply ImageNet normalisation.
    Kept outside the model so every compressed model sees identical inputs."""

    def __init__(self, resolution=224, channels_last=False):
        self.resolution = resolution
        self.channels_last = channels_last

    def __call__(self, x):
        if x.shape[-1] != self.resolution:
            x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bilinear",
                              align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
        if self.channels_last and x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        return x


def identity(x):
    return x
