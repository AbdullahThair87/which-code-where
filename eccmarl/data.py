"""
data.py — the three evaluation splits every method is measured on.

    search     images behind every TRAINING reward (fixed subset, `search_samples`)
    selection  images behind best-policy SELECTION scores (`selection_samples`)
    heldout    images behind every REPORTED number

`search_split="train_tail"` reproduces the paper: search and selection come
from the last 5,000 CIFAR-10 *training* images (the pretrained ResNet-18 has
memorised them, P_0 = 1.000), held-out is the full 10,000-image test split.

`search_split="test_half"` is the honest alternative (experiment V1): the test
split is cut in two disjoint halves; search/selection use the first half, and
held-out reporting uses the second, so no reported image was ever seen by the
search and the network never saw any of them in training.

`dataset="cifar100"` uses the same protocol (last 5,000 training images for
search/selection, full test split held out).

`dataset="synthetic"` returns seeded random tensors for tests and smoke runs.

All splits are materialised once as tensors (a few hundred MB at most), so a
training reward is a handful of batched forward passes with no DataLoader
overhead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .config import ExperimentConfig

_CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
_CIFAR_STD = [0.2470, 0.2435, 0.2616]
_CIFAR100_MEAN = [0.5071, 0.4865, 0.4409]
_CIFAR100_STD = [0.2673, 0.2564, 0.2762]
_N_TAIL = 5_000


def norm_stats(dataset: str):
    return {"cifar10": (_CIFAR_MEAN, _CIFAR_STD), "cifar100": (_CIFAR100_MEAN, _CIFAR100_STD)}[dataset]


@dataclass
class Split:
    images: torch.Tensor
    labels: torch.Tensor

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def to(self, device: torch.device) -> "Split":
        return Split(self.images.to(device), self.labels.to(device))

    def head(self, n: int) -> "Split":
        return Split(self.images[:n], self.labels[:n])


def _eval_transform(dataset: str):
    import torchvision.transforms as T

    if dataset in ("cifar10", "cifar100"):
        return T.Compose([T.ToTensor(), T.Normalize(*norm_stats(dataset))])
    if dataset == "mnist":
        return T.Compose([T.Resize(32), T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1)),
                          T.Normalize([0.1307] * 3, [0.3081] * 3)])
    raise ValueError(dataset)


def train_transform(dataset: str):
    import torchvision.transforms as T

    if dataset in ("cifar10", "cifar100"):
        return T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(),
                          T.Normalize(*norm_stats(dataset))])
    return _eval_transform(dataset)


def torchvision_dataset(dataset: str, data_dir: str, train: bool, transform=None):
    import torchvision

    cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100,
           "mnist": torchvision.datasets.MNIST}[dataset]
    return cls(root=data_dir, train=train, download=True,
               transform=transform or _eval_transform(dataset))


def _materialise(ds, indices) -> Split:
    xs, ys = [], []
    for i in indices:
        x, y = ds[int(i)]
        xs.append(x)
        ys.append(int(y))
    return Split(torch.stack(xs), torch.tensor(ys, dtype=torch.long))


def _synthetic(n: int, seed: int, noise: float = 1.5) -> Split:
    """Learnable toy data: 10 fixed class templates + Gaussian noise. A small
    model reaches high accuracy in a few hundred steps, so fault damage and the
    accuracy/redundancy trade-off are visible in smoke runs and tests."""
    templates = torch.randn(10, 3, 32, 32, generator=torch.Generator().manual_seed(12345))
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = templates[y] + noise * torch.randn(n, 3, 32, 32, generator=g)
    return Split(x, y)


def load_splits(cfg: ExperimentConfig, device: torch.device) -> Dict[str, Split]:
    """Return {"search", "selection", "heldout"} as on-device tensors."""
    if cfg.dataset == "synthetic":
        sel = _synthetic(max(cfg.selection_samples, cfg.search_samples), 1)
        out = {"search": sel.head(cfg.search_samples), "selection": sel.head(cfg.selection_samples),
               "heldout": _synthetic(256, 2)}
        return {k: v.to(device) for k, v in out.items()}

    cache = os.path.join(cfg.data_dir, f"splits_{cfg.dataset}_{cfg.search_split}.pt")
    if os.path.isfile(cache):
        raw = torch.load(cache, weights_only=False)
        splits = {k: Split(*v) for k, v in raw.items()}
    else:
        if cfg.search_split == "train_tail":
            tr = torchvision_dataset(cfg.dataset, cfg.data_dir, train=True)
            tail = range(len(tr) - _N_TAIL, len(tr))
            pool = _materialise(tr, tail)
            heldout = _materialise(torchvision_dataset(cfg.dataset, cfg.data_dir, train=False),
                                   range(10_000))
        elif cfg.search_split == "test_half":
            te = torchvision_dataset(cfg.dataset, cfg.data_dir, train=False)
            pool = _materialise(te, range(0, 5_000))
            heldout = _materialise(te, range(5_000, 10_000))
        else:
            raise ValueError(f"search_split must be train_tail|test_half, got {cfg.search_split!r}")
        splits = {"pool": pool, "heldout": heldout}
        os.makedirs(cfg.data_dir, exist_ok=True)
        torch.save({k: (v.images, v.labels) for k, v in splits.items()}, cache)

    pool = splits["pool"]
    out = {"search": pool.head(cfg.search_samples),
           "selection": pool.head(cfg.selection_samples),
           "heldout": splits["heldout"]}
    return {k: v.to(device) for k, v in out.items()}


def train_loader(dataset: str, data_dir: str, batch_size: int = 128):
    """Loader over the training images EXCLUDING the 5,000-image tail (which is
    reserved for search/selection) — used only to train the small models."""
    from torch.utils.data import DataLoader, Subset

    ds = torchvision_dataset(dataset, data_dir, train=True, transform=train_transform(dataset))
    idx = list(range(len(ds) - _N_TAIL))
    return DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=True, num_workers=2)


def gpu_train_tensors(dataset: str, data_dir: str, device: torch.device):
    """The training images EXCLUDING the 5,000-image tail, as a uint8 tensor on
    `device` (N,3,32,32) + labels; augmentation is then done on the GPU."""
    import numpy as np

    ds = torchvision_dataset(dataset, data_dir, train=True, transform=lambda x: x)
    x = torch.from_numpy(np.asarray(ds.data[: len(ds) - _N_TAIL])).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(ds.targets[: len(ds) - _N_TAIL], dtype=torch.long)
    return x.to(device), y.to(device)


def dataset_tuple(split: Split) -> Tuple[torch.Tensor, torch.Tensor]:
    return split.images, split.labels
