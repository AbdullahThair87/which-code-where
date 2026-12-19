"""
modelzoo.py — get the FP32 checkpoint for (model, dataset), then the INT-8
fake-quant model every experiment runs on.

* resnet18 + cifar10: the community checkpoint used by the paper is downloaded
  once into `checkpoints/` (≈95.1% test accuracy after INT-8, P_0 = 0.9506).
* anything else: trained locally once (`train_fp32`) on the training split
  minus its 5,000-image tail, and cached as `checkpoints/{model}_{dataset}_s{seed}.pth`.
* mobilenetv2 (+ cifar100): `train_gpu` — GPU-resident data and augmentation,
  bf16 autocast, SGD + cosine. If per-tensor INT-8 costs more than
  `QAT_TRIGGER` test accuracy, the BN-folded network is fine-tuned with the
  exact INT-8 quantiser in the loop (straight-through estimator), so the stored
  INT-8 weights are the ones the network was tuned for. The checkpoint is then
  stored BN-folded ({"format": "fused", ...}); every experiment still sees the
  same INT-8 model through `load_int8_model`.
* synthetic: randomly initialised with the experiment seed (tests only).
"""

from __future__ import annotations

import logging
import os
import urllib.request
from typing import Optional

import torch
import torch.nn as nn

from .config import ExperimentConfig
import json
import math
import time

from .models import PRETRAINED_URLS, build_model, has_pretrained, num_classes
from .quant import PerTensorSTE, build_fake_quant_model, fuse_float

QAT_TRIGGER = 0.01   # INT-8 drop (absolute accuracy) that triggers QAT fine-tuning

log = logging.getLogger(__name__)


def checkpoint_path(cfg: ExperimentConfig) -> str:
    if has_pretrained(cfg.model, cfg.dataset):
        return os.path.join(cfg.checkpoint_dir, f"{cfg.dataset}_{cfg.model}.pth")
    return os.path.join(cfg.checkpoint_dir, f"{cfg.model}_{cfg.dataset}_s{cfg.experiment_seed}.pth")


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".tmp"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        f.write(r.read())
    if os.path.getsize(tmp) < 1_000_000:
        raise IOError(f"download of {url} is implausibly small")
    os.replace(tmp, dest)


def train_fp32(cfg: ExperimentConfig, device: torch.device, epochs: int = 30) -> nn.Module:
    """Train a small model from scratch (SGD + cosine LR). Only for (model,
    dataset) pairs with no public checkpoint; resnet18+mnist starts from the
    resnet18+cifar10 weights."""
    from .data import train_loader

    if cfg.model == "mobilenetv2" and device.type == "cuda":
        return train_gpu(cfg, device)
    torch.manual_seed(cfg.experiment_seed)
    model = build_model(cfg.model, num_classes(cfg.dataset))
    if cfg.model == "resnet18" and cfg.dataset == "mnist":
        base = cfg.replace(dataset="cifar10")
        model.load_state_dict(load_fp32(base, device).state_dict())
        epochs = min(epochs, 5)
    model = model.to(device)
    loader = train_loader(cfg.dataset, cfg.data_dir)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            lossf(model(x), y).backward()
            opt.step()
            sched.step()
        log.info("train_fp32 %s/%s epoch %d/%d", cfg.model, cfg.dataset, ep + 1, epochs)
    model.eval()
    path = checkpoint_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def _augment(xb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """uint8 (B,3,32,32) on GPU -> random 4-px crop + horizontal flip, normalised."""
    B = xb.shape[0]
    dev = xb.device
    p = torch.nn.functional.pad(xb, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=dev)
    j = torch.randint(0, 9, (B,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None]
    cols = (j[:, None] + ar)[:, None, None, :]
    x = p[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
          rows, cols]
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return (x.float() / 255.0 - mean) / std


@torch.no_grad()
def _test_accuracy(model: nn.Module, cfg: ExperimentConfig, device: torch.device) -> float:
    from .data import load_splits

    held = load_splits(cfg, device)["heldout"]
    model = model.to(device).eval()
    correct = 0
    for k in range(0, len(held), 1000):
        correct += (model(held.images[k:k + 1000]).argmax(1) == held.labels[k:k + 1000]).sum().item()
    return correct / len(held)


def _sgd_epochs(model, x, y, mean, std, epochs, lr, wd, device, tag, bs=256):
    params_decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    params_no = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": params_decay, "weight_decay": wd},
                           {"params": params_no, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    steps = epochs * math.ceil(len(y) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=1e3)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=device)
        tot = 0.0
        for k in range(0, len(y), bs):
            idx = perm[k:k + bs]
            xb = _augment(x[idx], mean, std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(xb), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        log.info("%s epoch %d/%d loss %.4f (%.0fs)", tag, ep + 1, epochs, tot / len(y), time.time() - t0)
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss {tot / len(y):.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model.eval()


def train_gpu(cfg: ExperimentConfig, device: torch.device) -> nn.Module:
    """Train (model, dataset) on the GPU, then quantisation-aware fine-tune if
    per-tensor INT-8 loses more than QAT_TRIGGER. Writes the checkpoint and a
    JSON with the FP32 / INT-8 accuracies next to it."""
    from torch.nn.utils import parametrize

    from .data import gpu_train_tensors, norm_stats

    epochs = int(os.environ.get("ECCMARL_TRAIN_EPOCHS", "150"))
    qat_epochs = int(os.environ.get("ECCMARL_QAT_EPOCHS", "15"))
    torch.manual_seed(cfg.experiment_seed)
    x, y = gpu_train_tensors(cfg.dataset, cfg.data_dir, device)
    m_, s_ = norm_stats(cfg.dataset)
    mean = torch.tensor(m_, device=device).view(1, 3, 1, 1)
    std = torch.tensor(s_, device=device).view(1, 3, 1, 1)
    model = build_model(cfg.model, num_classes(cfg.dataset)).to(device).to(memory_format=torch.channels_last)
    model = _sgd_epochs(model, x, y, mean, std, epochs, 0.1, 5e-4, device, f"fp32 {cfg.model}/{cfg.dataset}")
    model = model.float().to(memory_format=torch.contiguous_format)
    meta = {"model": cfg.model, "dataset": cfg.dataset, "epochs": epochs,
            "fp32_test_acc": _test_accuracy(model, cfg, device),
            "int8_ptq_test_acc": _test_accuracy(build_fake_quant_model(model.cpu(), device), cfg, device)}
    print("[train_gpu]", meta, flush=True)
    fused = fuse_float(model.cpu())
    fmt = "unfused"
    if meta["fp32_test_acc"] - meta["int8_ptq_test_acc"] > QAT_TRIGGER and qat_epochs > 0:
        fmt = "fused"
        for mod in fused.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                parametrize.register_parametrization(mod, "weight", PerTensorSTE())
        fused = fused.to(device)
        fused = _sgd_epochs(fused, x, y, mean, std, qat_epochs, 0.01, 5e-5, device, "qat")
        for mod in fused.modules():
            if parametrize.is_parametrized(mod):
                parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)
        fused = fused.float().cpu().eval()
        meta.update(qat_epochs=qat_epochs, fused_fp32_test_acc=_test_accuracy(fused, cfg, device))
    final = fused if fmt == "fused" else model.cpu()
    meta["int8_test_acc"] = _test_accuracy(build_fake_quant_model(final, device), cfg, device)
    meta["format"] = fmt
    print("[train_gpu]", meta, flush=True)
    path = checkpoint_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"format": fmt, "state_dict": final.state_dict(), "meta": meta}, path)
    with open(path + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return final.to(device).eval()


def _train_synthetic(cfg: ExperimentConfig, steps: int = 150) -> nn.Module:
    """Tiny model trained on the synthetic template data (tests / smoke only)."""
    from .data import _synthetic

    path = os.path.join(cfg.checkpoint_dir, f"{cfg.model}_synthetic_s{cfg.experiment_seed}.pth")
    model = build_model(cfg.model, num_classes(cfg.dataset))
    if os.path.isfile(path):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        return model
    torch.manual_seed(cfg.experiment_seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for step in range(steps):
        batch = _synthetic(64, 1000 + step)
        opt.zero_grad()
        nn.functional.cross_entropy(model.train()(batch.images), batch.labels).backward()
        opt.step()
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model.eval()


def load_fp32(cfg: ExperimentConfig, device: Optional[torch.device] = None,
              train_if_missing: bool = True) -> nn.Module:
    device = device or torch.device("cpu")
    if cfg.dataset == "synthetic":
        return _train_synthetic(cfg).to(device).eval()

    if cfg.dataset == "imagenetv2":
        # torchvision's ImageNet-1k ResNet-50 (IMAGENET1K_V1, 76.13 % top-1 on the
        # ImageNet validation set); weights cached by torch.hub
        import torchvision
        if cfg.model != "resnet50":
            raise ValueError("imagenetv2 is wired for resnet50 only")
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        return m.to(device).eval()
    path = checkpoint_path(cfg)
    if not os.path.isfile(path):
        if has_pretrained(cfg.model, cfg.dataset):
            _download(PRETRAINED_URLS[(cfg.model, cfg.dataset)], path)
        elif train_if_missing:
            return train_fp32(cfg, device)
        else:
            raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    fmt = "unfused"
    if isinstance(state, dict) and "state_dict" in state:
        fmt = state.get("format", "unfused")
        state = state["state_dict"]
    model = build_model(cfg.model, num_classes(cfg.dataset))
    if fmt == "fused":
        model = fuse_float(model)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_int8_model(cfg: ExperimentConfig, device: torch.device) -> nn.Module:
    """The BN-folded, fake-quantised INT-8 model (rebuilt deterministically each
    call — identical INT-8 weights every time, no pickle cache)."""
    return build_fake_quant_model(load_fp32(cfg, torch.device("cpu")), device=device)
