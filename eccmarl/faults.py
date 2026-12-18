"""
faults.py — binary-symmetric-channel bit flips on the stored INT-8 weights.

Protection is expressed per layer as an 8-bit *plane mask*: bit j set means
bit-plane j (j = 7 is the sign bit) of every weight in that layer is protected
and never flips. The paper's decision "protect layer i" is plane mask 0xFF (all
eight bits of every 64-bit word are covered by SECDED); "do not protect" is
0x00. Partial plane masks exist only for the MSB-k bit-plane baseline.

Sampling: for a layer with n unprotected bit slots we draw the NUMBER of flips
m ~ Binomial(n, ber) and then place them at m distinct uniform slots. That is
exactly the iid-Bernoulli distribution, but costs O(flips) instead of O(bits)
(≈100x cheaper at BER = 1e-2).

Common random numbers. Every (trial seed, layer) pair gets its own generator,
so an unprotected layer receives the same flips for a given trial seed
whatever the other layers decided. Two joint actions are therefore compared on
identical fault patterns and the shared noise cancels from their difference.

Fix relative to the original code: generators were seeded `trial_seed + layer`
with consecutive trial seeds, so layer i+1 of trial t reused the random stream
of layer i of trial t+1. Seeds are now mixed through SplitMix64, so no two
(trial, layer) pairs share a stream.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .config import BITS_PER_WEIGHT
from .quant import weight_layers

ALL_PLANES = (1 << BITS_PER_WEIGHT) - 1   # 0xFF


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def layer_seed(trial_seed: int, layer_idx: int) -> int:
    """Independent 63-bit seed for one (trial, layer) pair."""
    return _splitmix64(_splitmix64(int(trial_seed)) ^ (int(layer_idx) + 1)) & 0x7FFFFFFFFFFFFFFF


def sample_distinct(n: int, m: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    """m distinct indices drawn uniformly without replacement from [0, n)."""
    if m <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if m >= n:
        return torch.arange(n, dtype=torch.long, device=device)
    if m > n // 2:
        return torch.randperm(n, generator=gen, device=device)[:m]
    pool = torch.empty(0, dtype=torch.long, device=device)
    draw = int(m * 1.4) + 16
    while pool.numel() < m:
        cand = torch.randint(0, n, (draw,), generator=gen, dtype=torch.long, device=device)
        pool = torch.unique(torch.cat([pool, cand]))
        draw = max(draw, m)
    # torch.unique sorts; take a uniformly random m-subset, not a prefix.
    return pool[torch.randperm(pool.numel(), generator=gen, device=device)[:m]]


def flip_mask_for_layer(n_weights: int, plane_mask: int, ber: float, seed: int,
                        device: torch.device) -> Optional[torch.Tensor]:
    """uint8 XOR mask (one byte per weight) for one layer, or None if no flips."""
    planes = [j for j in range(BITS_PER_WEIGHT) if not (plane_mask >> j) & 1]
    if not planes or ber <= 0.0:
        return None
    n_slots = n_weights * len(planes)
    m = int(np.random.default_rng(seed).binomial(n_slots, ber))
    if m == 0:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    slots = sample_distinct(n_slots, m, gen, device)
    u = len(planes)
    widx = slots // u
    plane_vals = torch.tensor([1 << j for j in planes], dtype=torch.int32, device=device)
    vals = plane_vals[slots % u]
    acc = torch.zeros(n_weights, dtype=torch.int32, device=device)
    acc.index_add_(0, widx, vals)            # distinct slots -> sum of distinct powers of 2 = OR
    return acc.to(torch.uint8)


class FaultInjector:
    """Holds the clean INT-8 weights of every layer and applies / undoes one
    fault draw on the whole model."""

    def __init__(self, model: nn.Module):
        self.model = model
        layers = weight_layers(model)
        if not layers:
            raise ValueError("model has no fake-quantised layers; build it with quant.build_fake_quant_model")
        self.names: List[str] = [n for n, _ in layers]
        self.modules: List[nn.Module] = [m for _, m in layers]
        self.clean: List[torch.Tensor] = [m.qweight.detach().clone() for m in self.modules]
        self.n_weights: List[int] = [int(q.numel()) for q in self.clean]
        self.device = self.clean[0].device

    @property
    def num_layers(self) -> int:
        return len(self.names)

    def inject(self, plane_masks: Sequence[int], ber: float, trial_seed: int) -> int:
        """Flip bits in every layer according to its plane mask. Returns the
        number of layers that received at least one flip."""
        touched = 0
        for i, (mod, clean, pm) in enumerate(zip(self.modules, self.clean, plane_masks)):
            xor = flip_mask_for_layer(self.n_weights[i], int(pm), ber, layer_seed(trial_seed, i),
                                      self.device)
            if xor is None:
                continue
            flat = clean.reshape(-1).contiguous().view(torch.uint8) ^ xor
            mod.qweight.copy_(flat.view(torch.int8).view_as(clean))
            touched += 1
        return touched

    def restore(self) -> None:
        for mod, clean in zip(self.modules, self.clean):
            mod.qweight.copy_(clean)


def plane_masks_from_action(action: Sequence[int]) -> List[int]:
    """Layer-level decision (1 = protect) -> per-layer plane masks."""
    return [ALL_PLANES if int(a) else 0 for a in action]


def msb_plane_mask(k: int) -> int:
    """Plane mask protecting the k most significant bits (sign bit first)."""
    k = max(0, min(BITS_PER_WEIGHT, int(k)))
    return sum(1 << j for j in range(BITS_PER_WEIGHT - k, BITS_PER_WEIGHT))
