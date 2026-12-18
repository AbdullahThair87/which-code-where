"""
redundancy.py — the memory model. Pure arithmetic, no fault injection.

Layer i holds N_i INT-8 weights in n_i = ceil(N_i / 8) contiguous 64-bit words.
Protecting it with (72,64) SECDED costs 8 parity bits per word. One metadata bit
per layer records the decision. The redundancy ratio is

    R(a) = ( sum_i a_i * n_i * 8  +  N_layers * 1 ) / ( sum_i N_i * 8 )

and R_max = R(1). Because the denominator does not depend on a, R is exactly
additive over layers, which the sequential formulation relies on.

Difference from the categorised implementation: metadata used to be K*b mask
bits + (K-1)*ceil(log2 N_i) boundary pointers per layer (1,782 bits on
ResNet-18); with layer-level decisions it is one bit per layer (21 bits). This
is the "one-bit-per-layer encoding" the paper notes would lower R without
changing any reported comparison; R_max drops from 0.125020 to 0.125000.

The MSB-k bit-plane baseline is costed separately: it protects the k most
significant bits of every weight by packing those bit-planes into their own
64-bit words and covering each with SECDED, i.e. ceil(k * N_i / 64) * 8 parity
bits per layer, plus one metadata byte per layer recording k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .config import (BITS_PER_WEIGHT, META_BITS_PER_LAYER, SECDED_PARITY_BITS, WEIGHTS_PER_WORD,
                     WORD_BITS)


@dataclass(frozen=True)
class MemoryModel:
    n_weights: tuple  # N_i per layer, in layer order

    @property
    def num_layers(self) -> int:
        return len(self.n_weights)

    @property
    def total_bits(self) -> int:
        return int(sum(self.n_weights)) * BITS_PER_WEIGHT

    @property
    def words(self) -> np.ndarray:
        return np.array([math.ceil(n / WEIGHTS_PER_WORD) for n in self.n_weights], dtype=np.int64)

    @property
    def parity_bits(self) -> np.ndarray:
        """Parity bits charged if layer i is protected."""
        return self.words * SECDED_PARITY_BITS

    @property
    def meta_bits(self) -> int:
        return self.num_layers * META_BITS_PER_LAYER

    @property
    def cost(self) -> np.ndarray:
        """c_i: marginal redundancy of protecting layer i (fraction of total storage)."""
        return self.parity_bits / self.total_bits

    @property
    def cost_normalised(self) -> np.ndarray:
        """c_i / max_k c_k in [0, 1] — the agents' cost feature."""
        c = self.cost
        return c / c.max()

    def redundancy(self, action: Sequence[int]) -> float:
        a = np.asarray(action, dtype=np.int64).reshape(-1)
        if a.shape[0] != self.num_layers:
            raise ValueError(f"action has {a.shape[0]} entries, model has {self.num_layers} layers")
        return float((a @ self.parity_bits + self.meta_bits) / self.total_bits)

    def layer_delta(self, i: int, a_i: int) -> float:
        """Layer i's exact contribution to R (its parity + its metadata bit)."""
        return float((int(a_i) * self.parity_bits[i] + META_BITS_PER_LAYER) / self.total_bits)

    @property
    def r_max(self) -> float:
        return self.redundancy(np.ones(self.num_layers, dtype=np.int64))

    @property
    def r_min(self) -> float:
        return self.redundancy(np.zeros(self.num_layers, dtype=np.int64))

    # ---------------- MSB-k bit-plane protection (baseline) ----------------
    def msb_redundancy(self, k: int) -> float:
        if k <= 0:
            return self.r_min
        parity = sum(math.ceil(k * n / WORD_BITS) * SECDED_PARITY_BITS for n in self.n_weights)
        meta = self.num_layers * BITS_PER_WEIGHT
        return float((parity + meta) / self.total_bits)


def protected_fraction_of_weights(mm: MemoryModel, action: Sequence[int]) -> float:
    a = np.asarray(action, dtype=np.int64)
    return float(np.dot(a, mm.n_weights) / sum(mm.n_weights))


def action_to_bits(action: Sequence[int]) -> str:
    return "".join(str(int(x)) for x in action)


def bits_to_action(s: str) -> List[int]:
    return [int(c) for c in s.strip()]
