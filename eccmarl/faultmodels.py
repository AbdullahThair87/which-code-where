"""
faultmodels.py — realistic memory-fault models with word-level ECC decoding.

The original fault model (faults.py, preset "ideal") flips every stored bit
independently and treats a protected layer as perfect: flips in protected
bits simply never happen. That is optimistic in two ways that matter here:

  1. At BER = 1e-2, a (72,64) SECDED word receives >= 2 flips with probability
     about 0.16. SECDED corrects one flip per word, only DETECTS two, and may
     silently MIScorrect three or more. Protection is therefore not perfect,
     and the residual damage of a protected layer depends on its size and on
     the fault pattern.
  2. Real upsets are often multi-bit bursts (one particle strike or one weak
     row flips several adjacent cells), which concentrate flips in one word.

This module models both. Each layer is stored as ceil(N_i / 8) codewords of 64
data bits + c check bits, where c depends on the protection LEVEL chosen for
that layer:

    level     check bits / word   decoder behaviour (per word, k = flips in it)
    none       0                  every data-bit flip lands
    parity     1                  k odd  -> detected (DUE);  k even >= 2 -> silent
    secded     8   (72,64)        k = 1 -> corrected; k = 2 -> DUE;
                                  k odd >= 3 -> miscorrected (flips land + 1 extra);
                                  k even >= 4 -> DUE
    dected    15   (79,64) BCH    k <= 2 -> corrected; k = 3 -> DUE;
                                  k >= 4 -> miscorrected (flips land + 1 extra)

The >= 3 / >= 4 rules are a standard conservative approximation of Hsiao /
BCH decoders (odd-weight syndromes that alias a single-bit column are
"corrected" to a wrong bit; the rest are flagged). A detected-uncorrectable
error (DUE) is handled by `due_policy`: "zero" resets the word's 8 weights to
0 (a common DNN-accelerator response), "keep" leaves the corrupted word as is.

Faults: events arrive uniformly over the stored bits at rate ber / E[b]; each
event flips a burst of b physically ADJACENT bits, b ~ burst_pmf, so the
expected fraction of flipped bits is `ber` for every model and the models are
comparable at equal BER. Overlapping flips cancel (XOR). With interleave = k,
physically adjacent bits belong to k different codewords (bit-interleaved
SRAM), which spreads a burst across words.

Common random numbers: flips are sampled on a FIXED physical geometry
(79 bits per word, the largest codeword) from the per-(trial, layer) seed, and
positions that do not exist for a layer's level are discarded. The data-bit
flips a layer receives in a given trial are therefore identical whatever level
it — or any other layer — was given, so joint actions are compared on the same
fault patterns, exactly as with the ideal model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import BITS_PER_WEIGHT, WEIGHTS_PER_WORD, WORD_BITS
from .faults import FaultInjector, layer_seed

LEVELS: Tuple[str, ...] = ("none", "parity", "secded", "dected")
CHECK_BITS: Dict[str, int] = {"none": 0, "parity": 1, "secded": 8, "dected": 15}
LEVEL_META_BITS = 2                       # per layer, to record one of 4 levels
L_MAX = WORD_BITS + max(CHECK_BITS.values())   # 79: fixed sampling geometry


@dataclass(frozen=True)
class FaultModel:
    name: str = "iid"
    burst_pmf: Tuple[Tuple[int, float], ...] = ((1, 1.0),)
    interleave: int = 1
    due_policy: str = "zero"          # zero | keep | reload
    ideal_ecc: bool = False           # True: legacy model (protected bits never flip)
    decoder: str = "count"            # count: outcome from the flip count (conservative:
                                      #        every odd k>=3 SECDED word miscorrects)
                                      # hsiao: real (72,64) Hsiao syndrome decoding for SECDED

    def __post_init__(self) -> None:
        tot = sum(p for _, p in self.burst_pmf)
        if abs(tot - 1.0) > 1e-6 or any(b < 1 for b, _ in self.burst_pmf):
            raise ValueError(f"burst_pmf must be a distribution over lengths >= 1, got {self.burst_pmf}")
        if self.interleave < 1:
            raise ValueError("interleave must be >= 1")
        if self.due_policy not in ("zero", "keep", "reload"):
            raise ValueError("due_policy must be 'zero', 'keep' or 'reload'")
        if self.decoder not in ("count", "hsiao"):
            raise ValueError("decoder must be 'count' or 'hsiao'")

    @property
    def mean_burst(self) -> float:
        return float(sum(b * p for b, p in self.burst_pmf))

    def to_dict(self) -> Dict:
        return {"name": self.name, "burst_pmf": [list(x) for x in self.burst_pmf],
                "interleave": self.interleave, "due_policy": self.due_policy,
                "ideal_ecc": self.ideal_ecc, "decoder": self.decoder}


# Burst-length mix typical of reported SRAM multi-cell upset statistics at
# scaled nodes: mostly single-bit, a sizeable 2-bit fraction, a small tail.
SRAM_BURST_PMF = ((1, 0.70), (2, 0.20), (3, 0.06), (4, 0.04))

# Measured multiplicity distribution of a 28 nm planar SRAM in a real-time
# atmospheric test (Zhang et al., Acta Phys. Sin. 72(14):146101, 2023,
# doi:10.7498/aps.72.20230161): 56 SEU events in 6651 h at 4300 m, 24 single-bit
# upsets and 32 multi-cell upsets; MCU2 21 %, MCU3 13 %, MCU4 14 %, and the
# remaining ~9 % spread over MCU5, MCU6, MCU8 and MCU16 (split equally here).
# The tail beyond 4 bits is what a 4-way interleaved DEC-TED word cannot absorb.
BEAM28_PMF = ((1, 0.43), (2, 0.21), (3, 0.13), (4, 0.14),
              (5, 0.0225), (6, 0.0225), (8, 0.0225), (16, 0.0225))

PRESETS: Dict[str, FaultModel] = {
    "ideal": FaultModel("ideal", ideal_ecc=True),
    "iid": FaultModel("iid"),
    "iid_keep": FaultModel("iid_keep", due_policy="keep"),
    "burst": FaultModel("burst", burst_pmf=SRAM_BURST_PMF),
    "burst_keep": FaultModel("burst_keep", burst_pmf=SRAM_BURST_PMF, due_policy="keep"),
    "burst_il4": FaultModel("burst_il4", burst_pmf=SRAM_BURST_PMF, interleave=4),
    "beam28": FaultModel("beam28", burst_pmf=BEAM28_PMF),
    "beam28_il2": FaultModel("beam28_il2", burst_pmf=BEAM28_PMF, interleave=2),
    "beam28_il4": FaultModel("beam28_il4", burst_pmf=BEAM28_PMF, interleave=4),
}


def burst_model(multi_share: float, interleave: int = 1) -> FaultModel:
    """Burst mix with a given share of multi-bit events; the 2/3/4-bit split keeps
    the proportions of SRAM_BURST_PMF (0.20 : 0.06 : 0.04)."""
    q = float(multi_share)
    if not 0.0 <= q < 1.0:
        raise ValueError("multi_share must be in [0, 1)")
    if q == 0.0:
        return FaultModel("iid" if interleave == 1 else f"iid_il{interleave}", interleave=interleave)
    pmf = ((1, 1.0 - q), (2, q * 0.20 / 0.30), (3, q * 0.06 / 0.30), (4, q * 0.04 / 0.30))
    return FaultModel(f"burst{q:.2f}" + ("" if interleave == 1 else f"_il{interleave}"),
                      burst_pmf=pmf, interleave=interleave)


def split_level(level: str) -> Tuple[str, Optional[int]]:
    """'secded_il4' -> ('secded', 4); 'dected' -> ('dected', None).
    A per-layer interleaving degree overrides FaultModel.interleave."""
    if "_il" in level:
        base, k = level.split("_il")
        return base, int(k)
    return level, None


def get_fault_model(name: str) -> FaultModel:
    """Preset name, or burstQ.QQ[_ilK], optionally followed by decoder-sensitivity
    suffixes: _hsiao (real Hsiao SECDED decoder) and/or _reload (a DUE word is
    restored from a clean copy instead of zeroed), e.g. 'burst0.60_hsiao_reload'."""
    from dataclasses import replace
    mods = {}
    sufs = (("_reload", ("due_policy", "reload")), ("_keep", ("due_policy", "keep")),
            ("_hsiao", ("decoder", "hsiao")))
    if name not in PRESETS:
        changed = True
        while changed:
            changed = False
            for suf, kv in sufs:
                if name.endswith(suf) and name not in PRESETS:
                    name = name[: -len(suf)]
                    mods[kv[0]] = kv[1]
                    changed = True
    if name.startswith("burst") and name[5:9].replace(".", "").isdigit() and name not in PRESETS:
        rest = name[5:]
        q, _, il = rest.partition("_il")
        fm = burst_model(float(q), int(il) if il else 1)
    elif name in PRESETS:
        fm = PRESETS[name]
    else:
        raise ValueError(f"unknown fault model {name!r}; choose from {sorted(PRESETS)}")
    if mods:
        tag = "".join(f"_{v}" for k, v in sorted(mods.items(), key=lambda x: x[0] != "decoder"))
        fm = replace(fm, name=fm.name + tag, **mods)
    return fm


# ---------------------------------------------------------------------------
# Real (72,64) Hsiao SECDED code (sensitivity model)
# ---------------------------------------------------------------------------
def _hsiao_columns() -> List[int]:
    """Parity-check columns of an odd-weight-column (72,64) Hsiao code.
    Codeword bits 0..63 are data (as in the rest of this module), 64..71 check bits.
    Data columns: all 56 weight-3 8-bit vectors + the 8 cyclic shifts of 0b00011111
    (weight 5); every row of H then has weight 27 (21 + 5 + 1)."""
    from itertools import combinations
    w3 = [sum(1 << b for b in c) for c in combinations(range(8), 3)]
    w5 = [((0b00011111 << r) | (0b00011111 >> (8 - r))) & 0xFF for r in range(8)]
    cols = w3 + w5 + [1 << r for r in range(8)]
    assert len(cols) == 72 and len(set(cols)) == 72
    return cols


HSIAO_COLS: Tuple[int, ...] = tuple(_hsiao_columns())
_SYN2BIT = np.full(256, -1, dtype=np.int64)
for _j, _c in enumerate(HSIAO_COLS):
    _SYN2BIT[_c] = _j


def hsiao_decode(word: torch.Tensor, bit: torch.Tensor, n_words: int):
    """Syndrome decoding of the flipped (word, bit) positions of SECDED words.
    Returns (hit, undetected, attempt, due, corr_bit): boolean per-word masks and,
    for 'attempt' words, the bit position the decoder flips. 'undetected' = zero
    syndrome (errors land unchanged), 'attempt' = syndrome equals a column (the
    decoder flips that bit: a true correction for single errors, a miscorrection
    otherwise), 'due' = any other non-zero syndrome."""
    dev = word.device
    cols = torch.as_tensor(HSIAO_COLS, device=dev, dtype=torch.long)[bit]
    syn = torch.zeros(n_words, dtype=torch.long, device=dev)
    for r in range(8):
        cnt = torch.bincount(word, weights=((cols >> r) & 1).to(torch.float64), minlength=n_words)
        syn |= ((cnt.round().long() % 2) << r)
    hit = torch.bincount(word, minlength=n_words) > 0
    j = torch.as_tensor(_SYN2BIT, device=dev)[syn]
    undetected = hit & (syn == 0)
    attempt = hit & (syn != 0) & (j >= 0)
    due = hit & (syn != 0) & (j < 0)
    return hit, undetected, attempt, due, j


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
def word_outcomes(level: str, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-word decoder outcome from the flip count k (int tensor).
    Returns boolean tensors (lands, due, miscorrect): `lands` = the word's
    data flips reach the weights (silent corruption); `due` = detected and
    uncorrectable; `miscorrect` = subset of `lands` where the decoder adds
    one extra wrong flip."""
    z = torch.zeros_like(k, dtype=torch.bool)
    has = k > 0
    if level == "none":
        return has, z, z
    if level == "parity":
        odd = (k % 2) == 1
        return has & ~odd, has & odd, z
    if level == "secded":
        due = (k == 2) | ((k >= 4) & (k % 2 == 0))
        mis = (k >= 3) & (k % 2 == 1)
        return mis, due, mis
    if level == "dected":
        due = k == 3
        mis = k >= 4
        return mis, due, mis
    raise ValueError(f"unknown level {level!r}")


def _physical_to_logical(p: torch.Tensor, n_words_padded: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physical bit index -> (word, bit-in-codeword) for k-way bit interleaving
    on the fixed L_MAX geometry."""
    if k == 1:
        return p // L_MAX, p % L_MAX
    grp = p // (k * L_MAX)
    r = p % (k * L_MAX)
    return grp * k + (r % k), r // k


@dataclass
class LayerFaultStats:
    words_hit: int = 0
    corrected: int = 0
    due: int = 0
    silent: int = 0


def layer_faults(n_weights: int, level: str, fm: FaultModel, ber: float, seed: int,
                 device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], LayerFaultStats]:
    """One fault draw for one layer.
    Returns (xor_mask uint8 [n_weights] or None, zero_idx long [*] or None, stats)."""
    st = LayerFaultStats()
    if ber <= 0.0:
        return None, None, st
    level, k_layer = split_level(level)
    if fm.ideal_ecc and level != "none":
        return None, None, st                      # legacy: protected layer never flips
    k_il = fm.interleave if k_layer is None else k_layer
    n_words = math.ceil(n_weights / WEIGHTS_PER_WORD)
    n_words_p = math.ceil(n_words / k_il) * k_il
    n_phys = n_words_p * L_MAX

    rng = np.random.default_rng(seed)
    lam = ber / fm.mean_burst
    m = int(rng.binomial(n_phys, lam))
    if m == 0:
        return None, None, st
    lengths_np = rng.choice([b for b, _ in fm.burst_pmf], size=m, p=[p for _, p in fm.burst_pmf])
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    starts = torch.randint(0, n_phys, (m,), generator=gen, device=device, dtype=torch.long)
    lengths = torch.as_tensor(lengths_np, device=device, dtype=torch.long)
    if int(lengths.max()) > 1:
        rep = torch.repeat_interleave(starts, lengths)
        # offset within each burst: 0..b-1
        csum = torch.cumsum(lengths, 0)
        first = torch.repeat_interleave(csum - lengths, lengths)
        offs = torch.arange(rep.numel(), device=device) - first
        pos = rep + offs
        pos = pos[pos < n_phys]
    else:
        pos = starts
    # XOR semantics: a bit flipped an even number of times is unchanged
    pos, cnt = torch.unique(pos, return_counts=True)
    pos = pos[(cnt % 2) == 1]
    word, bit = _physical_to_logical(pos, n_words_p, k_il)
    L = WORD_BITS + CHECK_BITS[level]
    keep = (word < n_words) & (bit < L)
    word, bit = word[keep], bit[keep]
    if word.numel() == 0:
        return None, None, st

    if level == "secded" and fm.decoder == "hsiao":
        return _layer_faults_hsiao(word, bit, n_words, n_weights, fm, st, device)

    kcount = torch.bincount(word, minlength=n_words)
    lands_w, due_w, mis_w = word_outcomes(level, kcount)
    hit = kcount > 0
    st.words_hit = int(hit.sum())
    st.due = int(due_w.sum())
    st.silent = int(lands_w.sum())
    st.corrected = st.words_hit - st.due - st.silent

    land_words = lands_w | (due_w if fm.due_policy == "keep" else torch.zeros_like(due_w))
    sel = land_words[word] & (bit < WORD_BITS)
    data_idx = word[sel] * WORD_BITS + bit[sel]              # linear data-bit index
    mis_words = torch.nonzero(mis_w, as_tuple=False).reshape(-1)
    if mis_words.numel():
        extra_bit = torch.randint(0, WORD_BITS, (mis_words.numel(),), generator=gen, device=device)
        data_idx = torch.cat([data_idx, mis_words * WORD_BITS + extra_bit])
        data_idx, c2 = torch.unique(data_idx, return_counts=True)
        data_idx = data_idx[(c2 % 2) == 1]

    xor = None
    if data_idx.numel():
        widx = data_idx // BITS_PER_WEIGHT
        plane = data_idx % BITS_PER_WEIGHT
        ok = widx < n_weights
        widx, plane = widx[ok], plane[ok]
        if widx.numel():
            acc = torch.zeros(n_weights, dtype=torch.int32, device=device)
            acc.index_add_(0, widx, (1 << plane).to(torch.int32))   # distinct bits -> OR
            xor = acc.to(torch.uint8)

    zero_idx = None
    if fm.due_policy == "zero" and st.due:
        dw = torch.nonzero(due_w, as_tuple=False).reshape(-1)
        zi = (dw.unsqueeze(1) * WEIGHTS_PER_WORD
              + torch.arange(WEIGHTS_PER_WORD, device=device).unsqueeze(0)).reshape(-1)
        zero_idx = zi[zi < n_weights]
    return xor, zero_idx, st


def _data_idx_to_xor(data_idx: torch.Tensor, n_weights: int, device) -> Optional[torch.Tensor]:
    if not data_idx.numel():
        return None
    widx = data_idx // BITS_PER_WEIGHT
    plane = data_idx % BITS_PER_WEIGHT
    ok = widx < n_weights
    widx, plane = widx[ok], plane[ok]
    if not widx.numel():
        return None
    acc = torch.zeros(n_weights, dtype=torch.int32, device=device)
    acc.index_add_(0, widx, (1 << plane).to(torch.int32))
    return acc.to(torch.uint8)


def _due_zero_idx(due_w: torch.Tensor, n_weights: int, device) -> torch.Tensor:
    dw = torch.nonzero(due_w, as_tuple=False).reshape(-1)
    zi = (dw.unsqueeze(1) * WEIGHTS_PER_WORD
          + torch.arange(WEIGHTS_PER_WORD, device=device).unsqueeze(0)).reshape(-1)
    return zi[zi < n_weights]


def _layer_faults_hsiao(word, bit, n_words, n_weights, fm, st, device):
    """SECDED layer with real Hsiao syndrome decoding (see hsiao_decode)."""
    hit, und, att, due_w, j = hsiao_decode(word, bit, n_words)
    land_words = und | att | (due_w if fm.due_policy == "keep" else torch.zeros_like(due_w))
    sel = land_words[word] & (bit < WORD_BITS)
    data_idx = word[sel] * WORD_BITS + bit[sel]
    aw = torch.nonzero(att, as_tuple=False).reshape(-1)
    jb = j[aw]
    dsel = jb < WORD_BITS                       # decoder flips a data bit (check-bit flips are harmless)
    data_idx = torch.cat([data_idx, aw[dsel] * WORD_BITS + jb[dsel]])
    data_idx, c2 = torch.unique(data_idx, return_counts=True)
    data_idx = data_idx[(c2 % 2) == 1]          # a correct single-error fix cancels the flip
    st.words_hit = int(hit.sum())
    st.due = int(due_w.sum())
    bad_words = torch.unique(data_idx // WORD_BITS)
    st.silent = int(bad_words.numel())
    st.corrected = st.words_hit - st.due - st.silent
    xor = _data_idx_to_xor(data_idx, n_weights, device)
    zero_idx = _due_zero_idx(due_w, n_weights, device) if (fm.due_policy == "zero" and st.due) else None
    return xor, zero_idx, st


class RealisticInjector:
    """Applies one draw of a FaultModel to a model whose layers each carry a
    protection level. Wraps the clean weights held by a FaultInjector."""

    def __init__(self, base: FaultInjector):
        self.base = base
        self.last_stats: List[LayerFaultStats] = []

    def inject(self, levels: Sequence[str], fm: FaultModel, ber: float, trial_seed: int) -> int:
        b = self.base
        touched = 0
        self.last_stats = []
        for i, (mod, clean, lvl) in enumerate(zip(b.modules, b.clean, levels)):
            xor, zidx, st = layer_faults(b.n_weights[i], lvl, fm, ber, layer_seed(trial_seed, i), b.device)
            self.last_stats.append(st)
            if xor is None and zidx is None:
                continue
            flat = clean.reshape(-1).contiguous().view(torch.uint8)
            if xor is not None:
                flat = flat ^ xor
            q = flat.view(torch.int8).clone()
            if zidx is not None:
                q[zidx] = 0
            mod.qweight.copy_(q.view_as(clean))
            touched += 1
        return touched

    def restore(self) -> None:
        self.base.restore()


def levels_from_action(action: Sequence[int], on: str = "secded") -> List[str]:
    """Binary layer-level decision -> levels (1 -> `on`, 0 -> none)."""
    return [on if int(a) else "none" for a in action]


def level_redundancy(n_weights: Sequence[int], levels: Sequence[str],
                     meta_bits_per_layer: int = LEVEL_META_BITS) -> float:
    """Storage overhead of a per-layer level assignment, as a fraction of the
    data bits (same normalisation as MemoryModel.redundancy)."""
    words = np.array([math.ceil(n / WEIGHTS_PER_WORD) for n in n_weights], dtype=np.int64)
    check = np.array([CHECK_BITS[split_level(l)[0]] for l in levels], dtype=np.int64)
    total = int(sum(n_weights)) * BITS_PER_WEIGHT
    return float((words @ check + len(levels) * meta_bits_per_layer) / total)
