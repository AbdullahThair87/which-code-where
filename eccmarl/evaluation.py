"""
evaluation.py — every number that goes into the paper.

Held-out protocol (unchanged from the manuscript, Sec. IV-F): each policy is
re-evaluated on the held-out split over `heldout_blocks` (10) independent
fault-seed blocks of `heldout_trials_per_block` (10) Monte-Carlo draws. Blocks
start at HELDOUT_SEED_BASE + b * HELDOUT_SEED_STRIDE, disjoint from every seed
used in training, selection or sensitivity probing. Reported: mean accuracy,
std ACROSS block means, worst-block drop dA_worst, SDC, and whether the budget
dA <= a_tol holds on the worst block. Two reference arms bracket every table:
unprotected and full SECDED (which must return P_0 exactly — an injector check).

Because every arm is evaluated on the SAME blocks (common random numbers),
two arms can be compared per block: `paired_compare` reports the mean
difference, a bootstrap 95% CI over blocks, the Wilcoxon signed-rank p-value,
and whether the arms' block ranges are disjoint.

New in this rewrite:
  * held-out evaluation for EVERY training seed (the paper had seed 0 only);
  * matched-cost comparisons against every heuristic / optimiser;
  * BER robustness sweep of the selected policies (sensitivity S1);
  * frontier summaries: hypervolume and accuracy-at-matched-cost curves.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import config as C
from .env import ProtectionEnv
from .faults import ALL_PLANES, plane_masks_from_action


def block_seed(b: int) -> int:
    return C.HELDOUT_SEED_BASE + b * C.HELDOUT_SEED_STRIDE


def heldout_eval(env: ProtectionEnv, *, action: Optional[Sequence[int]] = None,
                 plane_masks: Optional[Sequence[int]] = None, redundancy: Optional[float] = None,
                 ber: Optional[float] = None, split: str = "heldout",
                 with_sdc: bool = True) -> Dict[str, Any]:
    cfg = env.cfg
    if cfg.heldout_trials_per_block > C.HELDOUT_SEED_STRIDE:
        raise ValueError("trials per block exceed the block stride; blocks would overlap")
    if action is not None:
        plane_masks = plane_masks_from_action(action)
        redundancy = env.memory.redundancy(action)
    assert plane_masks is not None and redundancy is not None
    P0 = env.P_0[split]
    blocks, sdcs, within = [], [], []
    for b in range(cfg.heldout_blocks):
        r = env.evaluate_planes(plane_masks, split=split, n_trials=cfg.heldout_trials_per_block,
                                seed_base=block_seed(b), purpose="heldout", ber=ber,
                                with_sdc=with_sdc, redundancy=redundancy)
        blocks.append(r.accuracy)
        within.append(r.accuracy_std)
        if with_sdc:
            sdcs.append(r.sdc)
    blocks_a = np.array(blocks)
    worst = float(P0 - blocks_a.min())
    return {
        "P_0": P0, "ber": cfg.ber if ber is None else ber,
        "redundancy": float(redundancy), "r_over_rmax": float(redundancy / env.r_max),
        "accuracy": float(blocks_a.mean()), "accuracy_block_std": float(blocks_a.std(ddof=0)),
        "mean_within_block_std": float(np.mean(within)),
        "delta_a": float(P0 - blocks_a.mean()), "delta_a_worst": worst,
        "within_tol": bool(worst <= cfg.a_tol),
        "budget_used_worst": float(worst / cfg.a_tol),
        "recovered_fraction": None,
        "sdc": float(np.mean(sdcs)) if sdcs else None,
        "blocks": [float(x) for x in blocks],
        "protected_layers": None if action is None else int(np.sum(action)),
        "action_bits": None if action is None else "".join(str(int(x)) for x in action),
    }


def reference_arms(env: ProtectionEnv, ber: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    arms = {"unprotected": heldout_eval(env, action=[0] * env.N, ber=ber),
            "full_secded": heldout_eval(env, action=[1] * env.N, ber=ber)}
    full = arms["full_secded"]
    if abs(full["accuracy"] - full["P_0"]) > 1e-12 or full["accuracy_block_std"] > 1e-12:
        raise RuntimeError("full protection did not return P_0 exactly — fault injector is broken")
    return arms


def add_recovered(rec: Dict[str, Any], unprotected_acc: float) -> Dict[str, Any]:
    gap = rec["P_0"] - unprotected_acc
    rec["recovered_fraction"] = float((rec["accuracy"] - unprotected_acc) / gap) if gap > 0 else None
    return rec


# ---------------------------------------------------------------------------
# Paired statistics across fault blocks
# ---------------------------------------------------------------------------

def paired_compare(a_blocks: Sequence[float], b_blocks: Sequence[float], n_boot: int = 10_000,
                   seed: int = 0) -> Dict[str, Any]:
    """Arm A minus arm B, block by block (same fault seeds for both)."""
    a, b = np.asarray(a_blocks, float), np.asarray(b_blocks, float)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, d.size), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = float("nan")
    return {"mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)], "wilcoxon_p": p,
            "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "ranges_disjoint": bool(a.min() > b.max() or b.min() > a.max())}


# ---------------------------------------------------------------------------
# Frontier summaries
# ---------------------------------------------------------------------------

def pareto_front(points: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Non-dominated points, minimising (r_over_rmax, delta_a)."""
    pts = sorted(points, key=lambda p: (p["r_over_rmax"], p["delta_a"]))
    front, best = [], math.inf
    for p in pts:
        if p["delta_a"] < best - 1e-15:
            front.append(p); best = p["delta_a"]
    return front


def hypervolume(points: List[Dict[str, float]], da_ref: float, r_ref: float = 1.0) -> float:
    """Area dominated by the front in the (R/R_max, dA/da_ref) unit square.
    Larger is better; 1.0 would be 'zero cost and zero damage'."""
    if da_ref <= 0:
        return 0.0
    pts = [dict(p, delta_a=max(0.0, p["delta_a"])) for p in points]   # lucky draws: no credit
    front = pareto_front([p for p in pts if p["r_over_rmax"] <= r_ref and p["delta_a"] <= da_ref])
    # Staircase integral: each front point dominates the region from its own
    # cost up to the next (more expensive) front point.
    hv = 0.0
    fr = sorted(front, key=lambda p: p["r_over_rmax"])
    for i, p in enumerate(fr):
        r_next = fr[i + 1]["r_over_rmax"] if i + 1 < len(fr) else r_ref
        hv += (r_next - p["r_over_rmax"]) / r_ref * (1 - p["delta_a"] / da_ref)
    return float(hv)


def accuracy_at_cost(points: List[Dict[str, float]], grid: Sequence[float]) -> List[Optional[float]]:
    """Best accuracy achievable at R/R_max <= g for each g (step interpolation)."""
    out = []
    for g in grid:
        feas = [p["accuracy"] for p in points if p["r_over_rmax"] <= g + 1e-12]
        out.append(max(feas) if feas else None)
    return out


def ber_sweep(env: ProtectionEnv, action: Sequence[int], bers: Sequence[float]) -> List[Dict[str, Any]]:
    return [heldout_eval(env, action=action, ber=b) for b in bers]


DEFAULT_BER_SWEEP = [1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2]
