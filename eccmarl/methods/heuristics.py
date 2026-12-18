"""
heuristics.py — fixed, non-learned protection rules, compared at MATCHED
memory cost.

Layer-level rules (same SECDED word model as the learned policies). A rule is
an ORDER over layers; the protected set at a redundancy target R* is built by
walking the order and protecting every layer whose parity still fits
(R(a) <= R*), so each rule yields its best configuration not exceeding the
cost of the policy it is compared with.

    size_asc        cheapest layers first (maximises the NUMBER of protected layers)
    size_desc       largest layers first
    depth_first     input-side layers first
    depth_last      output-side layers first
    random          uniformly random order (reported over `n_random` draws)
    sensitivity     one-layer-at-a-time fault sensitivity, per unit cost: the drop
                    when ONLY layer i is unprotected, divided by c_i. This is the
                    isolated per-layer signal of the closest prior work (Su et al.,
                    per-layer RL on isolated resilience) with the learning removed,
                    and costs N extra queries on the search split.
    sensitivity_loo leave-one-in variant: the gain from protecting ONLY layer i
                    in an otherwise unprotected model, per unit cost.

Bit-plane rule (a different code layout, costed by `MemoryModel.msb_redundancy`):

    msb_k           protect the k most significant bit-planes (sign bit first) of
                    EVERY weight with SECDED over packed bit-planes, k = 1..8 —
                    the classic "protect the important bits" heuristic. Its cost
                    grid is coarse, so it is reported as its own frontier and
                    matched to a policy by the largest k with R <= R*.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import config as C
from ..env import ProtectionEnv
from ..faults import ALL_PLANES, msb_plane_mask

ORDER_RULES = ("size_asc", "size_desc", "depth_first", "depth_last", "random",
               "sensitivity", "sensitivity_loo")


def fill_to_budget(env: ProtectionEnv, order: Sequence[int], r_target: float) -> List[int]:
    a = np.zeros(env.N, dtype=np.int64)
    for i in order:
        a[i] = 1
        if env.memory.redundancy(a) > r_target + 1e-12:
            a[i] = 0
    return a.tolist()


def layer_sensitivity(env: ProtectionEnv, mode: str = "isolated",
                      n_trials: Optional[int] = None) -> np.ndarray:
    """Per-layer accuracy impact on the SEARCH split, sensitivity seed block.
    isolated: drop when only layer i is unprotected.
    loo:      gain when only layer i is protected (vs. nothing protected)."""
    n_trials = n_trials or env.cfg.n_fault_trials
    P0 = env.P_0["search"]
    vals = np.zeros(env.N)
    if mode == "loo":
        base = env.evaluate([0] * env.N, n_trials=n_trials, seed_base=C.SENSITIVITY_SEED_BASE,
                            purpose="sensitivity").accuracy
    for i in range(env.N):
        a = [1] * env.N if mode == "isolated" else [0] * env.N
        a[i] = 0 if mode == "isolated" else 1
        acc = env.evaluate(a, n_trials=n_trials, seed_base=C.SENSITIVITY_SEED_BASE,
                           purpose="sensitivity").accuracy
        vals[i] = (P0 - acc) if mode == "isolated" else (acc - base)
    return vals


def rule_order(env: ProtectionEnv, rule: str, rng: Optional[np.random.Generator] = None,
               sens_cache: Optional[Dict[str, np.ndarray]] = None) -> List[int]:
    n = np.array(env.memory.n_weights)
    if rule == "size_asc":
        return list(np.argsort(n, kind="stable"))
    if rule == "size_desc":
        return list(np.argsort(-n, kind="stable"))
    if rule == "depth_first":
        return list(range(env.N))
    if rule == "depth_last":
        return list(range(env.N - 1, -1, -1))
    if rule == "random":
        return list((rng or np.random.default_rng()).permutation(env.N))
    if rule in ("sensitivity", "sensitivity_loo"):
        key = "isolated" if rule == "sensitivity" else "loo"
        if sens_cache is not None and key in sens_cache:
            s = sens_cache[key]
        else:
            s = layer_sensitivity(env, key)
            if sens_cache is not None:
                sens_cache[key] = s
        density = s / env.memory.cost
        return list(np.argsort(-density, kind="stable"))
    raise ValueError(f"unknown rule {rule!r}")


def matched_actions(env: ProtectionEnv, r_target: float, rules: Sequence[str] = ORDER_RULES,
                    n_random: int = 20, seed: int = 0,
                    sens_cache: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, List[List[int]]]:
    """{rule: [action, ...]} — one action per rule (n_random for 'random')."""
    rng = np.random.default_rng(seed)
    out: Dict[str, List[List[int]]] = {}
    for rule in rules:
        reps = n_random if rule == "random" else 1
        out[rule] = [fill_to_budget(env, rule_order(env, rule, rng, sens_cache), r_target)
                     for _ in range(reps)]
    return out


def msb_matched(env: ProtectionEnv, r_target: float) -> Optional[Dict[str, object]]:
    """Largest k whose MSB-k bit-plane protection fits under r_target."""
    best = None
    for k in range(0, 9):
        r = env.memory.msb_redundancy(k)
        if r <= r_target + 1e-12:
            best = {"k": k, "redundancy": r, "plane_masks": [msb_plane_mask(k)] * env.N}
    return best


def msb_frontier(env: ProtectionEnv) -> List[Dict[str, object]]:
    return [{"k": k, "redundancy": env.memory.msb_redundancy(k),
             "plane_masks": [msb_plane_mask(k)] * env.N} for k in range(0, 9)]


def full_and_none(env: ProtectionEnv) -> Dict[str, List[int]]:
    return {"unprotected": [0] * env.N, "full_secded": [1] * env.N}
