"""
codealloc.py — per-layer choice of the protection CODE under one memory budget
(article 2, pilot).

Every layer i picks one option o from a menu (none, parity, SECDED, DEC-TED,
optionally with 2- or 4-way bit interleaving). The cost of an option is its
check bits, c_i(o) = words_i * check_bits(o) (interleaving changes the physical
layout, not the number of check bits). The damage of an option is measured
once per layer against a strong reference configuration,

    D_i(o) = A(ref) - A(ref with layer i set to o),

and the allocation that minimises the summed damage within a budget B is the
multiple-choice knapsack problem

    min  sum_i D_i(o_i)   s.t.  sum_i c_i(o_i) <= B,

solved exactly here by merging per-layer Pareto fronts (cost, damage). The
pilot compares the knapsack allocation with uniform codes and with the
prior-work layer ranking (SECDED on/off, ranked by damage per check bit) at
equal cost, on held-out images and fault draws.

    python -m eccmarl.codealloc --model resnet18 --dataset cifar10 \
        --faults burst0.30:1e-3 iid:3e-3 --out runs/codealloc_pilot
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import config as C
from .config import ExperimentConfig, WEIGHTS_PER_WORD
from .faultmodels import CHECK_BITS, get_fault_model, level_redundancy, split_level

MENU_CODES = ("none", "parity", "secded", "dected")
MENU_FULL = ("none", "parity", "secded", "secded_il2", "secded_il4", "dected", "dected_il4")
REFERENCE = "dected_il4"


def option_cost(n_weights: int, option: str) -> int:
    return math.ceil(n_weights / WEIGHTS_PER_WORD) * CHECK_BITS[split_level(option)[0]]


# ---------------------------------------------------------------------------
# Exact multiple-choice knapsack by Pareto-front merging
# ---------------------------------------------------------------------------
def mckp_front(costs: Sequence[Sequence[int]], damages: Sequence[Sequence[float]]):
    """Pareto front of (total cost, total damage, choice indices) over all
    assignments of one option per layer. Exact: an assignment is dropped only
    if another one is no more expensive and no more damaging."""
    front: List[Tuple[int, float, Tuple[int, ...]]] = [(0, 0.0, ())]
    for c_i, d_i in zip(costs, damages):
        cand = [(c + c_i[o], d + d_i[o], ch + (o,)) for c, d, ch in front for o in range(len(c_i))]
        cand.sort(key=lambda x: (x[0], x[1]))
        front, best = [], math.inf
        for c, d, ch in cand:
            if d < best - 1e-12:
                front.append((c, d, ch))
                best = d
    return front


def mckp_solve(front, budget: int):
    feas = [f for f in front if f[0] <= budget]
    return min(feas, key=lambda f: (f[1], f[0])) if feas else None


# ---------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------
def parse_fault(spec: str):
    name, ber = spec.split(":")
    return name, float(ber)


def run_pilot(model: str, dataset: str, faults: Sequence[str], out_dir: str,
              probe_trials: int = 8, heldout_trials: int = 20,
              budget_fracs: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)) -> Dict:
    from .env import build_env
    cfg = ExperimentConfig(model=model, dataset=dataset, fault_model="iid")
    env = build_env(cfg)
    N, nw = env.N, list(env.memory.n_weights)
    os.makedirs(out_dir, exist_ok=True)
    report = {"model": model, "dataset": dataset, "layers": list(env.layer_names), "n_weights": nw,
              "P0": env.P_0, "settings": []}
    secded_all_bits = sum(option_cost(n, "secded") for n in nw)
    for spec in faults:
        fm_name, ber = parse_fault(spec)
        fm = get_fault_model(fm_name)
        t0 = time.time()
        S = {"fault_model": fm_name, "ber": ber}

        def acc(levels, split, trials, seed):
            return env.evaluate_levels(levels, split=split, n_trials=trials, seed_base=seed,
                                       purpose="sensitivity", ber=ber, fault_model=fm).accuracy

        # 1. per-layer, per-option damage on the search split (probe seeds)
        ref = [REFERENCE] * N
        a_ref = acc(ref, "search", probe_trials, C.SENSITIVITY_SEED_BASE)
        D = np.zeros((N, len(MENU_FULL)))
        for i in range(N):
            for j, o in enumerate(MENU_FULL):
                if o == REFERENCE:
                    continue
                lv = list(ref); lv[i] = o
                D[i, j] = a_ref - acc(lv, "search", probe_trials, C.SENSITIVITY_SEED_BASE)
        S["a_ref_search"] = a_ref
        S["damage"] = D.tolist()
        S["menu"] = list(MENU_FULL)
        print(f"[{model} {spec}] damage table done in {time.time()-t0:.0f}s", flush=True)

        # 2. exact MCKP fronts for the two menus
        results = []
        for menu_name, menu in (("codes", MENU_CODES), ("codes+il", MENU_FULL)):
            idx = [MENU_FULL.index(o) for o in menu]
            costs = [[option_cost(nw[i], o) for o in menu] for i in range(N)]
            dmg = [[max(D[i, j], 0.0) for j in idx] for i in range(N)]
            front = mckp_front(costs, dmg)
            for f in budget_fracs:
                B = int(f * secded_all_bits)
                sol = mckp_solve(front, B)
                if sol is None:
                    continue
                levels = [menu[k] for k in sol[2]]
                results.append({"policy": f"mckp[{menu_name}]", "budget_frac": f, "levels": levels,
                                "pred_damage": sol[1]})
        # 3. prior-work ranking: SECDED on/off by damage per check bit
        j_none = MENU_FULL.index("none")
        gain = D[:, j_none]           # damage when unprotected vs reference
        order = np.argsort(-gain / np.array([option_cost(n, "secded") for n in nw]))
        for f in budget_fracs:
            B = int(f * secded_all_bits)
            lv, used = ["none"] * N, 0
            for i in order:
                c = option_cost(nw[i], "secded")
                if used + c <= B:
                    lv[i] = "secded"; used += c
            results.append({"policy": "rank[secded]", "budget_frac": f, "levels": lv})
        # 4. uniform codes
        for o in ("none", "parity", "secded", "secded_il4", "dected", "dected_il4"):
            results.append({"policy": f"uniform[{o}]", "levels": [o] * N})

        # 5. held-out evaluation, paired on the same fault draws
        for r in results:
            ev = env.evaluate_levels(r["levels"], split="heldout", n_trials=heldout_trials,
                                     seed_base=C.HELDOUT_SEED_BASE, purpose="heldout", ber=ber,
                                     fault_model=fm)
            r["acc"] = ev.accuracy
            r["per_trial"] = list(ev.per_trial)
            r["bits_frac_of_secded"] = sum(option_cost(n, o) for n, o in zip(nw, r["levels"])) / secded_all_bits
            r["redundancy"] = level_redundancy(nw, r["levels"])
            print(f"  {r['policy']:22s} f={r.get('budget_frac', '-')!s:5s} "
                  f"bits={r['bits_frac_of_secded']:.3f}xSECDED acc={100*r['acc']:.2f}", flush=True)
        S["results"] = results
        S["seconds"] = time.time() - t0
        report["settings"].append(S)
        with open(os.path.join(out_dir, "pilot.json"), "w") as fh:
            json.dump(report, fh)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--faults", nargs="+", default=["burst0.30:1e-3", "iid:3e-3"])
    ap.add_argument("--probe-trials", type=int, default=8)
    ap.add_argument("--heldout-trials", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or f"runs/codealloc_pilot_{a.model}_{a.dataset}"
    run_pilot(a.model, a.dataset, a.faults, out, a.probe_trials, a.heldout_trials)


if __name__ == "__main__":
    main()
