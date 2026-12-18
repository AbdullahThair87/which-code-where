"""
match_all.py - cost-matched comparison of EVERY finished run (all methods, not
only QMIX) with the ranking rules.

For each run in a held-out report, each rule's order is filled to the run's
exact redundancy (fill_to_budget: layers that do not fit are skipped and the
fill continues down the order), the resulting policy is evaluated with the SAME
held-out protocol and fault-seed blocks, and the run is compared with it block
by block (paired Wilcoxon + bootstrap CI). Identical rule policies are
evaluated once. Progress is checkpointed, so an interrupted job resumes.

    python -m eccmarl match-all --report path/to/heldout_all.json
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .evaluation import heldout_eval, paired_compare
from .methods.heuristics import fill_to_budget, rule_order

DEFAULT_RULES = ("sensitivity", "sensitivity_loo", "depth_first", "size_asc")


def match_all(env, report: Dict[str, Any], rules: Sequence[str] = DEFAULT_RULES,
              out_path: Optional[str] = None, verbose: bool = True) -> Dict[str, Any]:
    cache_path = (out_path + ".cache.json") if out_path else None
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path and os.path.exists(cache_path):
        cache = json.load(open(cache_path))
    sens: Dict[str, np.ndarray] = {}
    if "sensitivity" in report:          # reuse the report's measured sensitivities (same seeds)
        sens = {k: np.asarray(v) for k, v in report["sensitivity"].items()}
    orders = {r: rule_order(env, r, np.random.default_rng(0), sens) for r in rules}

    t0 = time.time()
    todo = {}
    for run in report["runs"]:
        R = run["heldout"]["redundancy"]
        for rule in rules:
            a = fill_to_budget(env, orders[rule], R)
            todo["".join(map(str, a))] = a
    if verbose:
        print(f"[match-all] {len(report['runs'])} runs x {len(rules)} rules -> {len(todo)} distinct policies "
              f"({len(cache)} cached)", flush=True)
    for k, (bits, a) in enumerate(todo.items()):
        if bits in cache:
            continue
        h = heldout_eval(env, action=a)
        cache[bits] = {"accuracy": h["accuracy"], "r_over_rmax": h["r_over_rmax"],
                       "redundancy": h["redundancy"], "blocks": h["blocks"],
                       "delta_a_worst": h["delta_a_worst"]}
        if cache_path and (k % 5 == 0):
            json.dump(cache, open(cache_path, "w"))
        if verbose:
            print(f"  [{k + 1}/{len(todo)}] {bits} R/Rmax={h['r_over_rmax']:.3f} acc={h['accuracy']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    if cache_path:
        json.dump(cache, open(cache_path, "w"))

    rows: List[Dict[str, Any]] = []
    for run in report["runs"]:
        R = run["heldout"]["redundancy"]
        row = {"group": run["group"], "alpha": run["alpha"], "seed": run["seed"],
               "R_over_Rmax": run["heldout"]["r_over_rmax"], "acc": run["heldout"]["accuracy"], "rules": {}}
        for rule in rules:
            bits = "".join(map(str, fill_to_budget(env, orders[rule], R)))
            c = cache[bits]
            cmp_ = paired_compare(run["heldout"]["blocks"], c["blocks"])   # run minus rule
            row["rules"][rule] = {"acc": c["accuracy"], "R_over_Rmax": c["r_over_rmax"], "action": bits,
                                  "run_minus_rule": cmp_["mean_diff"], "ci95": cmp_["ci95"],
                                  "wilcoxon_p": cmp_["wilcoxon_p"]}
        rows.append(row)
    out = {"rules": list(rules), "rows": rows, "n_distinct_policies": len(todo),
           "seconds": time.time() - t0}
    if out_path:
        json.dump(out, open(out_path, "w"), indent=1)
    return out
