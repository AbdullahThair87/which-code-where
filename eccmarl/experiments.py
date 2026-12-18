"""
experiments.py — run grids of (method, alpha, seed[, budget]) and build the
held-out comparison report.

Directory layout (all under runs/<experiment_id>/):

    <method>[_<tag>]/a0.200_s0/result.json      selected policy + search-split metrics
                                /train_log.jsonl
                                /heldout.json   filled in by `build_report`
    report/heldout_all.json                     every arm, every block
    report/*.csv                                tables for the paper

Every finished run is skipped on re-invocation, so a Colab/RunPod disconnect
only costs the run in progress (QMIX runs also resume mid-run from checkpoints).
"""

from __future__ import annotations

import csv
import glob
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .env import ProtectionEnv
from .evaluation import (DEFAULT_BER_SWEEP, add_recovered, ber_sweep, heldout_eval,
                         hypervolume, paired_compare, pareto_front, reference_arms)
from .methods.common import RunResult, run_dir
from .methods.heuristics import ORDER_RULES, matched_actions, msb_frontier, msb_matched, rule_order
from .methods.marl import MIXERS, train_marl
from .methods.search import SEARCHERS, run_search
from .methods.sequential import train_sequential

SEQUENTIAL = ("sequential_dense", "sequential_hybrid")
ALL_METHODS = MIXERS + SEQUENTIAL + SEARCHERS
PAPER_ALPHAS = [0.1, 0.2, 0.3, 0.4]
PAPER_SEEDS = [0, 1, 2]


def run_method(env: ProtectionEnv, method: str, alpha: float, seed: Optional[int],
               budget: Optional[int] = None, tag: str = "", force: bool = False,
               verbose: bool = True) -> RunResult:
    out = run_dir(env, method, alpha, seed, tag)
    res_path = os.path.join(out, "result.json")
    if os.path.isfile(res_path) and not force:
        if verbose:
            print(f"skip (done): {res_path}")
        return RunResult.load(res_path)
    os.makedirs(out, exist_ok=True)
    env.cfg.save(os.path.join(out, "config.json"))
    if method in MIXERS:
        return train_marl(env, alpha, seed, mixer=method, budget=budget, out_dir=out, verbose=verbose)
    if method in SEQUENTIAL:
        return train_sequential(env, alpha, seed, dense=(method == "sequential_dense"),
                                budget=budget, out_dir=out, verbose=verbose)
    if method in SEARCHERS:
        return run_search(env, method, alpha, seed, budget=budget, out_dir=out, verbose=verbose)
    raise ValueError(f"unknown method {method!r}; choose from {ALL_METHODS}")


def run_grid(env: ProtectionEnv, methods: Sequence[str], alphas: Sequence[float],
             seeds: Sequence[Optional[int]], budget: Optional[int] = None, tag: str = "",
             force: bool = False) -> List[RunResult]:
    out = []
    for m in methods:
        for a in alphas:
            for s in seeds:
                t = time.time()
                r = run_method(env, m, a, s, budget, tag, force)
                se = r.search_eval
                print(f"== {m:18s} a={a:.2f} s={s}  R={se['redundancy']:.4f} "
                      f"acc(search)={se['accuracy']:.4f}  ({time.time() - t:.0f}s)", flush=True)
                out.append(r)
    return out


def collect_runs(env: ProtectionEnv) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(os.path.join(env.cfg.run_dir, "*", "a*_s*", "result.json"))):
        r = RunResult.load(path)
        group = os.path.basename(os.path.dirname(os.path.dirname(path)))
        rows.append({"group": group, "path": os.path.dirname(path), "result": r})
    return rows


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def _cached_heldout(env, run_path: str, action: List[int]) -> Dict[str, Any]:
    p = os.path.join(run_path, "heldout.json")
    bits = "".join(map(str, action))
    if os.path.isfile(p):
        with open(p) as fh:
            d = json.load(fh)
        if d.get("action_bits") == bits and d.get("n_blocks") == env.cfg.heldout_blocks:
            return d
    d = heldout_eval(env, action=action)
    d["n_blocks"] = env.cfg.heldout_blocks
    with open(p, "w") as fh:
        json.dump(d, fh, indent=2)
    return d


def build_report(env: ProtectionEnv, baseline_rules: Sequence[str] = ORDER_RULES,
                 n_random: int = 10, ber_values: Sequence[float] = DEFAULT_BER_SWEEP,
                 ber_sweep_groups: Iterable[str] = ("qmix",), reference_group: str = "qmix",
                 verbose: bool = True) -> Dict[str, Any]:
    """Held-out evaluation of every finished run + matched-cost baselines +
    paired statistics + BER sweep. Writes report/heldout_all.json and CSVs."""
    cfg = env.cfg
    rep_dir = os.path.join(cfg.run_dir, "report")
    os.makedirs(rep_dir, exist_ok=True)
    env.reset_counters()

    arms = reference_arms(env)
    unprot_acc = arms["unprotected"]["accuracy"]
    da_unprot = arms["unprotected"]["delta_a"]

    # 1) Every learned / searched policy on the held-out split.
    runs = []
    for row in collect_runs(env):
        r: RunResult = row["result"]
        h = add_recovered(_cached_heldout(env, row["path"], r.best_action), unprot_acc)
        runs.append({"group": row["group"], "method": r.method, "alpha": r.alpha, "seed": r.seed,
                     "budget": r.budget, "wall_time_sec": r.wall_time_sec,
                     "iterations": r.iterations, "converged": r.converged,
                     "train_queries": r.counters.get("train", {}).get("queries"),
                     "train_fresh_evals": r.counters.get("train", {}).get("fresh_evals"),
                     "search": r.search_eval, "heldout": h})
        if verbose:
            print(f"heldout {row['group']:22s} a={r.alpha:.2f} s={r.seed}: "
                  f"acc={h['accuracy']:.4f}±{h['accuracy_block_std']:.4f} R/Rmax={h['r_over_rmax']:.3f}")

    # 2) Heuristics at the cost of every reference-group policy, paired with it.
    sens_cache: Dict[str, np.ndarray] = {}
    matched = []
    for run in [x for x in runs if x["group"] == reference_group]:
        R = run["heldout"]["redundancy"]
        cand = matched_actions(env, R, baseline_rules, n_random=n_random, seed=0, sens_cache=sens_cache)
        for rule, acts in cand.items():
            evals = [heldout_eval(env, action=a) for a in acts]
            best = max(evals, key=lambda e: e["accuracy"]) if rule != "random" else None
            rep = evals[0] if rule != "random" else _mean_eval(evals)
            matched.append({"reference": f"{run['group']}/a{run['alpha']:.2f}/s{run['seed']}",
                            "reference_R": R, "rule": rule, "heldout": rep,
                            "random_best": best if rule == "random" else None,
                            "paired_vs_reference": paired_compare(run["heldout"]["blocks"], rep["blocks"])})
        mm = msb_matched(env, R)
        if mm is not None:
            e = heldout_eval(env, plane_masks=mm["plane_masks"], redundancy=mm["redundancy"])
            matched.append({"reference": f"{run['group']}/a{run['alpha']:.2f}/s{run['seed']}",
                            "reference_R": R, "rule": f"msb_{mm['k']}", "heldout": e,
                            "paired_vs_reference": paired_compare(run["heldout"]["blocks"], e["blocks"])})

    # 3) Full heuristic frontiers (independent of any policy).
    frontiers: Dict[str, List[Dict[str, Any]]] = {}
    for rule in [r for r in baseline_rules if r != "random"]:
        pts = []
        order = rule_order(env, rule, np.random.default_rng(0), sens_cache)
        a = np.zeros(env.N, dtype=np.int64)
        for i in order:
            a[i] = 1
            e = heldout_eval(env, action=a.tolist())
            pts.append({"r_over_rmax": e["r_over_rmax"], "accuracy": e["accuracy"],
                        "delta_a": e["delta_a"], "delta_a_worst": e["delta_a_worst"]})
        frontiers[rule] = pts
    frontiers["msb_bitplane"] = []
    for m in msb_frontier(env):
        e = heldout_eval(env, plane_masks=m["plane_masks"], redundancy=m["redundancy"])
        frontiers["msb_bitplane"].append({"k": m["k"], "r_over_rmax": e["r_over_rmax"],
                                          "accuracy": e["accuracy"], "delta_a": e["delta_a"],
                                          "delta_a_worst": e["delta_a_worst"]})

    # 4) Hypervolume. Learned/searched groups: one point per (alpha, seed) run.
    #    Heuristics: their configurations MATCHED to the reference group's
    #    policies, i.e. the same number of points at the same costs — comparing
    #    a rule's full N-point frontier with 4 alpha points would favour the rule.
    hv = {}
    for g in sorted({x["group"] for x in runs}):
        hv[g] = hypervolume([x["heldout"] for x in runs if x["group"] == g], da_unprot)
    for rule in sorted({m["rule"].split("_")[0] if m["rule"].startswith("msb_") else m["rule"]
                        for m in matched}):
        pts = [m["heldout"] for m in matched
               if (m["rule"] == rule) or (rule == "msb" and m["rule"].startswith("msb_"))]
        hv[f"matched:{rule}"] = hypervolume(pts, da_unprot)

    # 5) Pairwise method comparisons at matched (alpha, seed), block-paired.
    pairs = []
    by_key = {(x["group"], x["alpha"], x["seed"]): x for x in runs}
    groups = sorted({x["group"] for x in runs})
    for g in groups:
        if g == reference_group:
            continue
        for (gg, a, s), x in by_key.items():
            if gg != reference_group or (g, a, s) not in by_key:
                continue
            y = by_key[(g, a, s)]
            pairs.append({"a": reference_group, "b": g, "alpha": a, "seed": s,
                          "R_a": x["heldout"]["redundancy"], "R_b": y["heldout"]["redundancy"],
                          **paired_compare(x["heldout"]["blocks"], y["heldout"]["blocks"])})

    # 6) BER robustness of the selected policies.
    ber_rows = []
    for x in runs:
        if x["group"] in ber_sweep_groups:
            for e in ber_sweep(env, [int(c) for c in x["heldout"]["action_bits"]], ber_values):
                ber_rows.append({"group": x["group"], "alpha": x["alpha"], "seed": x["seed"],
                                 "ber": e["ber"], "accuracy": e["accuracy"],
                                 "delta_a_worst": e["delta_a_worst"], "sdc": e["sdc"]})
    for name, act in (("unprotected", [0] * env.N),):
        for e in ber_sweep(env, act, ber_values):
            ber_rows.append({"group": name, "alpha": None, "seed": None, "ber": e["ber"],
                             "accuracy": e["accuracy"], "delta_a_worst": e["delta_a_worst"], "sdc": e["sdc"]})

    report = {"experiment": cfg.experiment_id, "config": cfg.to_dict(),
              "memory": {"layers": env.layer_names, "n_weights": list(env.memory.n_weights),
                         "r_max": env.r_max, "total_bits": env.memory.total_bits},
              "reference_arms": arms, "runs": runs, "matched_baselines": matched,
              "heuristic_frontiers": frontiers, "hypervolume": hv, "paired_method_comparisons": pairs,
              "ber_sweep": ber_rows, "sensitivity": {k: v.tolist() for k, v in sens_cache.items()},
              "eval_counters": env.counters()}
    with open(os.path.join(rep_dir, "heldout_all.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    write_tables(report, rep_dir)
    return report


def _mean_eval(evals: List[Dict[str, Any]]) -> Dict[str, Any]:
    blocks = np.mean([e["blocks"] for e in evals], axis=0)
    base = dict(evals[0])
    base.update({"accuracy": float(np.mean([e["accuracy"] for e in evals])),
                 "accuracy_block_std": float(np.std([e["accuracy"] for e in evals])),
                 "delta_a": float(np.mean([e["delta_a"] for e in evals])),
                 "delta_a_worst": float(np.mean([e["delta_a_worst"] for e in evals])),
                 "redundancy": float(np.mean([e["redundancy"] for e in evals])),
                 "r_over_rmax": float(np.mean([e["r_over_rmax"] for e in evals])),
                 "blocks": blocks.tolist(), "action_bits": None, "n_draws": len(evals)})
    return base


def write_tables(report: Dict[str, Any], rep_dir: str) -> None:
    def dump(name, rows):
        if not rows:
            return
        keys = list({k: None for r in rows for k in r})
        with open(os.path.join(rep_dir, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader(); w.writerows(rows)

    rows = []
    for name, e in report["reference_arms"].items():
        rows.append({"arm": name, "alpha": None, "seed": None, "R": e["redundancy"],
                     "R_over_Rmax": e["r_over_rmax"], "accuracy": e["accuracy"],
                     "block_std": e["accuracy_block_std"], "mean_dA": e["delta_a"],
                     "dA_worst": e["delta_a_worst"], "within_tol": e["within_tol"], "sdc": e["sdc"]})
    for x in report["runs"]:
        e = x["heldout"]
        rows.append({"arm": x["group"], "alpha": x["alpha"], "seed": x["seed"], "R": e["redundancy"],
                     "R_over_Rmax": e["r_over_rmax"], "accuracy": e["accuracy"],
                     "block_std": e["accuracy_block_std"], "mean_dA": e["delta_a"],
                     "dA_worst": e["delta_a_worst"], "within_tol": e["within_tol"], "sdc": e["sdc"],
                     "recovered": e.get("recovered_fraction"), "wall_s": round(x["wall_time_sec"], 1),
                     "train_queries": x["train_queries"], "converged": x["converged"]})
    rows.sort(key=lambda r: r["R"])
    dump("table_heldout.csv", rows)

    agg: Dict[tuple, List[Dict[str, Any]]] = {}
    for x in report["runs"]:
        agg.setdefault((x["group"], x["alpha"]), []).append(x)
    arows = []
    for (g, a), xs in sorted(agg.items()):
        acc = [x["heldout"]["accuracy"] for x in xs]
        R = [x["heldout"]["redundancy"] for x in xs]
        arows.append({"method": g, "alpha": a, "n_seeds": len(xs),
                      "acc_mean": float(np.mean(acc)), "acc_std_seeds": float(np.std(acc, ddof=1)) if len(xs) > 1 else 0.0,
                      "R_mean": float(np.mean(R)), "R_std_seeds": float(np.std(R, ddof=1)) if len(xs) > 1 else 0.0,
                      "R_over_Rmax_mean": float(np.mean([x["heldout"]["r_over_rmax"] for x in xs])),
                      "dA_worst_max": float(max(x["heldout"]["delta_a_worst"] for x in xs)),
                      "all_within_tol": all(x["heldout"]["within_tol"] for x in xs),
                      "wall_s_mean": float(np.mean([x["wall_time_sec"] for x in xs])),
                      "train_queries_mean": float(np.mean([x["train_queries"] or 0 for x in xs]))})
    dump("table_by_method_alpha.csv", arows)

    dump("table_matched_baselines.csv", [
        {"reference": m["reference"], "reference_R": m["reference_R"], "rule": m["rule"],
         "R": m["heldout"]["redundancy"], "accuracy": m["heldout"]["accuracy"],
         "dA_worst": m["heldout"]["delta_a_worst"],
         "ref_minus_rule": m["paired_vs_reference"]["mean_diff"],
         "ci95_lo": m["paired_vs_reference"]["ci95"][0], "ci95_hi": m["paired_vs_reference"]["ci95"][1],
         "wilcoxon_p": m["paired_vs_reference"]["wilcoxon_p"],
         "ranges_disjoint": m["paired_vs_reference"]["ranges_disjoint"]}
        for m in report["matched_baselines"]])
    dump("table_hypervolume.csv", [{"arm": k, "hypervolume": v} for k, v in
                                   sorted(report["hypervolume"].items(), key=lambda kv: -kv[1])])
    dump("table_pairs.csv", [{k: (v if not isinstance(v, list) else f"[{v[0]:.4f},{v[1]:.4f}]")
                              for k, v in p.items()} for p in report["paired_method_comparisons"]])
    dump("table_ber_sweep.csv", report["ber_sweep"])
