"""
interaction.py — is the protection problem additive under a given fault model?

If the accuracy damage of leaving a SET of layers unprotected is (close to)
the sum of the layers' individual damages, and the ranking of layers by their
marginal damage does not depend on what else is unprotected, then a
one-pass ranking rule (protect the most damaging layers first) is essentially
optimal and no amount of coordination — QMIX, VDN or any search — can beat it.
Multi-agent credit assignment only pays off where layers INTERACT.

This module measures that directly, on one fault model and BER, with common
random numbers (every configuration is evaluated on the same fault draws, so
differences are paired and their standard errors are small):

  D(S)        accuracy(all protected) - accuracy(layers in S unprotected)
  singles     D({i}) for every layer
  pairs       I(i,j) = D({i,j}) - D({i}) - D({j})       (0 = additive)
  subsets     rho(S) = D(S) / sum_{i in S} D({i})         (1 = additive,
              >1 synergistic, <1 saturating) for random S of several sizes
  contexts    marginal damage of every layer i given a random context C of
              already-unprotected layers, m_i(C) = D(C + {i}) - D(C), and the
              Kendall tau between the ranking of m_i(C) and of D({i}). A tau
              near 1 in every context means ranking rules are near-optimal.

"All protected" means every layer at `level` (SECDED by default). Under the
realistic models a protected layer still has residual damage (DUE zeroing,
miscorrection), which is part of what is being measured.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .data import Split
from .faultmodels import LayerFaultStats, get_fault_model

INTERACTION_SEED_BASE = 800_000_000


def _kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 2:
        return float("nan")
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s / (n * (n - 1) / 2))


class _Evaluator:
    """Paired (common-random-number) evaluator on a fixed image subset."""

    def __init__(self, env, fm_name: str, ber: float, level: str, n_images: int, n_trials: int,
                 seed_base: int, split: str = "heldout"):
        self.env, self.ber, self.level = env, float(ber), level
        self.fm = get_fault_model(fm_name)
        self.n_trials, self.seed_base = int(n_trials), int(seed_base)
        base = env.splits[split]
        self.split = Split(base.images[:n_images], base.labels[:n_images])
        self.N = env.N
        self.cache: Dict[tuple, np.ndarray] = {}
        self.n_evals = 0
        self.seconds = 0.0

    @torch.no_grad()
    def acc(self, unprotected: Sequence[int]) -> np.ndarray:
        key = tuple(sorted(int(i) for i in unprotected))
        if key in self.cache:
            return self.cache[key]
        lv = [self.level] * self.N
        for i in key:
            lv[i] = "none"
        t0 = time.time()
        out = np.empty(self.n_trials)
        env = self.env
        for t in range(self.n_trials):
            env.rinjector.inject(lv, self.fm, self.ber, self.seed_base + t)
            preds = env._predict(self.split)
            env.rinjector.restore()
            out[t] = float((preds == self.split.labels).float().mean().item())
        self.seconds += time.time() - t0
        self.n_evals += 1
        self.cache[key] = out
        return out

    def ecc_stats(self, n_draws: int = 3) -> Dict[str, float]:
        """Word-level decoder statistics with every layer at `level`."""
        env = self.env
        tot = LayerFaultStats()
        for t in range(n_draws):
            env.rinjector.inject([self.level] * self.N, self.fm, self.ber, self.seed_base + t)
            env.rinjector.restore()
            for s in env.rinjector.last_stats:
                tot.words_hit += s.words_hit; tot.corrected += s.corrected
                tot.due += s.due; tot.silent += s.silent
        words = sum(math.ceil(n / 8) for n in env.memory.n_weights) * n_draws
        return {"words_hit_frac": tot.words_hit / words, "corrected_frac": tot.corrected / words,
                "due_frac": tot.due / words, "silent_frac": tot.silent / words}


def _mse(x: np.ndarray):
    return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def interaction_check(env, fm_name: str, ber: float, level: str = "secded", n_images: int = 2000,
                      n_trials: int = 16, seed_base: int = INTERACTION_SEED_BASE, pairs: bool = True,
                      subset_sizes: Sequence[int] = (2, 4, 8, 12, 16), subsets_per_size: int = 8,
                      context_sizes: Sequence[int] = (5, 10, 15), contexts_per_size: int = 2,
                      rng_seed: int = 0, out_path: Optional[str] = None,
                      verbose: bool = True) -> Dict[str, Any]:
    ev = _Evaluator(env, fm_name, ber, level, n_images, n_trials, seed_base)
    N = env.N
    rng = np.random.default_rng(rng_seed)
    t0 = time.time()
    A0 = ev.acc([])
    A_none = ev.acc(list(range(N)))

    def D(S):  # per-trial damage (paired with the all-protected baseline)
        return A0 - ev.acc(S)

    singles = [D([i]) for i in range(N)]
    single_mean = np.array([s.mean() for s in singles])
    if verbose:
        print(f"[interaction {fm_name} ber={ber:g} {level}] A(all protected)={A0.mean():.4f} "
              f"A(none)={A_none.mean():.4f}  singles done ({time.time() - t0:.0f}s)", flush=True)

    res: Dict[str, Any] = {
        "fault_model": get_fault_model(fm_name).to_dict(), "ber": ber, "level": level,
        "n_images": n_images, "n_trials": n_trials, "seed_base": seed_base,
        "layers": list(env.layer_names), "n_weights": list(env.memory.n_weights),
        "acc_all_protected": _mse(A0), "acc_none_protected": _mse(A_none),
        "ecc_stats_all_protected": ev.ecc_stats(),
        "singles": [{"layer": i, "D": _mse(s)} for i, s in enumerate(singles)],
    }

    # ---- pairs --------------------------------------------------------------
    if pairs:
        prs = []
        for i, j in itertools.combinations(range(N), 2):
            I = D([i, j]) - singles[i] - singles[j]
            m, se = _mse(I)
            prs.append({"i": i, "j": j, "I": m, "se": se})
        absI = np.array([abs(p["I"]) for p in prs])
        se = np.array([p["se"] for p in prs])
        sumD = float(np.sum(np.maximum(single_mean, 0)))
        sig = absI > 2 * se
        res["pairs"] = prs
        res["pair_summary"] = {
            "sum_abs_I_over_sum_D": float(absI.sum() / max(sumD, 1e-12)),
            "sum_abs_I_minus_noise_over_sum_D": float(np.maximum(absI - 2 * se, 0).sum() / max(sumD, 1e-12)),
            "n_significant_2se": int(sig.sum()), "n_pairs": len(prs),
            "max_abs_I": float(absI.max()),
            "top": sorted(prs, key=lambda p: -abs(p["I"]))[:10],
        }
        if verbose:
            ps = res["pair_summary"]
            print(f"  pairs: share={ps['sum_abs_I_over_sum_D']:.3f} "
                  f"(noise-corrected {ps['sum_abs_I_minus_noise_over_sum_D']:.3f}), "
                  f"significant {ps['n_significant_2se']}/{ps['n_pairs']} ({time.time() - t0:.0f}s)", flush=True)

    # ---- random subsets: additivity ratio ---------------------------------------
    subs = []
    for k in subset_sizes:
        if k > N:
            continue
        for _ in range(subsets_per_size):
            S = sorted(rng.choice(N, size=k, replace=False).tolist())
            d = D(S)
            pred = sum(singles[i] for i in S)
            subs.append({"S": S, "size": k, "D": _mse(d), "sum_singles": _mse(pred),
                         "rho": float(d.mean() / max(pred.mean(), 1e-9)),
                         "gap": _mse(d - pred)})
    res["subsets"] = subs
    res["subset_summary"] = {
        str(k): {"rho_mean": float(np.mean([s["rho"] for s in subs if s["size"] == k])),
                 "rho_min": float(np.min([s["rho"] for s in subs if s["size"] == k])),
                 "rho_max": float(np.max([s["rho"] for s in subs if s["size"] == k]))}
        for k in sorted({s["size"] for s in subs})}
    if verbose:
        print("  subsets rho: " + ", ".join(f"|S|={k}: {v['rho_mean']:.2f}"
                                           for k, v in res["subset_summary"].items())
              + f" ({time.time() - t0:.0f}s)", flush=True)

    # ---- ranking stability in context ----------------------------------------------
    ctxs = []
    for k in context_sizes:
        if k >= N:
            continue
        for _ in range(contexts_per_size):
            Cset = sorted(rng.choice(N, size=k, replace=False).tolist())
            DC = D(Cset)
            rest = [i for i in range(N) if i not in Cset]
            marg = [float((D(Cset + [i]) - DC).mean()) for i in rest]
            tau = _kendall_tau(marg, single_mean[rest])
            # would the isolated ranking pick the same "most damaging" layers?
            top = max(1, len(rest) // 3)
            by_marg = set(np.array(rest)[np.argsort(marg)[::-1][:top]].tolist())
            by_single = set(np.array(rest)[np.argsort(single_mean[rest])[::-1][:top]].tolist())
            ctxs.append({"context": Cset, "size": k, "kendall_tau": tau,
                         "top_third_overlap": len(by_marg & by_single) / top,
                         "marginals": dict(zip(map(str, rest), marg))})
    res["contexts"] = ctxs
    res["context_summary"] = {
        "kendall_tau_mean": float(np.mean([c["kendall_tau"] for c in ctxs])) if ctxs else None,
        "kendall_tau_min": float(np.min([c["kendall_tau"] for c in ctxs])) if ctxs else None,
        "top_third_overlap_mean": float(np.mean([c["top_third_overlap"] for c in ctxs])) if ctxs else None,
    }
    res["n_evals"] = ev.n_evals
    res["eval_seconds"] = ev.seconds
    res["wall_seconds"] = time.time() - t0
    if verbose:
        cs = res["context_summary"]
        print(f"  contexts: tau mean={cs['kendall_tau_mean']:.3f} min={cs['kendall_tau_min']:.3f}, "
              f"top-third overlap={cs['top_third_overlap_mean']:.2f}  "
              f"[{ev.n_evals} evals, {res['wall_seconds']:.0f}s]", flush=True)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(res, fh, indent=1)
    return res


def summarize(paths: Sequence[str]) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(paths):
        with open(p) as fh:
            r = json.load(fh)
        ps = r.get("pair_summary", {})
        cs = r.get("context_summary", {})
        ss = r.get("subset_summary", {})
        rows.append({
            "fault_model": r["fault_model"]["name"], "ber": r["ber"], "level": r["level"],
            "acc_all_protected": r["acc_all_protected"][0], "acc_none": r["acc_none_protected"][0],
            "due_frac": r["ecc_stats_all_protected"]["due_frac"],
            "silent_frac": r["ecc_stats_all_protected"]["silent_frac"],
            "sum_D_singles": float(sum(max(s["D"][0], 0) for s in r["singles"])),
            "pair_share": ps.get("sum_abs_I_over_sum_D"),
            "pair_share_denoised": ps.get("sum_abs_I_minus_noise_over_sum_D"),
            "pairs_significant": ps.get("n_significant_2se"),
            **{f"rho_{k}": v["rho_mean"] for k, v in ss.items()},
            "tau_mean": cs.get("kendall_tau_mean"), "tau_min": cs.get("kendall_tau_min"),
            "top_third_overlap": cs.get("top_third_overlap_mean"),
        })
    return rows
