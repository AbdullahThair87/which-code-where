"""
hwalloc.py — what the code allocations cost in decoder hardware, and what the
knapsack gives up when decoding work is also capped.

Inputs: the value tables and allocations already stored by codealloc_study
(runs/.../results.json) and the gate-level costs from hwcost (runs/hwcost/hwcost.json).

Per allocation x (one option per layer) it reports
  * decode work   W(x) = sum_i words_i * g(o_i)     two-input gates switched per
                  inference if every weight word is read and decoded once,
                  relative to uniform SEC-DED;
  * DEC-TED share of words, and the decoder set the memory needs (area of the
                  distinct decoders, relative to one Hsiao SEC-DED decoder);
  * worst-case decode depth (gate levels) among the codes used.

It also solves the two-resource problem

    max sum_i V_i(o_i)  s.t.  check bits <= B  and  W(x) <= w * W(SEC-DED everywhere)

by Lagrangian relaxation of the work constraint (bisection on the multiplier,
each step an exact single-resource MCKP), and, with --eval, measures the new
allocations on the held-out split exactly like the main study.

    python -m eccmarl.hwalloc --runs runs/prev/runs/codealloc --hw runs/hwcost/hwcost.json \
        --out runs/hwalloc [--eval]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Sequence

import numpy as np

from .codealloc import mckp_front, option_cost
from .config import WEIGHTS_PER_WORD
from .faultmodels import split_level

WORK_CAPS = (1.0, 0.5)
FRACS = (0.5, 1.0, 1.5, 2.0)


def load_hw(path: str) -> Dict[str, Dict]:
    hw = json.load(open(path))
    out = {"none": {"gates": 0, "area": 0.0, "depth": 0}}
    for c in ("parity", "secded", "dected"):
        d = hw[c]["decoder"]
        out[c] = {"gates": d["two_input_gates"], "area": d["area_um2"], "depth": d["data_depth"]}
    return out


def words(n: int) -> int:
    return math.ceil(n / WEIGHTS_PER_WORD)


def profile(levels: Sequence[str], nw: Sequence[int], hw) -> Dict:
    base = [split_level(o)[0] for o in levels]
    W = sum(words(n) * hw[b]["gates"] for n, b in zip(nw, base))
    W_sec = sum(words(n) * hw["secded"]["gates"] for n in nw)
    tot = sum(words(n) for n in nw)
    used = sorted(set(b for b in base if b != "none"))
    area = sum(hw[b]["area"] for b in used)
    return {"work_rel": W / W_sec,
            "dected_word_share": sum(words(n) for n, b in zip(nw, base) if b == "dected") / tot,
            "secded_word_share": sum(words(n) for n, b in zip(nw, base) if b == "secded") / tot,
            "decoders": used, "decoder_area_rel": area / hw["secded"]["area"],
            "max_depth": max([hw[b]["depth"] for b in used] or [0])}


def solve_two(V: np.ndarray, menu: Sequence[str], nw: Sequence[int], hw, B: int, Wcap: float):
    """argmax sum V s.t. bits <= B and work <= Wcap (Lagrangian on work)."""
    costs = [[option_cost(n, o) for o in menu] for n in nw]
    work = np.array([[words(n) * hw[split_level(o)[0]]["gates"] for o in menu] for n in nw], float)

    def best(mu):
        front = mckp_front(costs, (-V + mu * work).tolist())
        feas = [f for f in front if f[0] <= B]
        f = min(feas, key=lambda f: (f[1], f[0]))
        ch = f[2]
        return ch, float(sum(work[i, k] for i, k in enumerate(ch))), float(sum(V[i, k] for i, k in enumerate(ch)))

    ch, w, v = best(0.0)
    if w <= Wcap:
        return [menu[k] for k in ch], v, 0.0
    lo, hi = 0.0, 1e-6
    while best(hi)[1] > Wcap:
        hi *= 4
        if hi > 1e3:
            break
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if best(mid)[1] > Wcap:
            lo = mid
        else:
            hi = mid
    ch, w, v = best(hi)
    return [menu[k] for k in ch], v, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/prev/runs/codealloc")
    ap.add_argument("--hw", default="runs/hwcost/hwcost.json")
    ap.add_argument("--out", default="runs/hwalloc")
    ap.add_argument("--eval", action="store_true", help="evaluate new allocations on held-out")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--fracs", nargs="+", type=float, default=list(FRACS))
    ap.add_argument("--caps", nargs="+", type=float, default=list(WORK_CAPS))
    a = ap.parse_args(argv)
    hw = load_hw(a.hw)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    envs = {}
    for path in sorted(glob.glob(os.path.join(a.runs, "*", "*", "seed*", "results.json"))):
        r = json.load(open(path))
        if a.models and r["model"] not in a.models:
            continue
        nw = r["n_weights"]
        menu_name = "codes+il"
        vt = r["values"].get(menu_name)
        if vt is None:
            continue
        V, menu = np.array(vt["V"]), vt["menu"]
        sec_all = sum(option_cost(n, "secded") for n in nw)
        W_sec = sum(words(n) * hw["secded"]["gates"] for n in nw)
        recs = {(x["method"], x["menu"], x.get("budget_frac")): x for x in r["records"]}
        for f in a.fracs:
            B = int(f * sec_all)
            base = recs.get(("mckp", menu_name, f))
            if base is None:
                continue
            row = {"model": r["model"], "fault": r["fault"], "seed": r["seed"], "frac": f,
                   "mckp": {"acc": base["acc"], **profile(base["levels"], nw, hw),
                            "pred": float(sum(V[i, menu.index(o)] for i, o in enumerate(base["levels"])))}}
            for cap in a.caps:
                lv, v, mu = solve_two(V, menu, nw, hw, B, cap * W_sec)
                ent = {"levels": lv, "pred": v, "mu": mu, **profile(lv, nw, hw)}
                if a.eval:
                    key = (r["model"], r["dataset"])
                    if key not in envs:
                        from .config import ExperimentConfig
                        from .env import build_env
                        envs[key] = build_env(ExperimentConfig(model=r["model"], dataset=r["dataset"],
                                                               fault_model="iid", search_split="test_half",
                                                               search_samples=1000))
                    from .codealloc_study import Problem
                    from .faultmodels import get_fault_model
                    fm_name, ber = r["fault"].split(":")
                    prob = Problem(envs[key], get_fault_model(fm_name), float(ber), r["seed"])
                    ent["acc"] = float(prob.heldout(lv).accuracy) if lv != base["levels"] else base["acc"]
                row[f"cap{cap}"] = ent
            rows.append(row)
            print(f"{r['model']:12s} {r['fault']:16s} s{r['seed']} f={f}: "
                  f"mckp work {row['mckp']['work_rel']:.2f} dec-share {row['mckp']['dected_word_share']:.2f} "
                  f"acc {row['mckp']['acc']:.4f} | cap1.0 work {row['cap1.0']['work_rel']:.2f} "
                  f"pred {row['mckp']['pred']:.4f}->{row['cap1.0']['pred']:.4f} "
                  + (f" acc {row['cap1.0'].get('acc', float('nan')):.4f}" if a.eval else ""), flush=True)
            with open(os.path.join(a.out, "hwalloc%s.json" % ("_eval" if a.eval else "")), "w") as fh:
                json.dump(rows, fh)
    return rows


if __name__ == "__main__":
    main()
