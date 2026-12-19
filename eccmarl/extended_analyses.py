"""
extended_analyses.py — extended experiments for "Which Code Where?".
Existing code paths are not changed; every job reads the
per-seed results.json files of the main study (and of the ResNet-50 runs) and
writes its own JSON under --out.

  study      lean main-study run for one fault setting: uniform codes, both
             value tables, knapsack at every budget, refinement + uniform-code
             guard at the budgets in --refine-fracs, ranking rule. Used for the
             pass-through DUE policy (faults *_keep, *_hsiao_keep), the BER
             sweep and the second-seed MobileNetV2 checkpoint (--exp-seed).
  policies   greedy MCKP (LP-greedy on the convex hull, same value table) and
             "strong code by value density" on the stored value tables, scored
             on the held-out split (no new fault-injection probes)
  uniform100 uniform codes with 100 held-out draws
  guard      uniform-code guard for (a) the reload runs and (b) the search
             baselines of the main study (selection split)
  ratio      measured E[g_zero]/g_flip per layer (Eq. 4): k random weights
             zeroed vs. one random bit flipped in each of the same k weights
  addheld    the additivity check of extra_analyses re-scored on held-out images
             and held-out fault draws
  sweep      one hyper-parameter sweep per search baseline (GA population,
             CEM smoothing) on one setting, with the uniform-code guard

    python -m eccmarl.extended_analyses policies --model mobilenetv2 --dataset cifar100 \
        --runs data/a2runs --out runs/extended
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
import zlib
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import config as C
from . import codealloc_study as S
from .codealloc import option_cost
from .config import ExperimentConfig
from .faultmodels import get_fault_model
from .extra_analyses import MAIN, Store, _uni

R50_FAULTS = ("iid:1e-3", "iid:3e-3", "beam28:1e-3", "beam28:3e-3")


# ---------------------------------------------------------------------------
def build(model: str, dataset: str, smoke: bool, checkpoint_dir: str = "checkpoints",
          exp_seed: int = 42):
    if smoke:
        cfg = C.smoke_config(fault_model="iid")
    else:
        cfg = ExperimentConfig(model=model, dataset=dataset, fault_model="iid",
                               search_split="test_half", search_samples=1000,
                               checkpoint_dir=checkpoint_dir, experiment_seed=exp_seed)
    from .env import build_env
    return build_env(cfg)


def load_runs(runs: str, model: str, faults=None, want: str = "main") -> List[Dict]:
    """Most complete results.json per (fault, seed). want = main (no decoder
    variants), reload, or any."""
    best = {}
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("model") != model or "fault" not in d:
            continue
        variant = any(s in d["fault"] for s in ("hsiao", "reload", "keep"))
        if want == "main" and variant:
            continue
        if want == "reload" and "reload" not in d["fault"]:
            continue
        if faults and d["fault"] not in faults:
            continue
        k = (d["fault"], d["seed"])
        if k not in best or len(d.get("done", [])) > len(best[k].get("done", [])):
            best[k] = d
    return [best[k] for k in sorted(best)]


def problem(env, fault: str, seed: int, heldout_trials: int = 20) -> S.Problem:
    fm_name, ber = fault.split(":")
    return S.Problem(env, get_fault_model(fm_name), float(ber), int(seed),
                     heldout_trials=heldout_trials)


def _save(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh)
    os.replace(path + ".tmp", path)


def uniform_guard(prob: S.Problem, menu: Sequence[str], levels: Sequence[str], B: int):
    """Selection-split comparison of a policy with every uniform option of its
    menu that fits the budget. Returns (picked option or 'policy', sel scores)."""
    s_pol = prob.select(list(levels))
    cands = {}
    for o in menu:
        lv = [o] * prob.N
        if prob.cost(lv) <= B:
            cands[o] = prob.select(lv)
    best = max(cands.items(), key=lambda t: t[1]) if cands else None
    if best is not None and best[1] > s_pol:
        return best[0], s_pol, cands
    return "policy", s_pol, cands


# ---------------------------------------------------------------------------
# Greedy MCKP and value-density rules on a stored value table
# ---------------------------------------------------------------------------
def greedy_mckp(nw: Sequence[int], menu: Sequence[str], V: np.ndarray, B: int) -> List[str]:
    """LP-greedy (Dantzig/Sinha-Zoltners) for the multiple-choice knapsack:
    per layer, keep the upper convex hull of (cost, value) starting at the
    cheapest option; take hull increments in order of value per bit while they
    fit; an increment that does not fit closes that layer."""
    N = len(nw)
    choice = []
    incs = []
    for i in range(N):
        pts = sorted(((option_cost(nw[i], o), float(V[i, j]), j) for j, o in enumerate(menu)),
                     key=lambda t: (t[0], -t[1]))
        start = pts[0]
        hull = [start]
        for p in pts[1:]:
            if p[1] <= hull[-1][1]:
                continue                       # dominated: costs more, no more value
            while len(hull) >= 2:
                (c1, v1, _), (c2, v2, _) = hull[-2], hull[-1]
                if (v2 - v1) * (p[0] - c1) <= (p[1] - v1) * (c2 - c1):
                    hull.pop()                 # LP-dominated
                else:
                    break
            hull.append(p)
        choice.append(start[2])
        for k in range(1, len(hull)):
            dc = hull[k][0] - hull[k - 1][0]
            dv = hull[k][1] - hull[k - 1][1]
            if dv > 0:
                incs.append((dv / dc if dc > 0 else math.inf, i, k, dc, hull[k][2]))
    incs.sort(key=lambda t: -t[0])
    spent = sum(option_cost(nw[i], menu[choice[i]]) for i in range(N))
    level = [0] * N
    closed = set()
    for eff, i, k, dc, j in incs:
        if i in closed or k != level[i] + 1:
            continue
        if spent + dc <= B:
            spent += dc
            level[i] = k
            choice[i] = j
        else:
            closed.add(i)
    return [menu[j] for j in choice]


def density_rule(nw: Sequence[int], menu: Sequence[str], V: np.ndarray, B: int,
                 strong: str) -> List[str]:
    """The strongest code of the menu on layers in order of value per bit,
    positive values only, until the budget is spent; other layers none."""
    j = list(menu).index(strong)
    c = np.array([option_cost(n, strong) for n in nw], dtype=float)
    order = np.argsort(-V[:, j] / c)
    lv, used = ["none"] * len(nw), 0
    for i in order:
        if V[i, j] > 0 and used + c[i] <= B:
            lv[i] = strong
            used += int(c[i])
    return lv


# ---------------------------------------------------------------------------
def job_study(env, fault: str, seed: int, out: str, menus=("codes+il", "codes"),
              fracs=S.BUDGET_FRACS, refine_fracs=(1.0,), refine_q: int = 100) -> None:
    prob = problem(env, fault, seed)
    od = os.path.join(out, "study", env.cfg.model + ("" if env.cfg.experiment_seed == 42
                                                      else f"_s{env.cfg.experiment_seed}"),
                      fault.replace(":", "_"), f"seed{seed}")
    path = os.path.join(od, "results.json")
    res = json.load(open(path)) if os.path.isfile(path) else {
        "model": env.cfg.model, "dataset": env.cfg.dataset, "fault": fault, "seed": seed,
        "experiment_seed": env.cfg.experiment_seed,
        "layers": list(env.layer_names), "n_weights": list(env.memory.n_weights),
        "P0": env.P_0, "records": [], "values": {}, "done": []}
    t0 = time.time()
    print(f"[study {env.cfg.model} {fault} seed={seed}] start", flush=True)
    if "uniform" not in res["done"]:
        for o in S.UNIFORM:
            res["records"].append(S._record(prob, f"uniform[{o}]", "-", None, [o] * prob.N, 0))
        res["done"].append("uniform"); _save(path, res)
    for menu_name in menus:
        tag = f"mckp:{menu_name}"
        if tag in res["done"]:
            continue
        menu = S.MENUS[menu_name]
        q0 = prob.queries
        vt = S.value_table(prob, menu_name)
        probe_q = prob.queries - q0
        res["values"][menu_name] = vt
        V = np.array(vt["V"])
        print(f"  value table {menu_name}: {probe_q} probes, {time.time() - t0:.0f}s", flush=True)
        for f in fracs:
            B = int(f * prob.secded_all)
            x = S.knapsack(prob, menu, V, B)
            res["records"].append(S._record(prob, "mckp", menu_name, f, x, probe_q))
            if f in refine_fracs:
                y, used = S.refine(prob, menu, V, x, B, budget=refine_q)
                pick = y if prob.select(y) >= prob.select(x) else x
                res["records"].append(S._record(prob, "mckp_refine", menu_name, f, pick, probe_q + used))
                g, s_pol, cands = uniform_guard(prob, menu, pick, B)
                final = pick if g == "policy" else [g] * prob.N
                res["records"].append(S._record(prob, "mckp_refine_guard", menu_name, f, final,
                                                probe_q + used, {"guard_pick": g, "sel_policy": s_pol,
                                                                 "sel_uniform": cands}))
            if menu_name == "codes":
                j = menu.index("secded")
                order = np.argsort(-V[:, j] / np.array([option_cost(n, "secded") for n in prob.nw]))
                lv, used_b = ["none"] * prob.N, 0
                for i in order:
                    cc = option_cost(prob.nw[i], "secded")
                    if V[i, j] > 0 and used_b + cc <= B:
                        lv[i] = "secded"; used_b += cc
                res["records"].append(S._record(prob, "rank", "codes", f, lv, probe_q))
        res["done"].append(tag); _save(path, res)
    res["seconds"] = res.get("seconds", 0) + time.time() - t0
    _save(path, res)
    print(f"[study {env.cfg.model} {fault} seed={seed}] done in {time.time() - t0:.0f}s", flush=True)


def job_policies(env, runs: List[Dict], out: str, fracs=S.BUDGET_FRACS) -> None:
    st = Store(os.path.join(out, "policies.json"))
    for d in runs:
        prob = problem(env, d["fault"], d["seed"])
        ex = {(r["menu"], r["budget_frac"]): r for r in d["records"] if r["method"] == "mckp"}
        for menu_name, vt in d["values"].items():
            menu = vt["menu"]
            V = np.array(vt["V"])
            strong = S.STRONG_REF[menu_name]
            for f in fracs:
                B = int(f * prob.secded_all)
                for meth, x in (("greedy_mckp", greedy_mckp(prob.nw, menu, V, B)),
                                ("density", density_rule(prob.nw, menu, V, B, strong))):
                    key = f"{d['fault']}|{d['seed']}|{menu_name}|{f}|{meth}"
                    if key in st.keys:
                        continue
                    e = ex.get((menu_name, f))
                    same = e is not None and list(e["levels"]) == list(x)
                    if same:
                        acc, pt = e["acc"], e["per_trial"]
                    else:
                        ev = prob.heldout(x)
                        acc, pt = ev.accuracy, list(ev.per_trial)
                    pv = float(sum(V[i, menu.index(o)] for i, o in enumerate(x)))
                    pe = float(sum(V[i, menu.index(o)] for i, o in enumerate(e["levels"]))) if e else None
                    st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                            "menu": menu_name, "beta": f, "method": meth, "levels": x,
                            "bits_frac": prob.cost(x) / prob.secded_all, "acc": acc, "per_trial": pt,
                            "same_as_exact": same, "pred_value": pv, "pred_value_exact": pe,
                            "acc_exact": e["acc"] if e else None})
                    print(f"  policies {key}: same={same} pred={pv:.4f}/{pe} acc={acc:.4f} "
                          f"exact={e['acc'] if e else None}", flush=True)


def job_uniform100(env, faults: Sequence[str], out: str, n: int = 100) -> None:
    st = Store(os.path.join(out, "uniform100.json"))
    for fault in faults:
        prob = problem(env, fault, 0, heldout_trials=n)
        for o in S.UNIFORM:
            key = f"{fault}|{o}"
            if key in st.keys:
                continue
            ev = prob.heldout([o] * prob.N)
            st.add({"key": key, "model": env.cfg.model, "fault": fault, "option": o,
                    "bits_frac": prob.cost([o] * prob.N) / prob.secded_all, "n": n,
                    "acc": ev.accuracy, "per_trial": list(ev.per_trial)})
            print(f"  uniform100 {key}: acc={ev.accuracy:.4f} sd={ev.accuracy_std:.4f}", flush=True)


def job_guard(env, runs_main: List[Dict], runs_reload: List[Dict], out: str) -> None:
    st = Store(os.path.join(out, "guard.json"))
    todo = [(d, "mckp_refine") for d in runs_reload] + \
           [(d, m) for d in runs_main for m in S.SEARCH_METHODS]
    for d, meth in todo:
        prob = problem(env, d["fault"], d["seed"])
        uni = _uni(d)
        for r in d["records"]:
            if r["method"] != meth or r.get("budget_frac") is None:
                continue
            key = f"{d['fault']}|{d['seed']}|{r['menu']}|{r['budget_frac']}|{meth}"
            if key in st.keys:
                continue
            menu = S.MENUS[r["menu"]]
            B = int(r["budget_frac"] * prob.secded_all)
            g, s_pol, cands = uniform_guard(prob, menu, r["levels"], B)
            if g == "policy":
                acc, pt, bf = r["acc"], r["per_trial"], r["bits_frac"]
            else:
                ur = uni.get(g)
                if ur is None:
                    ev = prob.heldout([g] * prob.N)
                    ur = {"acc": ev.accuracy, "per_trial": list(ev.per_trial),
                          "bits_frac": prob.cost([g] * prob.N) / prob.secded_all}
                acc, pt, bf = ur["acc"], ur["per_trial"], ur["bits_frac"]
            st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                    "menu": r["menu"], "beta": r["budget_frac"], "method": meth, "picked": g,
                    "sel_policy": s_pol, "sel_uniform": cands, "acc_policy": r["acc"],
                    "acc": acc, "per_trial": pt, "bits_frac": bf})
            print(f"  guard {key}: pick={g} acc={acc:.4f} (policy {r['acc']:.4f})", flush=True)


@torch.no_grad()
def job_ratio(env, out: str, frac: float = 0.01, trials: int = 20, seed: int = 4242) -> None:
    """Per layer: k = max(8, ceil(frac*n)) random weights; zero them, or flip one
    uniformly chosen bit in each of the same weights. Losses on the search split
    relative to the clean model, divided by k."""
    st = Store(os.path.join(out, f"ratio_{env.cfg.model}.json"))
    sp = env.splits["search"]
    p0 = float((env._clean_preds["search"] == sp.labels).float().mean())
    inj = env.injector
    for i, (mod, clean, n) in enumerate(zip(inj.modules, inj.clean, inj.n_weights)):
        key = f"{i}"
        if key in st.keys:
            continue
        k = max(8, math.ceil(frac * n))
        g = torch.Generator(device="cpu").manual_seed(seed + 7919 * i)
        az, af = [], []
        for t in range(trials):
            idx = torch.randperm(n, generator=g)[:k].to(inj.device)
            bit = torch.randint(0, 8, (k,), generator=g).to(inj.device)
            flat = clean.reshape(-1).clone()
            q = flat.clone(); q[idx] = 0
            mod.qweight.copy_(q.view_as(clean))
            az.append(float((env._predict(sp) == sp.labels).float().mean()))
            u = flat.view(torch.uint8).clone()
            u[idx] = u[idx] ^ (torch.ones_like(bit, dtype=torch.uint8) << bit.to(torch.uint8))
            mod.qweight.copy_(u.view(torch.int8).view_as(clean))
            af.append(float((env._predict(sp) == sp.labels).float().mean()))
            mod.qweight.copy_(clean)
        gz, gf = (p0 - np.mean(az)) / k, (p0 - np.mean(af)) / k
        nz = float((clean != 0).float().mean())
        st.add({"key": key, "layer": env.layer_names[i], "n": int(n), "k": int(k), "trials": trials,
                "p0": p0, "acc_zero": az, "acc_flip": af, "g_zero": float(gz), "g_flip": float(gf),
                "ratio": float(gz / gf) if gf > 0 else None, "nonzero_frac": nz,
                "rms_int": float(clean.float().pow(2).mean().sqrt())})
        print(f"  ratio {env.cfg.model} L{i} n={n} k={k}: g_zero={gz:.2e} g_flip={gf:.2e} "
              f"ratio={gz / gf if gf > 0 else float('nan'):.3f} nz={nz:.3f}", flush=True)


def job_addheld(env, runs: List[Dict], out: str, n: int = 60, seeds=(0,), trials: int = 10) -> None:
    """Same random allocations as extra_analyses.job_additivity (same RNG sequence),
    scored on the held-out images with held-out fault draws."""
    st = Store(os.path.join(out, "addheld.json"))
    for d in runs:
        if d["fault"] not in MAIN or d["seed"] not in seeds:
            continue
        prob = problem(env, d["fault"], d["seed"], heldout_trials=trials)
        for menu_name, vt in d["values"].items():
            menu = vt["menu"]
            W, Sx = np.array(vt["weak"]), np.array(vt["strong"])
            V = 0.5 * (W + Sx)
            A0 = vt["A_weak"]
            rng = np.random.default_rng(12345 + zlib.crc32(f"{d['fault']}|{menu_name}".encode()) % 1000)
            a_none = None
            for k in range(n):
                key = f"{d['fault']}|{d['seed']}|{menu_name}|{k}"
                f = float(rng.uniform(0.0, 2.0))
                dens = float(rng.uniform(0.0, 1.0))
                x = [menu[rng.integers(len(menu))] if rng.random() < dens else "none"
                     for _ in range(prob.N)]
                x = S.repair(prob, menu, x, int(f * prob.secded_all), rng)
                if key in st.keys:
                    continue
                if a_none is None:
                    a_none = prob.heldout(["none"] * prob.N).accuracy
                a = prob.heldout(x).accuracy
                idx = [menu.index(o) for o in x]
                pick = lambda T: float(sum(T[i, j] for i, j in enumerate(idx)))
                st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                        "menu": menu_name, "levels": x, "bits_frac": prob.cost(x) / prob.secded_all,
                        "acc_heldout": a, "acc_none_heldout": a_none, "A_weak_search": A0,
                        "gain_pred_avg": pick(V), "gain_pred_weak": pick(W), "gain_pred_strong": pick(Sx)})
            print(f"  addheld {d['fault']} {menu_name}: {n} allocations", flush=True)


def job_sweep(env, fault: str, seeds, out: str, q: int = 300, menu_name: str = "codes",
              f: float = 1.0) -> None:
    variants = [("ga", {"pop": 10}), ("ga", {"pop": 40}), ("ga", {"pop": 20}),
                ("cem", {"smooth": 0.5}), ("cem", {"smooth": 0.9}), ("cem", {"smooth": 0.7})]
    st = Store(os.path.join(out, "sweep.json"))
    menu = S.MENUS[menu_name]
    for seed in seeds:
        prob = problem(env, fault, seed)
        B = int(f * prob.secded_all)
        for meth, kw in variants:
            tag = f"{meth}:{menu_name}:{f}"
            key = f"{fault}|{seed}|{meth}|{json.dumps(kw, sort_keys=True)}"
            if key in st.keys:
                continue
            t1 = time.time()
            rng = np.random.default_rng(1000 * seed + zlib.crc32(tag.encode()) % 997)
            torch.manual_seed(1000 * seed + 17); random.seed(1000 * seed)
            orc = S.Budgeted(prob, q, B)
            fn = S.run_ga if meth == "ga" else S.run_cem
            try:
                fn(orc, prob, menu, B, rng, **kw)
            except S.OutOfQueries:
                pass
            cands = orc.top(5) or [tuple(["none"] * prob.N)]
            best = list(max(cands, key=lambda l: prob.select(list(l))))
            ev = prob.heldout(best)
            g, s_pol, cands_u = uniform_guard(prob, menu, best, B)
            if g == "policy":
                acc_g = ev.accuracy
                pt_g = list(ev.per_trial)
            else:
                evu = prob.heldout([g] * prob.N)
                acc_g, pt_g = evu.accuracy, list(evu.per_trial)
            st.add({"key": key, "model": env.cfg.model, "fault": fault, "seed": seed, "method": meth,
                    "params": kw, "menu": menu_name, "beta": f, "q": q, "levels": best,
                    "bits_frac": prob.cost(best) / prob.secded_all, "acc": ev.accuracy,
                    "per_trial": list(ev.per_trial), "guard_pick": g, "acc_guard": acc_g,
                    "per_trial_guard": pt_g, "trace": orc.trace[::5], "secs": time.time() - t1})
            print(f"  sweep {key}: acc={ev.accuracy:.4f} guard={g} -> {acc_g:.4f} "
                  f"({time.time() - t1:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["study", "policies", "uniform100", "guard", "ratio", "addheld",
                                    "sweep"])
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--runs", default="data/a2runs")
    ap.add_argument("--out", default="runs/extended")
    ap.add_argument("--faults", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--menus", nargs="+", default=["codes+il", "codes"])
    ap.add_argument("--fracs", nargs="+", type=float, default=list(S.BUDGET_FRACS))
    ap.add_argument("--refine-fracs", nargs="+", type=float, default=[1.0])
    ap.add_argument("--exp-seed", type=int, default=42)
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--q", type=int, default=300)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--no-p0-check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    model = "mini_vgg" if a.smoke else a.model
    out = os.path.join(a.out, model + ("" if a.exp_seed == 42 else f"_s{a.exp_seed}"))
    t0 = time.time()
    env = build(a.model, a.dataset, a.smoke, checkpoint_dir=a.ckpt, exp_seed=a.exp_seed)
    if not a.no_p0_check and a.exp_seed == 42:
        ref = [d["P0"] for d in load_runs(a.runs, model, want="any")]
        print(f"P0 = {env.P_0}; reference P0 = {ref[0] if ref else 'n/a'}", flush=True)
        if ref and any(abs(env.P_0[k] - ref[0][k]) > 1e-3 for k in ref[0] if k in env.P_0):
            print("P0 differs from the main study: data or checkpoint mismatch", flush=True)
            raise SystemExit(3)
    else:
        print(f"P0 = {env.P_0}", flush=True)
    if a.job == "study":
        for fault in a.faults:
            for s in a.seeds:
                job_study(env, fault, s, a.out, menus=a.menus, fracs=a.fracs,
                          refine_fracs=a.refine_fracs)
    elif a.job == "policies":
        runs = load_runs(a.runs, model, a.faults)
        runs = [d for d in runs if d["seed"] in a.seeds]
        print(f"{len(runs)} result files", flush=True)
        job_policies(env, runs, out, fracs=a.fracs)
    elif a.job == "uniform100":
        job_uniform100(env, a.faults, out, n=a.n)
    elif a.job == "guard":
        job_guard(env, load_runs(a.runs, model, a.faults), load_runs(a.runs, model, want="reload"), out)
    elif a.job == "ratio":
        job_ratio(env, out)
    elif a.job == "addheld":
        job_addheld(env, load_runs(a.runs, model, list(MAIN)), out)
    elif a.job == "sweep":
        job_sweep(env, a.faults[0], a.seeds, out, q=a.q)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
