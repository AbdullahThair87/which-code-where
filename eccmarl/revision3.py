"""
revision3.py — runs requested by the second pre-submission review of
"Which Code Where?" (JSA). Existing code paths are not changed; every job reads
the per-seed results.json files of the main study and writes its own JSON.

  safeguard   B1  re-select each knapsack+refine policy against every uniform
                  option of its menu that fits the budget (selection split)
  ablation    B2  knapsack from weak-only / strong-only / averaged value tables
                  (no refinement), scored on the held-out split
  additivity  D3  random feasible allocations scored on the search split with
                  the probe draws of the value table; compared with the
                  additive surrogate
  search      A4  budget-matched search baselines with a larger query budget
  crosscheck  B7  none vs SECDED at p=1e-3, q=0.30 for both MobileNetV2
                  checkpoints, on the article-1 images and article-2 held-out
  wstats      D1  per-layer histograms of the INT-8 weights

    python -m eccmarl.revision3 safeguard --model mobilenetv2 --dataset cifar100 \
        --runs data/a2runs --out runs/rev3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
import zlib
from typing import Dict, List

import numpy as np
import torch

from . import config as C
from . import codealloc_study as S
from .codealloc import option_cost
from .config import ExperimentConfig
from .faultmodels import get_fault_model

MAIN = ("iid:3e-3", "burst0.30:3e-3", "burst0.60:3e-3")


# ---------------------------------------------------------------------------
def build(model: str, dataset: str, smoke: bool, checkpoint_dir: str = "checkpoints"):
    if smoke:
        cfg = C.smoke_config(fault_model="iid")
    else:
        cfg = ExperimentConfig(model=model, dataset=dataset, fault_model="iid",
                               search_split="test_half", search_samples=1000,
                               checkpoint_dir=checkpoint_dir)
    from .env import build_env
    return build_env(cfg)


def load_runs(runs: str, model: str, faults=None) -> List[Dict]:
    """Most complete results.json per (fault, seed) for one network; the
    decoder-sensitivity settings (_hsiao, _reload) are skipped."""
    best = {}
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        if d.get("model") != model or "hsiao" in d["fault"] or "reload" in d["fault"]:
            continue
        if faults and d["fault"] not in faults:
            continue
        k = (d["fault"], d["seed"])
        if k not in best or len(d["done"]) > len(best[k]["done"]):
            best[k] = d
    return [best[k] for k in sorted(best)]


def problem(env, d: Dict) -> S.Problem:
    fm_name, ber = d["fault"].split(":")
    return S.Problem(env, get_fault_model(fm_name), float(ber), int(d["seed"]))


class Store:
    """Append-only JSON list with resume keys."""

    def __init__(self, path: str):
        self.path = path
        self.rows = json.load(open(path)) if os.path.isfile(path) else []
        self.keys = {r["key"] for r in self.rows}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def add(self, row: Dict) -> None:
        self.rows.append(row)
        self.keys.add(row["key"])
        with open(self.path + ".tmp", "w") as fh:
            json.dump(self.rows, fh)
        os.replace(self.path + ".tmp", self.path)


def _uni(d: Dict) -> Dict[str, Dict]:
    return {r["method"][8:-1]: r for r in d["records"] if r["method"].startswith("uniform[")}


# ---------------------------------------------------------------------------
def job_safeguard(env, runs: List[Dict], out: str) -> None:
    st = Store(os.path.join(out, "safeguard.json"))
    for d in runs:
        prob, uni = problem(env, d), _uni(d)
        for r in d["records"]:
            if r["method"] != "mckp_refine":
                continue
            key = f"{d['fault']}|{d['seed']}|{r['menu']}|{r['budget_frac']}"
            if key in st.keys:
                continue
            menu = S.MENUS[r["menu"]]
            B = int(r["budget_frac"] * prob.secded_all)
            s_kr = prob.select(r["levels"])
            cands = []
            for o in menu:
                lv = [o] * prob.N
                if prob.cost(lv) <= B:
                    cands.append((o, prob.select(lv)))
            best = max(cands, key=lambda t: t[1]) if cands else None
            use_u = best is not None and best[1] > s_kr
            if use_u:
                ur = uni.get(best[0])
                if ur is None:
                    ev = prob.heldout([best[0]] * prob.N)
                    ur = {"acc": ev.accuracy, "per_trial": list(ev.per_trial),
                          "bits_frac": prob.cost([best[0]] * prob.N) / prob.secded_all}
                final = {"acc": ur["acc"], "per_trial": ur["per_trial"], "bits_frac": ur["bits_frac"]}
            else:
                final = {"acc": r["acc"], "per_trial": r["per_trial"], "bits_frac": r["bits_frac"]}
            st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                    "menu": r["menu"], "beta": r["budget_frac"], "sel_kr": s_kr,
                    "uniform_sel": dict(cands), "picked": best[0] if use_u else "kr",
                    "acc_kr": r["acc"], "acc": final["acc"], "per_trial": final["per_trial"],
                    "bits_frac": final["bits_frac"]})
            print(f"  safeguard {key}: kr sel={s_kr:.4f} best uniform={best} -> "
                  f"{'uniform' if use_u else 'kr'} acc={final['acc']:.4f}", flush=True)


def job_ablation(env, runs: List[Dict], out: str, fracs=(0.5, 1.0)) -> None:
    st = Store(os.path.join(out, "ablation.json"))
    for d in runs:
        if d["fault"] not in MAIN and not d["fault"].startswith("burst0.30"):
            continue
        prob = problem(env, d)
        for menu_name, vt in d["values"].items():
            menu = vt["menu"]
            W, Sx = np.array(vt["weak"]), np.array(vt["strong"])
            for f in fracs:
                B = int(f * prob.secded_all)
                for var, V in (("weak", W), ("strong", Sx), ("avg", 0.5 * (W + Sx))):
                    key = f"{d['fault']}|{d['seed']}|{menu_name}|{f}|{var}"
                    if key in st.keys:
                        continue
                    x = S.knapsack(prob, menu, V, B)
                    ev = prob.heldout(x)
                    st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                            "menu": menu_name, "beta": f, "variant": var, "levels": x,
                            "bits_frac": prob.cost(x) / prob.secded_all, "acc": ev.accuracy,
                            "per_trial": list(ev.per_trial)})
                    print(f"  ablation {key}: bits={prob.cost(x) / prob.secded_all:.3f} "
                          f"acc={ev.accuracy:.4f}", flush=True)


def job_additivity(env, runs: List[Dict], out: str, n: int = 60, seeds=(0,)) -> None:
    st = Store(os.path.join(out, "additivity.json"))
    for d in runs:
        if d["fault"] not in MAIN or d["seed"] not in seeds:
            continue
        prob = problem(env, d)
        for menu_name, vt in d["values"].items():
            menu = vt["menu"]
            W, Sx = np.array(vt["weak"]), np.array(vt["strong"])
            V = 0.5 * (W + Sx)
            A0 = vt["A_weak"]
            rng = np.random.default_rng(12345 + zlib.crc32(f"{d['fault']}|{menu_name}".encode()) % 1000)
            for k in range(n):
                key = f"{d['fault']}|{d['seed']}|{menu_name}|{k}"
                f = float(rng.uniform(0.0, 2.0))
                dens = float(rng.uniform(0.0, 1.0))
                x = [menu[rng.integers(len(menu))] if rng.random() < dens else "none"
                     for _ in range(prob.N)]
                x = S.repair(prob, menu, x, int(f * prob.secded_all), rng)
                if key in st.keys:
                    continue
                a = prob._acc(x, "search", prob.trials, prob.probe_seed, "sensitivity")
                idx = [menu.index(o) for o in x]
                pick = lambda T: float(A0 + sum(T[i, j] for i, j in enumerate(idx)))
                st.add({"key": key, "model": d["model"], "fault": d["fault"], "seed": d["seed"],
                        "menu": menu_name, "levels": x, "bits_frac": prob.cost(x) / prob.secded_all,
                        "acc": a, "pred_avg": pick(V), "pred_weak": pick(W), "pred_strong": pick(Sx)})
            print(f"  additivity {d['fault']} {menu_name}: {n} allocations", flush=True)


def job_search(env, faults, seeds, out: str, q: int, menus_fracs, methods) -> None:
    for fault in faults:
        for seed in seeds:
            d = {"fault": fault, "seed": seed}
            prob = problem(env, d)
            od = os.path.join(out, "search", env.cfg.model, fault.replace(":", "_"), f"seed{seed}")
            os.makedirs(od, exist_ok=True)
            path = os.path.join(od, "results.json")
            res = json.load(open(path)) if os.path.isfile(path) else {
                "model": env.cfg.model, "dataset": env.cfg.dataset, "fault": fault, "seed": seed,
                "search_q": q, "records": [], "done": []}
            for menu_name, f in menus_fracs:
                menu = S.MENUS[menu_name]
                B = int(f * prob.secded_all)
                for meth in methods:
                    tag = f"{meth}:{menu_name}:{f}"
                    if tag in res["done"]:
                        continue
                    t1 = time.time()
                    rng = np.random.default_rng(1000 * seed + zlib.crc32(tag.encode()) % 997)
                    torch.manual_seed(1000 * seed + 17); random.seed(1000 * seed)
                    orc = S.Budgeted(prob, q, B)
                    try:
                        S.SEARCH_IMPL[meth](orc, prob, menu, B, rng)
                    except S.OutOfQueries:
                        pass
                    cands = orc.top(5) or [tuple(["none"] * prob.N)]
                    best = max(cands, key=lambda l: prob.select(list(l)))
                    res["records"].append(S._record(prob, meth, menu_name, f, list(best), orc.used,
                                                    {"trace": orc.trace[::5], "secs": time.time() - t1}))
                    res["done"].append(tag)
                    with open(path + ".tmp", "w") as fh:
                        json.dump(res, fh)
                    os.replace(path + ".tmp", path)


def _add_split(env, name: str, images, labels) -> None:
    from .data import Split
    sp = Split(images, labels)
    env.splits[name] = sp
    env._clean_preds[name] = env._predict(sp)


def job_crosscheck(model: str, dataset: str, ckpt_dirs: Dict[str, str], out: str, smoke: bool,
                   faults=("burst:1e-3", "burst0.30:1e-3"), fname: str = "crosscheck.json") -> None:
    from .interaction import INTERACTION_SEED_BASE
    st = Store(os.path.join(out, fname))
    for tag, ck in ckpt_dirs.items():
        env = build(model, dataset, smoke, checkpoint_dir=ck)
        sel = env.splits["selection"]
        n1 = min(2000, len(sel.labels))
        _add_split(env, "a1img", sel.images[:n1], sel.labels[:n1])      # test images 0..1999
        clean = {s: float((env._clean_preds[s] == env.splits[s].labels).float().mean())
                 for s in ("a1img", "heldout")}
        for spec in faults:
            fm_name, ber = spec.split(":")
            ber = float(ber)
            fm = get_fault_model(fm_name)
            for lvl in ("none", "secded", "dected"):
                key = f"{tag}|{fm_name}|{lvl}" if spec in ("burst:1e-3", "burst0.30:1e-3") else f"{tag}|{spec}|{lvl}"
                if key in st.keys:
                    continue
                a1 = env.evaluate_levels([lvl] * env.N, split="a1img", n_trials=16,
                                         seed_base=INTERACTION_SEED_BASE, purpose="crosscheck",
                                         ber=ber, fault_model=fm)
                a2 = env.evaluate_levels([lvl] * env.N, split="heldout", n_trials=20,
                                         seed_base=C.HELDOUT_SEED_BASE, purpose="crosscheck",
                                         ber=ber, fault_model=fm)
                st.add({"key": key, "ckpt": tag, "fault_model": fm_name, "ber": ber, "level": lvl, "clean": clean,
                        "a1img_acc": a1.accuracy, "a1img_per_trial": list(a1.per_trial),
                        "heldout_acc": a2.accuracy, "heldout_per_trial": list(a2.per_trial)})
                print(f"  crosscheck {key}: a1img={a1.accuracy:.4f} heldout={a2.accuracy:.4f} "
                      f"clean={clean}", flush=True)
        del env
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def job_wstats(env, out: str) -> None:
    rows = []
    for name, clean, n in zip(env.layer_names, env.injector.clean, env.injector.n_weights):
        q = clean.reshape(-1).to(torch.int16).cpu().numpy()
        hist = np.bincount(q + 128, minlength=256)
        rows.append({"layer": name, "n": int(n), "hist": hist.tolist(),
                     "mean_q2": float(np.mean(q.astype(np.float64) ** 2))})
    os.makedirs(out, exist_ok=True)
    json.dump({"model": env.cfg.model, "P0": env.P_0, "layers": rows},
              open(os.path.join(out, f"wstats_{env.cfg.model}.json"), "w"))
    print(f"  wstats {env.cfg.model}: {len(rows)} layers", flush=True)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["safeguard", "ablation", "additivity", "search", "crosscheck",
                                    "wstats", "all_light"])
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--runs", default="data/a2runs")
    ap.add_argument("--out", default="runs/rev3")
    ap.add_argument("--faults", nargs="+", default=list(MAIN))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--q", type=int, default=738)
    ap.add_argument("--menus", nargs="+", default=["codes:1.0"])
    ap.add_argument("--methods", nargs="+", default=["cem", "vdn", "qmix", "ga"])
    ap.add_argument("--n-additivity", type=int, default=60)
    ap.add_argument("--ckpt-a1", default="ckpt_a1")
    ap.add_argument("--ckpt-a2", default="checkpoints")
    ap.add_argument("--cc-faults", nargs="+", default=["burst:1e-3", "burst0.30:1e-3"])
    ap.add_argument("--cc-file", default="crosscheck.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    model = "mini_vgg" if a.smoke else a.model
    out = os.path.join(a.out, model)
    t0 = time.time()
    env = build(a.model, a.dataset, a.smoke, checkpoint_dir=a.ckpt_a2)
    ref = [d["P0"] for d in load_runs(a.runs, model)]
    print(f"P0 = {env.P_0}; main study P0 = {ref[0] if ref else 'n/a'}", flush=True)
    # GPU types differ in the last bits of convolution sums, which can flip a
    # borderline prediction; a data or checkpoint mismatch moves P0 by far more.
    if ref and any(abs(env.P_0[k] - ref[0][k]) > 1e-3 for k in ref[0]):
        print("P0 differs from the main study: data or checkpoint mismatch", flush=True)
        raise SystemExit(3)
    if a.job == "crosscheck":
        del env
        job_crosscheck(a.model, a.dataset, {"a1": a.ckpt_a1, "a2": a.ckpt_a2}, out, a.smoke,
                       faults=a.cc_faults, fname=a.cc_file)
        return
    if a.job == "search":
        mf = [(m.split(":")[0], float(m.split(":")[1])) for m in a.menus]
        job_search(env, a.faults, a.seeds, out, a.q, mf, a.methods)
    else:
        runs = load_runs(a.runs, model)
        print(f"{len(runs)} result files for {model}", flush=True)
        jobs = ["wstats", "ablation", "additivity", "safeguard"] if a.job == "all_light" else [a.job]
        for j in jobs:
            t1 = time.time()
            if j == "wstats":
                job_wstats(env, out)
            elif j == "ablation":
                job_ablation(env, runs, out)
            elif j == "additivity":
                job_additivity(env, runs, out, n=a.n_additivity)
            elif j == "safeguard":
                job_safeguard(env, runs, out)
            print(f"[{j}] {model} done in {time.time() - t1:.0f}s", flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
