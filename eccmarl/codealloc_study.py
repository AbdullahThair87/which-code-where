"""
codealloc_study.py — article 2, full study: per-layer ECC CODE allocation under
one check-bit budget.

Problem. Layer i stores n_i INT-8 weights and picks one option o_i from a menu
(none, parity, SECDED, DEC-TED; the "codes+il" menu adds 2/4-way bit
interleaving). Option o costs c_i(o) = ceil(n_i/8) * check_bits(o) bits.
Maximise held-out accuracy under faults subject to sum_i c_i(o_i) <= B.

Methods (every policy is finally scored on the SAME held-out images and fault
draws; every search-type method sees only the search split and its own
training fault draws, then picks among its top candidates on the selection
split):

  mckp         two-context additive value model + exact multiple-choice knapsack.
               V_i(o) = 1/2 [ (A(weak, i=o) - A(weak))              weak = all none
                            + (A(strong, i=o) - A(strong, i=none)) ] strong = all ref
  mckp_refine  mckp, then local search with real evaluations (single changes and
               budget-neutral swaps proposed in order of predicted gain)
  rank         prior-work rule: SECDED on/off, layers ranked by V_i(secded)/c_i
  greedy       evaluation-in-the-loop greedy up a per-layer cost ladder
  ga, cem      black-box search over the categorical action space with budget repair
  qmix, vdn    cooperative MARL bandit (one agent per layer, |menu| actions),
               reward = accuracy - lambda * max(0, cost/B - 1), greedy action repaired
  uniform[o]   the same option on every layer (reported at its own cost)

    python -m eccmarl.codealloc_study --model resnet18 --dataset cifar10 \
        --faults iid:3e-3 burst0.30:3e-3 --seeds 0 1 2 3 4 --search
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zlib
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .codealloc import MENU_CODES, MENU_FULL, mckp_front, option_cost
from .config import ExperimentConfig
from .faultmodels import get_fault_model, level_redundancy

MENUS: Dict[str, Tuple[str, ...]] = {"codes": MENU_CODES, "codes+il": MENU_FULL}
STRONG_REF = {"codes": "dected", "codes+il": "dected_il4"}
BUDGET_FRACS = (0.25, 0.5, 1.0, 1.5, 2.0)
SEARCH_METHODS = ("greedy", "ga", "cem", "qmix", "vdn")
UNIFORM = ("none", "parity", "secded", "secded_il4", "dected", "dected_il4")


class OutOfQueries(Exception):
    pass


class Problem:
    """One (network, fault setting, seed). Wraps the evaluator with a query
    counter and fixed seed blocks per purpose."""

    def __init__(self, env, fm, ber: float, seed: int, trials: int = 10,
                 sel_trials: int = 6, heldout_trials: int = 20):
        self.env, self.fm, self.ber, self.seed = env, fm, ber, seed
        self.N, self.nw = env.N, list(env.memory.n_weights)
        self.trials, self.sel_trials, self.heldout_trials = trials, sel_trials, heldout_trials
        self.probe_seed = C.SENSITIVITY_SEED_BASE + 10_000 * seed
        self.train_seed = C.TRAIN_SEED_BASE + 10_000 * seed
        self.secded_all = sum(option_cost(n, "secded") for n in self.nw)
        self.queries = 0

    def cost(self, levels: Sequence[str]) -> int:
        return sum(option_cost(n, o) for n, o in zip(self.nw, levels))

    def _acc(self, levels, split, trials, seed, purpose) -> float:
        return self.env.evaluate_levels(list(levels), split=split, n_trials=trials, seed_base=seed,
                                        purpose=purpose, ber=self.ber, fault_model=self.fm).accuracy

    def probe(self, levels) -> float:
        self.queries += 1
        return self._acc(levels, "search", self.trials, self.probe_seed, "sensitivity")

    def train(self, levels) -> float:
        self.queries += 1
        return self._acc(levels, "search", self.trials, self.train_seed, "train")

    def select(self, levels) -> float:
        return self._acc(levels, "selection", self.sel_trials, C.SELECTION_SEED_BASE, "selection")

    def heldout(self, levels):
        return self.env.evaluate_levels(list(levels), split="heldout", n_trials=self.heldout_trials,
                                        seed_base=C.HELDOUT_SEED_BASE, purpose="heldout",
                                        ber=self.ber, fault_model=self.fm)


class Budgeted:
    """Query-budgeted training oracle that remembers every evaluated policy."""

    def __init__(self, prob: Problem, budget: int, B: int):
        self.prob, self.budget, self.B = prob, budget, B
        self.used = 0
        self.seen: Dict[Tuple[str, ...], float] = {}
        self.trace: List[float] = []

    def __call__(self, levels) -> float:
        key = tuple(levels)
        if key in self.seen:
            return self.seen[key]
        if self.used >= self.budget:
            raise OutOfQueries
        self.used += 1
        a = self.prob.train(key)
        self.seen[key] = a
        best = max(self.trace[-1] if self.trace else -1.0,
                   a if self.prob.cost(key) <= self.B else -1.0)
        self.trace.append(best)
        return a

    def top(self, k: int = 5) -> List[Tuple[str, ...]]:
        feas = [(a, l) for l, a in self.seen.items() if self.prob.cost(l) <= self.B]
        feas.sort(key=lambda x: -x[0])
        return [l for _, l in feas[:k]]


# ---------------------------------------------------------------------------
# Value model and knapsack
# ---------------------------------------------------------------------------
def value_table(prob: Problem, menu_name: str) -> Dict:
    """Two-context marginal values V[i, j] (accuracy gain of option j over none)."""
    menu = MENUS[menu_name]
    N, ref = prob.N, STRONG_REF[menu_name]
    weak0 = prob.probe(["none"] * N)
    strong_all = prob.probe([ref] * N)
    Vw, Vs = np.zeros((N, len(menu))), np.zeros((N, len(menu)))
    for i in range(N):
        lv = ["none"] * N
        for j, o in enumerate(menu):
            if o == "none":
                continue
            lv[i] = o
            Vw[i, j] = prob.probe(lv) - weak0
        lv = [ref] * N
        lv[i] = "none"
        s_none = prob.probe(lv)
        for j, o in enumerate(menu):
            if o == "none":
                continue
            if o == ref:
                Vs[i, j] = strong_all - s_none
            else:
                lv[i] = o
                Vs[i, j] = prob.probe(lv) - s_none
    return {"menu": list(menu), "weak": Vw.tolist(), "strong": Vs.tolist(),
            "V": (0.5 * (Vw + Vs)).tolist(), "A_weak": weak0, "A_strong": strong_all}


def knapsack(prob: Problem, menu: Sequence[str], V: np.ndarray, B: int) -> List[str]:
    costs = [[option_cost(prob.nw[i], o) for o in menu] for i in range(prob.N)]
    front = mckp_front(costs, (-V).tolist())         # minimise negative value
    feas = [f for f in front if f[0] <= B]
    best = min(feas, key=lambda f: (f[1], f[0]))
    return [menu[k] for k in best[2]]


def refine(prob: Problem, menu: Sequence[str], V: np.ndarray, x0: List[str], B: int,
           budget: int = 100, batch: int = 8) -> Tuple[List[str], int]:
    """Local search from the knapsack answer. Candidate moves (single change, or
    a change plus the cheapest-in-value downgrade elsewhere that restores
    feasibility) are tried in order of predicted gain; the best improving
    candidate in each batch is accepted."""
    orc = Budgeted(prob, budget, B)
    idx = {o: j for j, o in enumerate(menu)}
    c = np.array([[option_cost(prob.nw[i], o) for o in menu] for i in range(prob.N)])
    x = list(x0)
    try:
        cur = orc(x)
        tried = set()
        while True:
            xi = np.array([idx[o] for o in x])
            spent = int(c[np.arange(prob.N), xi].sum())
            cands = []
            for i in range(prob.N):
                for j in range(len(menu)):
                    if j == xi[i]:
                        continue
                    gain = V[i, j] - V[i, xi[i]]
                    new_cost = spent - c[i, xi[i]] + c[i, j]
                    y = list(x); y[i] = menu[j]
                    if new_cost > B:
                        need = new_cost - B
                        best = None
                        for k in range(prob.N):
                            if k == i:
                                continue
                            for p in range(len(menu)):
                                if c[k, xi[k]] - c[k, p] >= need:
                                    loss = V[k, xi[k]] - V[k, p]
                                    if best is None or loss < best[0]:
                                        best = (loss, k, p)
                        if best is None:
                            continue
                        gain -= best[0]
                        y[best[1]] = menu[best[2]]
                    key = tuple(y)
                    if key not in tried:
                        cands.append((gain, key))
            if not cands:
                break
            cands.sort(key=lambda t: -t[0])
            improved = None
            for _, key in cands[:batch]:
                tried.add(key)
                a = orc(list(key))
                if a > cur + 1e-9 and (improved is None or a > improved[0]):
                    improved = (a, list(key))
            if improved:
                cur, x = improved
    except OutOfQueries:
        pass
    return x, orc.used


# ---------------------------------------------------------------------------
# Black-box baselines
# ---------------------------------------------------------------------------
def repair(prob: Problem, menu: Sequence[str], x: List[str], B: int, rng,
           order: Optional[np.ndarray] = None) -> List[str]:
    """Downgrade layers (random order, or `order`) one ladder step at a time until
    the policy fits the budget."""
    ladder = sorted(menu, key=lambda o: (option_cost(8, o), menu.index(o)))
    x = list(x)
    guard = 0
    while prob.cost(x) > B and guard < 100 * prob.N:
        guard += 1
        cand = [i for i in range(prob.N) if option_cost(8, x[i]) > 0]
        if not cand:
            break
        i = cand[rng.integers(len(cand))] if order is None else \
            next(k for k in order if option_cost(8, x[k]) > 0)
        cur = option_cost(8, x[i])
        cheaper = [o for o in ladder if option_cost(8, o) < cur]
        x[i] = cheaper[-1]
    return x


def run_greedy(orc: Budgeted, prob, menu, B, rng) -> None:
    ladder = sorted(menu, key=lambda o: (option_cost(8, o), menu.index(o)))
    x = ["none"] * prob.N
    cur = orc(x)
    while True:
        best = None
        for i in range(prob.N):
            k = ladder.index(x[i])
            if k + 1 >= len(ladder):
                continue
            y = list(x); y[i] = ladder[k + 1]
            if prob.cost(y) > B:
                continue
            a = orc(y)
            dc = prob.cost(y) - prob.cost(x)
            score = (a - cur) / dc if dc > 0 else (a - cur) * 1e6
            if a > cur and (best is None or score > best[0]):
                best = (score, y, a)
        if best is None:
            return
        _, x, cur = best


def run_ga(orc: Budgeted, prob, menu, B, rng, pop: int = 20, elite: int = 2) -> None:
    K, N = len(menu), prob.N
    P = [repair(prob, menu, [menu[k] for k in rng.integers(0, K, N)], B, rng) for _ in range(pop)]
    P[0] = ["none"] * N
    fit = [orc(p) for p in P]
    while True:
        order = np.argsort(fit)[::-1]
        new = [P[i] for i in order[:elite]]
        nfit = [fit[i] for i in order[:elite]]
        while len(new) < pop:
            def tour():
                i, j = rng.integers(pop, size=2)
                return P[i] if fit[i] >= fit[j] else P[j]
            p1, p2 = tour(), tour()
            child = [a if rng.random() < 0.5 else b for a, b in zip(p1, p2)]
            for i in range(N):
                if rng.random() < 1.0 / N:
                    child[i] = menu[rng.integers(K)]
            child = repair(prob, menu, child, B, rng)
            new.append(child); nfit.append(orc(child))
        P, fit = new, nfit


def run_cem(orc: Budgeted, prob, menu, B, rng, n: int = 20, elite: float = 0.2,
            smooth: float = 0.7) -> None:
    K, N = len(menu), prob.N
    Pm = np.full((N, K), 1.0 / K)
    ne = max(2, int(round(n * elite)))
    while True:
        X = [repair(prob, menu, [menu[rng.choice(K, p=Pm[i])] for i in range(N)], B, rng)
             for _ in range(n)]
        v = np.array([orc(x) for x in X])
        E = [X[k] for k in np.argsort(-v)[:ne]]
        freq = np.zeros((N, K))
        for x in E:
            for i, o in enumerate(x):
                freq[i, menu.index(o)] += 1
        Pm = smooth * freq / ne + (1 - smooth) * Pm
        Pm = np.clip(Pm, 0.01, None)
        Pm /= Pm.sum(1, keepdims=True)


class _AgentNet(nn.Module):
    def __init__(self, obs_dim: int, K: int, hidden=(128, 64)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.f = nn.Sequential(*layers, nn.Linear(d, K))

    def forward(self, o):
        return self.f(o)


def run_marl(orc: Budgeted, prob, menu, B, rng, mixer: str = "qmix", lam: float = 1.0,
             batch: int = 32, lr: float = 1e-3) -> None:
    from .methods.marl import QMixer, VDNMixer
    dev = prob.env.device
    N, K = prob.N, len(menu)
    obs = torch.as_tensor(np.concatenate([prob.env.obs, np.full((N, 1), B / prob.secded_all / 2.0)],
                                         1).astype(np.float32), device=dev)
    state = obs.reshape(-1)
    net = _AgentNet(obs.shape[1], K).to(dev)
    mix = (QMixer(N, state.numel(), 32, 64, monotonic=True) if mixer == "qmix" else VDNMixer()).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(mix.parameters()), lr=lr)
    buf_a, buf_r = deque(maxlen=5000), deque(maxlen=5000)
    T = orc.budget
    order = np.argsort(np.array(prob.nw))      # repair: shrink the smallest layers last
    it = 0
    while True:
        eps = max(0.05, 1.0 - it / max(1, 2 * T / 3))
        with torch.no_grad():
            q = net(obs)
        a = q.argmax(1).cpu().numpy()
        flip = rng.random(N) < eps
        a[flip] = rng.integers(0, K, int(flip.sum()))
        x = [menu[k] for k in a]
        acc = orc(x)
        over = max(0.0, prob.cost(x) / B - 1.0) if B > 0 else float(prob.cost(x) > 0)
        buf_a.append(a.copy()); buf_r.append(acc - lam * over)
        # feasible version of the greedy policy is also offered to the oracle
        if it % 10 == 9:
            with torch.no_grad():
                g = [menu[k] for k in net(obs).argmax(1).cpu().numpy()]
            orc(repair(prob, menu, g, B, rng, order=order[::-1]))
        if len(buf_a) >= batch:
            ids = rng.choice(len(buf_a), batch, replace=False)
            A = torch.as_tensor(np.stack([buf_a[i] for i in ids]), dtype=torch.long, device=dev)
            R = torch.as_tensor(np.array([buf_r[i] for i in ids]), dtype=torch.float32, device=dev)
            u = net(obs).unsqueeze(0).expand(batch, -1, -1).gather(2, A.unsqueeze(2)).squeeze(2)
            qt = mix(u, state.unsqueeze(0).expand(batch, -1))
            loss = F.mse_loss(qt, R)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(mix.parameters()), 10.0)
            opt.step()
        it += 1


SEARCH_IMPL = {"greedy": run_greedy, "ga": run_ga, "cem": run_cem,
               "qmix": lambda *a: run_marl(*a, mixer="qmix"),
               "vdn": lambda *a: run_marl(*a, mixer="vdn")}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _record(prob: Problem, method: str, menu: str, frac: Optional[float], levels, queries: int,
            extra: Optional[Dict] = None) -> Dict:
    ev = prob.heldout(levels)
    r = {"method": method, "menu": menu, "budget_frac": frac, "levels": list(levels),
         "bits_frac": prob.cost(levels) / prob.secded_all,
         "redundancy": level_redundancy(prob.nw, levels),
         "acc": ev.accuracy, "acc_std": ev.accuracy_std, "per_trial": list(ev.per_trial),
         "queries": queries}
    if extra:
        r.update(extra)
    print(f"  {method:12s} {menu:8s} f={frac!s:5s} bits={r['bits_frac']:.3f} "
          f"acc={100 * r['acc']:.2f} q={queries}", flush=True)
    return r


def run_setting(env, fault: str, seed: int, out_dir: str, do_search: bool,
                search_q: int = 300, refine_q: int = 100, trials: int = 10,
                search_fracs: Sequence[float] = (0.5, 1.0),
                search_menus: Sequence[str] = ("codes",),
                il_search_fracs: Sequence[float] = (1.0,),
                methods: Sequence[str] = SEARCH_METHODS) -> None:
    fm_name, ber = fault.split(":")
    ber = float(ber)
    fm = get_fault_model(fm_name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.json")
    res = json.load(open(path)) if os.path.isfile(path) else {
        "model": env.cfg.model, "dataset": env.cfg.dataset, "fault": fault, "seed": seed,
        "layers": list(env.layer_names), "n_weights": list(env.memory.n_weights),
        "P0": env.P_0, "records": [], "values": {}, "done": []}

    def save():
        with open(path + ".tmp", "w") as fh:
            json.dump(res, fh)
        os.replace(path + ".tmp", path)

    prob = Problem(env, fm, ber, seed, trials=trials)
    rng_base = 1000 * seed
    t0 = time.time()
    print(f"[{env.cfg.model} {fault} seed={seed}] start", flush=True)

    if "uniform" not in res["done"]:
        for o in UNIFORM:
            res["records"].append(_record(prob, f"uniform[{o}]", "-", None, [o] * prob.N, 0))
        res["done"].append("uniform"); save()

    for menu_name in ("codes+il", "codes"):
        menu = MENUS[menu_name]
        tag = f"mckp:{menu_name}"
        if tag in res["done"]:
            continue
        q0 = prob.queries
        vt = value_table(prob, menu_name)
        probe_q = prob.queries - q0
        res["values"][menu_name] = vt
        V = np.array(vt["V"])
        print(f"  value table {menu_name}: {probe_q} probes, {time.time() - t0:.0f}s", flush=True)
        for f in BUDGET_FRACS:
            B = int(f * prob.secded_all)
            x = knapsack(prob, menu, V, B)
            res["records"].append(_record(prob, "mckp", menu_name, f, x, probe_q,
                                          {"pred_value": float(sum(V[i, menu.index(o)] for i, o in enumerate(x)))}))
            y, used = refine(prob, menu, V, x, B, budget=refine_q)
            pick = y if prob.select(y) >= prob.select(x) else x
            res["records"].append(_record(prob, "mckp_refine", menu_name, f, pick, probe_q + used,
                                          {"refined_changed": y != x, "kept_refined": pick == y}))
            if menu_name == "codes":
                j = menu.index("secded")
                order = np.argsort(-V[:, j] / np.array([option_cost(n, "secded") for n in prob.nw]))
                lv, used_b = ["none"] * prob.N, 0
                for i in order:
                    cc = option_cost(prob.nw[i], "secded")
                    if V[i, j] > 0 and used_b + cc <= B:
                        lv[i] = "secded"; used_b += cc
                res["records"].append(_record(prob, "rank", "codes", f, lv, probe_q))
        res["done"].append(tag); save()

    if do_search:
        combos = [(m, f) for m in search_menus for f in search_fracs] + \
                 [("codes+il", f) for f in il_search_fracs if "codes+il" not in search_menus]
        for menu_name, f in combos:
            menu = MENUS[menu_name]
            B = int(f * prob.secded_all)
            for meth in methods:
                tag = f"{meth}:{menu_name}:{f}"
                if tag in res["done"]:
                    continue
                t1 = time.time()
                rng = np.random.default_rng(rng_base + zlib.crc32(tag.encode()) % 997)
                torch.manual_seed(rng_base + 17); random.seed(rng_base)
                orc = Budgeted(prob, search_q, B)
                try:
                    SEARCH_IMPL[meth](orc, prob, menu, B, rng)
                except OutOfQueries:
                    pass
                cands = orc.top(5) or [tuple(["none"] * prob.N)]
                best = max(cands, key=lambda l: prob.select(list(l)))
                res["records"].append(_record(prob, meth, menu_name, f, list(best), orc.used,
                                              {"trace": orc.trace[::5], "secs": time.time() - t1}))
                res["done"].append(tag); save()
    res["seconds"] = res.get("seconds", 0) + time.time() - t0
    save()
    print(f"[{env.cfg.model} {fault} seed={seed}] done in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--faults", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--search", action="store_true", help="also run the search/MARL baselines")
    ap.add_argument("--methods", nargs="+", default=list(SEARCH_METHODS))
    ap.add_argument("--search-q", type=int, default=300)
    ap.add_argument("--refine-q", type=int, default=100)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--search-samples", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="runs/codealloc")
    a = ap.parse_args(argv)
    if a.smoke:
        cfg = C.smoke_config(fault_model="iid")
    else:
        cfg = ExperimentConfig(model=a.model, dataset=a.dataset, fault_model="iid",
                               search_split="test_half", search_samples=a.search_samples)
    from .env import build_env
    env = build_env(cfg)
    for fault in a.faults:
        for s in a.seeds:
            out = os.path.join(a.out, cfg.model, fault.replace(":", "_"), f"seed{s}")
            run_setting(env, fault, s, out, a.search, search_q=a.search_q, refine_q=a.refine_q,
                        trials=a.trials, methods=a.methods)


if __name__ == "__main__":
    main()
