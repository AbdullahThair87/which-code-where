"""
search.py — black-box optimisers of the SAME team reward, under the SAME
evaluator and a matched query budget.

    random      uniform random joint actions
    greedy_fwd  start unprotected; repeatedly add the layer with the best reward gain
    greedy_bwd  start fully protected; repeatedly drop the layer with the best gain
    anneal      simulated annealing with single-bit flips
    ga          genetic algorithm (tournament, uniform crossover, 1/N mutation, elitism)
    cem         cross-entropy method over independent Bernoulli(p_i)
    exhaustive  all 2^N actions (only for N <= 16, e.g. mini_resnet's 13 layers)

Each optimiser only sees reward(a) computed from `env.train_eval(a)` — the
training split and training fault seeds — exactly the signal the RL agents
learn from, and is stopped after `budget` queries (default: cfg.num_iters,
i.e. the same 2,000 whole-model evaluations QMIX receives).

Selection matches the RL methods: the top-K distinct candidates by training
reward are re-scored on the selection split / selection seed block, and the
best selection score is returned.
"""

from __future__ import annotations

import heapq
import itertools
import math
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..env import ProtectionEnv
from ..redundancy import action_to_bits
from .common import JsonlLog, RunResult, Selector, finalize, make_reward, seed_everything

SEARCHERS = ("random", "greedy_fwd", "greedy_bwd", "anneal", "ga", "cem", "exhaustive")


class BudgetExhausted(Exception):
    pass


class Oracle:
    """Budgeted, memoising reward oracle over the training evaluator."""

    def __init__(self, env: ProtectionEnv, reward, budget: int, log: JsonlLog, top_k: int = 5):
        self.env, self.reward, self.budget, self.log = env, reward, budget, log
        self.P0 = env.P_0["search"]
        self.queries = 0
        self.seen: Dict[str, float] = {}
        self.top_k = top_k
        self.trace: List[Tuple[int, float]] = []
        self.best = -float("inf")

    def __call__(self, a: np.ndarray) -> float:
        if self.queries >= self.budget:
            raise BudgetExhausted
        key = action_to_bits(a)
        res = self.env.train_eval(a)       # counted as a training query even if cached
        self.queries += 1
        r = self.reward(self.P0, res.accuracy, res.redundancy)
        self.seen[key] = r
        if r > self.best:
            self.best = r
        self.trace.append((self.queries, self.best))
        self.log.write({"query": self.queries, "reward": r, "accuracy": res.accuracy,
                        "redundancy": res.redundancy, "best": self.best, "action": key})
        return r

    def top_candidates(self) -> List[List[int]]:
        best = heapq.nlargest(self.top_k, self.seen.items(), key=lambda kv: kv[1])
        return [[int(c) for c in k] for k, _ in best]


# ---------------------------------------------------------------------------
def _random(f, N, rng, **_):
    while True:
        f(rng.integers(0, 2, size=N))


def _greedy(f, N, rng, start: int, **_):
    a = np.full(N, start, dtype=np.int64)
    cur = f(a)
    remaining = set(range(N))
    while remaining:
        best_gain, best_i = 0.0, None
        for i in sorted(remaining):
            b = a.copy(); b[i] = 1 - start
            v = f(b)
            if v - cur > best_gain:
                best_gain, best_i = v - cur, i
        if best_i is None:
            return
        a[best_i] = 1 - start; cur += best_gain; remaining.discard(best_i)


def _anneal(f, N, rng, T0: float = 0.05, T1: float = 1e-4, budget: int = 2000, **_):
    a = rng.integers(0, 2, size=N)
    cur = f(a)
    k = 0
    while True:
        T = T0 * (T1 / T0) ** min(1.0, k / max(1, budget))
        b = a.copy(); i = rng.integers(N); b[i] = 1 - b[i]
        v = f(b)
        if v >= cur or rng.random() < math.exp((v - cur) / T):
            a, cur = b, v
        k += 1


def _ga(f, N, rng, pop: int = 20, elite: int = 2, pmut: Optional[float] = None, **_):
    pmut = pmut or 1.0 / N
    P = rng.integers(0, 2, size=(pop, N))
    P[0] = 1                                   # seed with the two corner solutions
    P[1] = 0
    fit = np.array([f(x) for x in P])
    while True:
        order = np.argsort(-fit)
        new = [P[i].copy() for i in order[:elite]]
        new_fit = [fit[i] for i in order[:elite]]
        while len(new) < pop:
            def tour():
                i, j = rng.integers(pop, size=2)
                return P[i] if fit[i] >= fit[j] else P[j]
            p1, p2 = tour(), tour()
            child = np.where(rng.random(N) < 0.5, p1, p2)
            m = rng.random(N) < pmut
            child[m] = 1 - child[m]
            new.append(child); new_fit.append(f(child))
        P, fit = np.stack(new), np.array(new_fit)


def _cem(f, N, rng, n_samples: int = 20, elite_frac: float = 0.2, smooth: float = 0.7, **_):
    p = np.full(N, 0.5)
    n_el = max(2, int(round(n_samples * elite_frac)))
    while True:
        X = (rng.random((n_samples, N)) < p).astype(np.int64)
        v = np.array([f(x) for x in X])
        el = X[np.argsort(-v)[:n_el]]
        p = smooth * el.mean(0) + (1 - smooth) * p
        p = np.clip(p, 0.02, 0.98)


def _exhaustive(f, N, rng, **_):
    if N > 16:
        raise ValueError(f"exhaustive search over 2^{N} actions is not feasible (N <= 16 only)")
    for bits in itertools.product((0, 1), repeat=N):
        f(np.array(bits, dtype=np.int64))
    raise BudgetExhausted


_IMPL: Dict[str, Callable] = {
    "random": _random,
    "greedy_fwd": lambda f, N, rng, **k: _greedy(f, N, rng, start=0),
    "greedy_bwd": lambda f, N, rng, **k: _greedy(f, N, rng, start=1),
    "anneal": _anneal, "ga": _ga, "cem": _cem, "exhaustive": _exhaustive,
}


def run_search(env: ProtectionEnv, method: str, alpha: float, seed: Optional[int],
               budget: Optional[int] = None, out_dir: Optional[str] = None,
               top_k: int = 5, verbose: bool = True) -> RunResult:
    if method not in _IMPL:
        raise ValueError(f"unknown searcher {method!r}; choose from {SEARCHERS}")
    cfg = env.cfg
    env.start_run()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    reward = make_reward(env, alpha)
    budget = int(budget if budget is not None else cfg.num_iters)
    if method == "exhaustive":
        budget = max(budget, 2 ** env.N)
    log = JsonlLog(os.path.join(out_dir, "search_log.jsonl") if out_dir else None)
    oracle = Oracle(env, reward, budget, log, top_k=top_k)
    t0 = time.time()
    try:
        _IMPL[method](oracle, env.N, rng, budget=budget)
    except BudgetExhausted:
        pass
    sel = Selector(env, reward)
    for cand in oracle.top_candidates():
        sel.score(cand, oracle.queries)
    if verbose:
        print(f"[{method} a={alpha:.2f} s={seed}] queries={oracle.queries} "
              f"train_best={oracle.best:+.4f} sel_best={sel.best_score:+.4f}", flush=True)
    result = finalize(method, env, reward, sel, seed, t0, oracle.queries, False, budget,
                      extra={"train_best_reward": oracle.best, "distinct_actions": len(oracle.seen),
                             "best_so_far": oracle.trace[:: max(1, len(oracle.trace) // 200)]})
    if out_dir:
        result.save(os.path.join(out_dir, "result.json"))
    return result
