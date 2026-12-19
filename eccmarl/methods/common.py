"""
common.py — pieces every search method shares: seeding, the epsilon schedule,
the best-policy selector, result records and run directories.

Selection discipline (identical for every method): candidate policies are
scored with the SAME reward object used for training, but on the *selection*
split and the *selection* fault-seed block, both disjoint from the training
draws. Picking the best of many candidates on the draws they were optimised
against would return the luckiest candidate, not the best one.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .. import config as C
from ..env import ProtectionEnv
from ..redundancy import action_to_bits
from ..reward import NormalisedReward


def seed_everything(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epsilon_at(it: int, decay_iters: int, start: float, end: float) -> float:
    return start - min(1.0, it / max(1, decay_iters)) * (start - end)


def make_reward(env: ProtectionEnv, alpha: float) -> NormalisedReward:
    return NormalisedReward(alpha=alpha, a_tol=env.cfg.a_tol, r_max=env.r_max, p=env.cfg.reward_p)


class Selector:
    """Scores candidate joint actions on the selection split / seed block and
    keeps the best. Also records the curve early stopping reads."""

    def __init__(self, env: ProtectionEnv, reward: NormalisedReward):
        self.env, self.reward = env, reward
        self.best_score = -float("inf")
        self.best_action: Optional[List[int]] = None
        self.best_info: Dict[str, Any] = {}
        self.curve: List[Dict[str, Any]] = []

    def score(self, action: Sequence[int], it: int, final: bool = False) -> float:
        res = self.env.selection_eval(action)
        s = self.reward(self.env.P_0["selection"], res.accuracy, res.redundancy)
        rec = {"iter": it, "score": s, "accuracy": res.accuracy, "redundancy": res.redundancy,
               "action": action_to_bits(action), "is_final": final}
        self.curve.append(rec)
        if s > self.best_score:
            self.best_score, self.best_action, self.best_info = s, [int(x) for x in action], rec
        return s

    def plateaued(self, window: int, rel_tol: float) -> bool:
        scores = [c["score"] for c in self.curve if not c["is_final"]]
        if len(scores) < 2 * window:
            return False
        recent, prior = np.mean(scores[-window:]), np.mean(scores[-2 * window:-window])
        return (recent - prior) / max(abs(prior), 1e-6) < rel_tol


@dataclass
class RunResult:
    method: str
    alpha: float
    seed: Optional[int]
    best_action: List[int]
    selection: Dict[str, Any]
    search_eval: Dict[str, Any]          # best action on the search split (paper Table 3 analogue)
    counters: Dict[str, Any]
    wall_time_sec: float
    iterations: int
    converged: bool
    budget: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        d = asdict(self)
        d["best_action_bits"] = action_to_bits(self.best_action)
        with open(path, "w") as fh:
            json.dump(d, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "RunResult":
        with open(path) as fh:
            d = json.load(fh)
        d.pop("best_action_bits", None)
        return cls(**d)


def finalize(method: str, env: ProtectionEnv, reward: NormalisedReward, sel: Selector,
             seed: Optional[int], t0: float, iterations: int, converged: bool,
             budget: Optional[int], extra: Optional[Dict[str, Any]] = None) -> RunResult:
    a = sel.best_action if sel.best_action is not None else [1] * env.N
    s = env.evaluate(a, split="search", n_trials=env.cfg.n_fault_trials,
                     seed_base=C.TRAIN_SEED_BASE, purpose="report")
    P0 = env.P_0["search"]
    return RunResult(
        method=method, alpha=reward.alpha, seed=seed, best_action=a, selection=sel.best_info,
        search_eval={"accuracy": s.accuracy, "accuracy_std": s.accuracy_std,
                     "redundancy": s.redundancy, "r_over_rmax": s.redundancy / env.r_max,
                     "delta_a": P0 - s.accuracy, "P_0": P0,
                     "within_tol": (P0 - s.accuracy) <= env.cfg.a_tol,
                     "reward": reward(P0, s.accuracy, s.redundancy)},
        counters=env.counters(), wall_time_sec=time.time() - t0, iterations=iterations,
        converged=converged, budget=budget, extra=extra or {})


def run_dir(env: ProtectionEnv, method: str, alpha: float, seed: Optional[int],
            tag: str = "") -> str:
    name = f"a{alpha:.3f}_s{seed if seed is not None else 'na'}"
    return os.path.join(env.cfg.run_dir, method + (f"_{tag}" if tag else ""), name)


class JsonlLog:
    def __init__(self, path: Optional[str], fresh: bool = True):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            if fresh and os.path.exists(path):
                os.remove(path)

    def write(self, rec: Dict[str, Any]) -> None:
        if self.path:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
