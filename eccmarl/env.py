"""
env.py — the protection problem as one shared, seeded evaluator.

A joint action a in {0,1}^N (1 = protect layer i with SECDED) is scored by
faulting every unprotected layer at BER simultaneously, measuring top-1
accuracy, averaging over fault draws, and computing R(a). Every method in the
repository — the MARL agents, the sequential agent, the heuristics and the
black-box optimisers — reads the problem ONLY through `ProtectionEnv`, so they
share one fault model, one set of fault draws per purpose, one accuracy
estimator, and one evaluation counter.

Agents observe o_i = [i/N, log N_i / max log N, c_i / max c] (paper Eq. 5).
There are no vulnerability features and no categories.

Evaluations are deterministic in (action, split, n_trials, seed_base), so
repeated queries are served from an exact LRU cache. The counters record both
the number of *queries* (the sample-complexity axis used for budget-matched
comparisons) and the number of *fresh* evaluations (the wall-clock axis).
"""

from __future__ import annotations

import os

import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .config import ExperimentConfig
from .data import Split
from .faults import FaultInjector, plane_masks_from_action
from .faultmodels import RealisticInjector, get_fault_model, level_redundancy, levels_from_action
from .redundancy import MemoryModel


@dataclass
class EvalResult:
    accuracy: float                 # mean top-1 accuracy over trials
    accuracy_std: float             # std across trials
    redundancy: float
    per_trial: Tuple[float, ...]
    sdc: Optional[float] = None     # mean fraction of predictions changed vs. clean


class ProtectionEnv:
    def __init__(self, model: nn.Module, splits: Dict[str, Split], cfg: ExperimentConfig):
        self.model = model.eval()
        self.cfg = cfg
        self.splits = splits
        self.injector = FaultInjector(model)
        self.layer_names = self.injector.names
        self.N = self.injector.num_layers
        self.memory = MemoryModel(tuple(self.injector.n_weights))
        self.device = self.injector.device
        self.fault_model = get_fault_model(cfg.fault_model)
        self.rinjector = RealisticInjector(self.injector)

        # Static observations (N, 3) and the mixer's global state (3N,).
        logs = np.log(np.maximum(1, np.array(self.injector.n_weights, dtype=np.float64)))
        self.obs = np.stack([
            np.arange(self.N) / self.N,
            logs / logs.max(),
            self.memory.cost_normalised,
        ], axis=1).astype(np.float32)
        self.global_state = self.obs.reshape(-1).copy()

        self._clean_preds: Dict[str, torch.Tensor] = {}
        self.P_0: Dict[str, float] = {}
        for name in splits:
            preds = self._predict(splits[name])
            self._clean_preds[name] = preds
            self.P_0[name] = float((preds == splits[name].labels).float().mean().item())

        self._cache: "OrderedDict[tuple, EvalResult]" = OrderedDict()
        self.queries: Dict[str, int] = defaultdict(int)
        self.fresh: Dict[str, int] = defaultdict(int)
        self.forward_passes: Dict[str, int] = defaultdict(int)
        self.eval_seconds: Dict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _predict(self, split: Split) -> torch.Tensor:
        bs = self.cfg.batch_size
        if split.images.dtype == torch.uint8:
            from .data import normalise_uint8
            out = [self.model(normalise_uint8(split.images[i:i + bs])).argmax(1)
                   for i in range(0, len(split), bs)]
        else:
            out = [self.model(split.images[i:i + bs]).argmax(1) for i in range(0, len(split), bs)]
        return torch.cat(out)

    @property
    def r_max(self) -> float:
        return self.memory.r_max

    def redundancy(self, action: Sequence[int]) -> float:
        return self.memory.redundancy(action)

    # ------------------------------------------------------------------
    def evaluate_planes(self, plane_masks: Sequence[int], *, split: str, n_trials: int,
                        seed_base: int, purpose: str, ber: Optional[float] = None,
                        with_sdc: bool = False, redundancy: Optional[float] = None,
                        use_cache: bool = True) -> EvalResult:
        """Core evaluator on per-layer plane masks (0xFF = layer protected)."""
        ber = self.cfg.ber if ber is None else float(ber)
        pm = tuple(int(x) for x in plane_masks)
        if len(pm) != self.N:
            raise ValueError(f"expected {self.N} plane masks, got {len(pm)}")
        key = (pm, split, int(n_trials), int(seed_base), round(ber, 12), bool(with_sdc))
        self.queries[purpose] += 1
        if use_cache and key in self._cache:
            self._cache.move_to_end(key)
            res = self._cache[key]
            if redundancy is not None and res.redundancy != redundancy:
                res = EvalResult(res.accuracy, res.accuracy_std, redundancy, res.per_trial, res.sdc)
            return res

        t0 = time.time()
        sp = self.splits[split]
        clean = self._clean_preds[split]
        accs, sdcs = [], []
        for t in range(n_trials):
            self.injector.inject(pm, ber, seed_base + t)
            preds = self._predict(sp)
            self.injector.restore()
            accs.append(float((preds == sp.labels).float().mean().item()))
            if with_sdc:
                sdcs.append(float((preds != clean).float().mean().item()))
        self.fresh[purpose] += 1
        self.forward_passes[purpose] += n_trials
        self.eval_seconds[purpose] += time.time() - t0

        if redundancy is None:
            redundancy = self.memory.redundancy([1 if p == 0xFF else 0 for p in pm])
        res = EvalResult(float(np.mean(accs)), float(np.std(accs)), float(redundancy),
                         tuple(accs), float(np.mean(sdcs)) if with_sdc else None)
        if use_cache:
            self._cache[key] = res
            if len(self._cache) > self.cfg.eval_cache_size:
                self._cache.popitem(last=False)
        return res

    def evaluate_levels(self, levels: Sequence[str], *, split: str, n_trials: int, seed_base: int,
                        purpose: str, ber: Optional[float] = None, with_sdc: bool = False,
                        redundancy: Optional[float] = None, fault_model=None,
                        use_cache: bool = True) -> EvalResult:
        """Evaluator for per-layer protection LEVELS under a realistic fault
        model (faultmodels.py). Same seeding / caching contract as
        evaluate_planes."""
        fm = fault_model or self.fault_model
        ber = self.cfg.ber if ber is None else float(ber)
        lv = tuple(str(x) for x in levels)
        if len(lv) != self.N:
            raise ValueError(f"expected {self.N} levels, got {len(lv)}")
        key = ("L", fm.name, lv, split, int(n_trials), int(seed_base), round(ber, 12), bool(with_sdc))
        self.queries[purpose] += 1
        if use_cache and key in self._cache:
            self._cache.move_to_end(key)
            res = self._cache[key]
            if redundancy is not None and res.redundancy != redundancy:
                res = EvalResult(res.accuracy, res.accuracy_std, redundancy, res.per_trial, res.sdc)
            return res
        t0 = time.time()
        sp = self.splits[split]
        clean = self._clean_preds[split]
        accs, sdcs = [], []
        for t in range(n_trials):
            self.rinjector.inject(lv, fm, ber, seed_base + t)
            preds = self._predict(sp)
            self.rinjector.restore()
            accs.append(float((preds == sp.labels).float().mean().item()))
            if with_sdc:
                sdcs.append(float((preds != clean).float().mean().item()))
        self.fresh[purpose] += 1
        self.forward_passes[purpose] += n_trials
        self.eval_seconds[purpose] += time.time() - t0
        if redundancy is None:
            redundancy = level_redundancy(self.memory.n_weights, lv)
        res = EvalResult(float(np.mean(accs)), float(np.std(accs)), float(redundancy),
                         tuple(accs), float(np.mean(sdcs)) if with_sdc else None)
        if use_cache:
            self._cache[key] = res
            if len(self._cache) > self.cfg.eval_cache_size:
                self._cache.popitem(last=False)
        return res

    def evaluate(self, action: Sequence[int], *, split: str = "search",
                 n_trials: Optional[int] = None, seed_base: int = C.TRAIN_SEED_BASE,
                 purpose: str = "train", ber: Optional[float] = None,
                 with_sdc: bool = False) -> EvalResult:
        a = [int(x) for x in action]
        if not self.fault_model.ideal_ecc:
            return self.evaluate_levels(
                levels_from_action(a, self.cfg.protect_level), split=split,
                n_trials=self.cfg.n_fault_trials if n_trials is None else n_trials,
                seed_base=seed_base, purpose=purpose, ber=ber, with_sdc=with_sdc,
                redundancy=self.memory.redundancy(a))
        return self.evaluate_planes(
            plane_masks_from_action(a), split=split,
            n_trials=self.cfg.n_fault_trials if n_trials is None else n_trials,
            seed_base=seed_base, purpose=purpose, ber=ber, with_sdc=with_sdc,
            redundancy=self.memory.redundancy(a))

    # Convenience wrappers for the three standard purposes ----------------
    def train_eval(self, action: Sequence[int]) -> EvalResult:
        return self.evaluate(action, split="search", n_trials=self.cfg.n_fault_trials,
                             seed_base=C.TRAIN_SEED_BASE, purpose="train")

    def selection_eval(self, action: Sequence[int]) -> EvalResult:
        return self.evaluate(action, split="selection", n_trials=self.cfg.selection_trials,
                             seed_base=C.SELECTION_SEED_BASE, purpose="selection")

    def counters(self) -> Dict[str, Dict[str, float]]:
        keys = set(self.queries) | set(self.fresh)
        return {k: {"queries": self.queries[k], "fresh_evals": self.fresh[k],
                    "forward_passes": self.forward_passes[k],
                    "eval_seconds": round(self.eval_seconds[k], 2)} for k in sorted(keys)}

    def counter_state(self):
        return [dict(d) for d in (self.queries, self.fresh, self.forward_passes, self.eval_seconds)]

    def load_counter_state(self, st) -> None:
        for d, v in zip((self.queries, self.fresh, self.forward_passes, self.eval_seconds), st):
            d.clear(); d.update(v)

    def clear_cache(self) -> None:
        self._cache.clear()

    def start_run(self) -> None:
        """Fresh counters and a cold cache, so every method's query count and
        wall-clock time are measured from the same starting point."""
        self.clear_cache()
        self.reset_counters()

    def reset_counters(self) -> None:
        for d in (self.queries, self.fresh, self.forward_passes, self.eval_seconds):
            d.clear()

    # ------------------------------------------------------------------
    def check_tolerance_feasible(self, reward_a_tol: float, n_masks: int = 32,
                                 n_trials: int = 6, seed: int = 0) -> Dict[str, float]:
        """Diagnostic: is a_tol inside the range random layer masks reach? (Not a
        reward input.) Uses the calibration seed block."""
        rng = np.random.default_rng(seed)
        P0 = self.P_0["search"]
        drops = []
        for _ in range(n_masks):
            a = rng.integers(0, 2, size=self.N)
            drops.append(P0 - self.evaluate(a, n_trials=n_trials, seed_base=C.CALIBRATION_SEED_BASE,
                                            purpose="calibration").accuracy)
        da0 = P0 - self.evaluate(np.zeros(self.N, int), n_trials=n_trials,
                                 seed_base=C.CALIBRATION_SEED_BASE, purpose="calibration").accuracy
        return {"a_tol": reward_a_tol, "P_0": P0, "best_random": float(min(drops)),
                "median_random": float(np.median(drops)), "worst_random": float(max(drops)),
                "da_unprotected": float(da0),
                "frac_within_tol": float(np.mean([d <= reward_a_tol for d in drops])),
                "feasible": bool(min(drops) <= reward_a_tol < da0)}


def build_env(cfg: ExperimentConfig, device: Optional[torch.device] = None) -> ProtectionEnv:
    from .data import load_splits
    from .modelzoo import load_int8_model

    if device is None and os.environ.get("ECCMARL_DEVICE"):
        device = torch.device(os.environ["ECCMARL_DEVICE"])
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = load_int8_model(cfg, device)
    return ProtectionEnv(model, load_splits(cfg, device), cfg)
