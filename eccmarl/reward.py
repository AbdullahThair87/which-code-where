"""
reward.py — the normalised two-term team reward (unchanged from the paper).

    r(a) = -[ alpha * d(dA / a_tol) + (1 - alpha) * R(a) / R_max ]

    d(x) = x^p              x <= 1   (convex inside the accuracy budget)
           1 + p * ln(x)    x >  1   (never flat outside it; C^1 at x = 1)

dA = max(0, P_0 - A) is floored at zero so a lucky fault draw cannot pay a
positive reward. Both terms are dimensionless ("fraction of the error budget
spent", "fraction of full protection bought"), so alpha is a single, readable
exchange rate and the only knob swept to trace the frontier. a_tol and p are
specifications, not dials.

Every search method in this repository — QMIX, VDN, IQL, the sequential agent,
greedy, GA, CEM, SA, random search, exhaustive — optimises this same object, so
the comparisons are on one objective by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class NormalisedReward:
    alpha: float
    a_tol: float
    r_max: float
    p: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.a_tol <= 0 or self.r_max <= 0 or self.p < 1:
            raise ValueError("need a_tol > 0, r_max > 0, p >= 1")

    def damage(self, P_0: float, A: float) -> float:
        x = max(0.0, P_0 - A) / self.a_tol
        return x ** self.p if x <= 1.0 else 1.0 + self.p * math.log(x)

    def redundancy_ratio(self, R: float) -> float:
        return min(1.0, max(0.0, R / self.r_max))

    def over_budget(self, P_0: float, A: float) -> bool:
        return (P_0 - A) > self.a_tol

    def __call__(self, P_0: float, A: float, R: float) -> float:
        return -(self.alpha * self.damage(P_0, A) + (1.0 - self.alpha) * self.redundancy_ratio(R))

    def metadata(self) -> Dict[str, Any]:
        return {"scheme": "normalised_atol_v1", "alpha": self.alpha, "a_tol": self.a_tol,
                "r_max": self.r_max, "p": self.p}


def linear_alpha_grid(lo: float, hi: float, step: float) -> List[float]:
    n = (hi - lo) / step
    if abs(n - round(n)) > 1e-6:
        raise ValueError("step must evenly divide hi - lo")
    return [round(lo + i * step, 10) for i in range(int(round(n)) + 1)]


def logit_alpha_grid(n: int, lo: float = 0.1, hi: float = 0.9) -> List[float]:
    """n values evenly spaced in log(alpha / (1 - alpha)) — only that ratio moves the optimum."""
    lg = lambda a: math.log(a / (1 - a))
    sg = lambda z: 1 / (1 + math.exp(-z))
    if n == 1:
        return [sg(0.5 * (lg(lo) + lg(hi)))]
    return [sg(lg(lo) + i * (lg(hi) - lg(lo)) / (n - 1)) for i in range(n)]
