"""
config.py — every constant the experiments depend on, in one place.

Defaults reproduce the protocol of the IEEE Access manuscript
("Cooperative Multi-Agent Reinforcement Learning With Monotonic Value
Factorization for Budget-Aware Soft-Error Protection of Quantized DNNs"):

  * INT-8 weights, per-tensor symmetric, (72,64) SECDED at 64-bit-word
    granularity, decision variable = one protect / do-not-protect bit per layer;
  * BER = 0.01 for training;
  * normalised team reward with a_tol = 0.10 and p = 2, alpha swept over
    {0.1, 0.2, 0.3, 0.4} with three RL seeds;
  * 2,000 iterations, 12 fault draws per team reward, epsilon 1.0 -> 0.05 over
    the first 2/3 of the run;
  * held-out evaluation: 10 fault-seed blocks x 10 draws on the full test split.

There is no Stage-1 profiling and no vulnerability categorisation anywhere in
this package: the paper showed the per-weight vulnerability signal carries no
within-layer structure on this network (19/21 layers have zero between-group
variance), so the layer is the decision unit and each agent observes only
[depth, log-size, normalised protection cost].
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Hardware / memory model (fixed by the problem, not tuned)
# ---------------------------------------------------------------------------
BITS_PER_WEIGHT = 8          # INT-8
WORD_BITS = 64               # 64-bit memory word
WEIGHTS_PER_WORD = WORD_BITS // BITS_PER_WEIGHT   # 8 INT-8 weights per word
SECDED_PARITY_BITS = 8       # (72,64) shortened Hsiao SECDED
META_BITS_PER_LAYER = 1      # one bit per layer records the protect decision

# ---------------------------------------------------------------------------
# Fault-seed blocks. Every accuracy estimate is a Monte-Carlo average over
# fault draws; the draws are partitioned by PURPOSE so a policy is never
# selected or reported on the draws it was trained against.
# ---------------------------------------------------------------------------
TRAIN_SEED_BASE = 20_250_714          # training rewards (as in the original code)
CALIBRATION_SEED_BASE = TRAIN_SEED_BASE + 500_000     # feasibility probe
SELECTION_SEED_BASE = TRAIN_SEED_BASE + 1_000_000     # best-policy selection
HELDOUT_SEED_BASE = 900_000_000       # held-out reporting blocks
HELDOUT_SEED_STRIDE = 1_000           # gap between held-out blocks
SENSITIVITY_SEED_BASE = 700_000_000   # per-layer sensitivity probes (baselines)


@dataclass
class ExperimentConfig:
    """One (model, dataset, split) experiment. Serialised next to every result."""

    model: str = "resnet18"             # resnet18 | mini_resnet | vgg | mini_vgg
    dataset: str = "cifar10"            # cifar10 | mnist | synthetic
    experiment_seed: int = 42           # fixes the model checkpoint / data subsets
    data_dir: str = "data"
    run_root: str = "runs"
    checkpoint_dir: str = "checkpoints"

    # Evaluation splits.
    #   "train_tail": search subset = first `search_samples` images of the last
    #                 5,000 training images (the paper's protocol; P_0 = 1.000 on
    #                 the pretrained ResNet-18, i.e. memorised images).
    #   "test_half":  search/selection on the first half of the test split and
    #                 held-out reporting on the second half — the "honest search"
    #                 fix for the leakage limitation (experiment V1).
    search_split: str = "train_tail"
    search_samples: int = 1000          # images per training-reward evaluation
    selection_samples: int = 5000       # images per best-policy selection score
    batch_size: int = 256

    ber: float = 0.01
    # Fault model (faultmodels.PRESETS): "ideal" = the paper's model (iid flips,
    # protected layers never flip). Others add realistic SECDED decoding,
    # multi-bit bursts and interleaving; a protected layer then uses level
    # `protect_level`.
    fault_model: str = "ideal"
    protect_level: str = "secded"

    # Reward
    a_tol: float = 0.10
    reward_p: float = 2.0

    # Monte-Carlo budgets
    n_fault_trials: int = 12            # draws per training reward (paper: 12)
    selection_trials: int = 6           # draws per best-policy selection score
    heldout_blocks: int = 10
    heldout_trials_per_block: int = 10

    # Learning (shared by every RL method)
    num_iters: int = 2000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_frac: float = 2.0 / 3.0
    lr: float = 1e-3
    batch: int = 64
    replay_capacity: int = 10_000
    grad_clip: float = 10.0
    trunk_hidden: List[int] = field(default_factory=lambda: [512, 256])
    head_hidden: int = 64
    mix_embed: int = 32
    hyper_hidden: int = 64
    eval_every: int = 300               # greedy selection-score cadence
    early_stop: bool = True
    convergence_window: int = 3
    convergence_rel_tol: float = 0.02
    checkpoint_every: int = 100

    # Sequential (single-agent) formulation
    seq_gamma: float = 1.0
    seq_target_update: int = 100
    seq_dense_accuracy: bool = True     # the paper's sequential baseline

    # Environment evaluation cache (exact: evaluations are fully seeded)
    eval_cache_size: int = 8192

    # ------------------------------------------------------------------
    @property
    def experiment_id(self) -> str:
        split = "" if self.search_split == "train_tail" else f"_{self.search_split}"
        fm = "" if self.fault_model == "ideal" else f"_fm-{self.fault_model}"
        if self.fault_model != "ideal" and self.protect_level != "secded":
            fm += f"-{self.protect_level}"
        ber = "" if abs(self.ber - 0.01) < 1e-12 else f"_ber{self.ber:g}"
        return f"{self.model}_{self.dataset}_seed{self.experiment_seed}{split}{fm}{ber}"

    @property
    def run_dir(self) -> str:
        return os.path.join(self.run_root, self.experiment_id)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **kw: Any) -> "ExperimentConfig":
        return dataclasses.replace(self, **kw)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_json(cls, path: str) -> "ExperimentConfig":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def smoke_config(**overrides: Any) -> ExperimentConfig:
    """A seconds-scale configuration on synthetic data and a tiny model; used by
    the tests and by `python -m eccmarl smoke` to check a fresh install."""
    base = ExperimentConfig(
        model="mini_vgg", dataset="synthetic", search_samples=32,
        selection_samples=32, batch_size=64, n_fault_trials=2,
        selection_trials=2, heldout_blocks=3, heldout_trials_per_block=2,
        num_iters=60, eval_every=20, batch=16, replay_capacity=500,
        trunk_hidden=[64, 32], head_hidden=16, mix_embed=8, hyper_hidden=16,
        checkpoint_every=1_000_000, early_stop=False, run_root="runs_smoke",
    )
    return base.replace(**overrides)


def optional_int(x: Optional[str]) -> Optional[int]:
    return None if x in (None, "", "none", "None") else int(x)
