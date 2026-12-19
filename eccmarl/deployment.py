"""
deployment.py — the dev <-> device contract (paper Algorithm 2, Sec. III-F).

Dev side, `write_bundle`: take a selected joint action, compile it to a
per-word SECDED layout (the list of protected layers, their word ranges and
parity-bit counts), and export everything the device needs to replay the
IDENTICAL fault plan on the IDENTICAL images:

    artifacts/<name>/
        manifest.json     model/dataset/seed, action, R, reward scheme, fault plan,
                          dev-predicted accuracy-under-fault + SDC (policy AND a
                          matched-cost baseline), ECC layout
        eval_subset.json  fixed held-out indices
        model_fp32.pth    FP32 checkpoint (fake-quant INT-8 is rebuilt from it)

Device side, `run_deploy` (python -m eccmarl deploy-replay --artifacts DIR):
rebuild the INT-8 model, replay the fault plan (trial t uses seed base+t, the
same SplitMix64 per-layer streams), measure accuracy and SDC, and compare with
the dev predictions. Acceptance is RELATIVE (agreement within 3 points and the
policy-vs-baseline ranking preserved), because absolute accuracy differs
across kernels.

Status: implemented and tested on CPU (dev == device dry run); not yet run on
the Jetson Orin, as stated in the paper's limitations.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import SECDED_PARITY_BITS, WEIGHTS_PER_WORD, ExperimentConfig
from .data import Split
from .env import ProtectionEnv
from .faults import FaultInjector, plane_masks_from_action

ACC_TOL = 0.03
SDC_TOL = 0.03


def ecc_layout(env: ProtectionEnv, action: Sequence[int]) -> List[Dict[str, Any]]:
    """Word-granular SECDED layout: contiguous word ranges per protected layer."""
    layout, word = [], 0
    for i, (name, n) in enumerate(zip(env.layer_names, env.memory.n_weights)):
        words = math.ceil(n / WEIGHTS_PER_WORD)
        if int(action[i]):
            layout.append({"layer": name, "first_word": word, "n_words": words,
                           "parity_bits": words * SECDED_PARITY_BITS})
        word += words
    return layout


@torch.no_grad()
def replay(model, images: torch.Tensor, labels: torch.Tensor, action: Sequence[int], ber: float,
           n_trials: int, base_seed: int, batch_size: int = 256) -> Dict[str, Any]:
    dev = next(model.buffers()).device
    inj = FaultInjector(model)
    pm = plane_masks_from_action(action)

    def predict():
        return torch.cat([model(images[i:i + batch_size].to(dev)).argmax(1).cpu()
                          for i in range(0, images.shape[0], batch_size)])

    clean = predict()
    accs, sdcs = [], []
    for t in range(n_trials):
        inj.inject(pm, ber, base_seed + t)
        p = predict()
        inj.restore()
        accs.append(float((p == labels).float().mean()))
        sdcs.append(float((p != clean).float().mean()))
    return {"clean_accuracy": float((clean == labels).float().mean()),
            "mean_accuracy": float(np.mean(accs)), "std_accuracy": float(np.std(accs)),
            "mean_sdc": float(np.mean(sdcs)), "per_trial_accuracy": accs, "per_trial_sdc": sdcs}


def write_bundle(env: ProtectionEnv, action: Sequence[int], baseline_action: Sequence[int],
                 out_dir: str, reward_meta: Dict[str, Any], n_images: int = 1024,
                 n_trials: int = 20, base_seed: int = 777) -> Dict[str, Any]:
    from .modelzoo import checkpoint_path

    cfg = env.cfg
    os.makedirs(out_dir, exist_ok=True)
    held = env.splits["heldout"]
    rng = np.random.default_rng(cfg.experiment_seed)
    idx = sorted(rng.choice(len(held), size=min(n_images, len(held)), replace=False).tolist())
    imgs, labs = held.images[idx].cpu(), held.labels[idx].cpu()
    dev_pred = {name: replay(env.model, imgs, labs, a, cfg.ber, n_trials, base_seed)
                for name, a in (("policy", action), ("baseline", baseline_action))}
    ck = checkpoint_path(cfg)
    if os.path.isfile(ck):
        shutil.copy2(ck, os.path.join(out_dir, "model_fp32.pth"))
    with open(os.path.join(out_dir, "eval_subset.json"), "w") as fh:
        json.dump({"split": "heldout", "search_split": cfg.search_split, "indices": idx}, fh)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), "config": cfg.to_dict(),
        "layers": env.layer_names, "action": [int(x) for x in action],
        "baseline_action": [int(x) for x in baseline_action],
        "redundancy": {"policy": env.memory.redundancy(action),
                       "baseline": env.memory.redundancy(baseline_action), "r_max": env.r_max},
        "ecc_layout": ecc_layout(env, action), "reward_scheme": reward_meta,
        "fault_plan": {"ber": cfg.ber, "n_trials": n_trials, "base_seed": base_seed,
                       "seeding": "splitmix64(trial_seed, layer_idx)"},
        "dev_predicted": dev_pred,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def compare(dev: Dict[str, Any], measured: Dict[str, Any]) -> Dict[str, Any]:
    checks = {}
    for k in ("policy", "baseline"):
        d = abs(dev[k]["mean_accuracy"] - measured[k]["mean_accuracy"])
        checks[f"acc_{k}"] = {"dev": dev[k]["mean_accuracy"], "measured": measured[k]["mean_accuracy"],
                              "delta": d, "passed": d <= ACC_TOL}
    d = abs(dev["policy"]["mean_sdc"] - measured["policy"]["mean_sdc"])
    checks["sdc_policy"] = {"delta": d, "passed": d <= SDC_TOL}
    dev_order = dev["policy"]["mean_accuracy"] >= dev["baseline"]["mean_accuracy"]
    meas_order = measured["policy"]["mean_accuracy"] >= measured["baseline"]["mean_accuracy"]
    checks["ranking_preserved"] = {"passed": dev_order == meas_order}
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def run_deploy(artifacts_dir: str, data_dir: str = "data",
               device: Optional[torch.device] = None) -> Dict[str, Any]:
    from .data import load_splits
    from .models import build_model, num_classes
    from .quant import build_fake_quant_model

    with open(os.path.join(artifacts_dir, "manifest.json")) as fh:
        man = json.load(fh)
    with open(os.path.join(artifacts_dir, "eval_subset.json")) as fh:
        idx = json.load(fh)["indices"]
    cfg = ExperimentConfig.from_dict(man["config"]).replace(data_dir=data_dir)
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    fp = build_model(cfg.model, num_classes(cfg.dataset))
    ck = os.path.join(artifacts_dir, "model_fp32.pth")
    if os.path.isfile(ck):
        fp.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False))
    else:   # synthetic dry runs
        from .modelzoo import load_fp32
        fp = load_fp32(cfg)
    model = build_fake_quant_model(fp, device=device)
    held = load_splits(cfg, torch.device("cpu"))["heldout"]
    imgs, labs = held.images[idx], held.labels[idx]
    fp_ = man["fault_plan"]
    measured = {name: replay(model, imgs, labs, man[key], fp_["ber"], fp_["n_trials"], fp_["base_seed"])
                for name, key in (("policy", "action"), ("baseline", "baseline_action"))}
    result = {"measured": measured, **compare(man["dev_predicted"], measured),
              "device": str(device)}
    with open(os.path.join(artifacts_dir, "comparison_report.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result
