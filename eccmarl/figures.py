"""
figures.py — paper figures from runs/<exp>/report/heldout_all.json.

    fig_heldout_frontier.pdf   dA (log) vs R/R_max on the held-out split: every
                               learned / searched method (mean +- block std per
                               run) against the heuristic frontiers
    fig_accuracy_curve.pdf     accuracy of epsilon-greedy actions during QMIX
                               training (rolling mean, +-1 s.e. over seeds)
    fig_selection_vs_queries.pdf  best selection score vs training queries —
                               sample efficiency of every method on one axis
    fig_ber_sweep.pdf          held-out accuracy vs BER for the selected policies
    fig_hypervolume.pdf        frontier hypervolume per method (higher is better)

Colours follow the entity, never its rank: every method has a fixed slot, and
markers duplicate the identity so nothing relies on colour alone.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict

import numpy as np

# Fixed categorical order (validated reference palette, light mode).
_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
_INK, _MUTED, _GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
METHOD_STYLE: Dict[str, tuple] = {
    "qmix": (_SLOTS[0], "o"), "sequential_dense": (_SLOTS[1], "s"), "vdn": (_SLOTS[2], "^"),
    "iql": (_SLOTS[3], "v"), "nonmono": (_SLOTS[4], "D"), "ga": (_SLOTS[5], "P"),
    "cem": (_SLOTS[6], "X"), "greedy_fwd": (_SLOTS[7], "<"), "exhaustive": (_INK, "*"),
}
_OTHER = (_MUTED, ".")
LABELS = {"qmix": "QMIX (proposed)", "sequential_dense": "Sequential agent", "vdn": "VDN", "iql": "IQL",
          "nonmono": "Non-monotonic mixer", "ga": "Genetic algorithm", "cem": "Cross-entropy method",
          "greedy_fwd": "Greedy forward", "greedy_bwd": "Greedy backward", "anneal": "Simulated annealing",
          "random": "Random search", "sequential_hybrid": "Sequential (hybrid reward)"}


def _style(group: str):
    base = group.split("_budget")[0]
    return METHOD_STYLE.get(base, _OTHER)


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": _MUTED, "axes.labelcolor": _INK,
                         "xtick.color": _MUTED, "ytick.color": _MUTED, "axes.grid": True,
                         "grid.color": _GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
                         "pdf.fonttype": 42})
    return plt


def fig_frontier(rep, out, rules=("size_asc", "sensitivity", "msb_bitplane")):
    plt = _setup()
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    floor = 1e-4
    dashes = {"size_asc": (0, (4, 2)), "sensitivity": (0, (1, 1.5)), "msb_bitplane": (0, (6, 2, 1, 2)),
              "depth_first": (0, (2, 2)), "depth_last": (0, (3, 1, 1, 1)), "size_desc": (0, (8, 3))}
    for name in rules:
        pts = sorted(rep["heuristic_frontiers"].get(name, []), key=lambda p: p["r_over_rmax"])
        if pts:
            ax.step([p["r_over_rmax"] for p in pts], [max(floor, p["delta_a"]) for p in pts],
                    where="post", color=_MUTED, lw=1, ls=dashes.get(name, "--"),
                    label="rule: " + name.replace("_", " "))
    for g in sorted({r["group"] for r in rep["runs"]}):
        rs = [r for r in rep["runs"] if r["group"] == g]
        col, mk = _style(g)
        budget = "_budget" in g
        ax.errorbar([r["heldout"]["r_over_rmax"] for r in rs],
                    [max(floor, r["heldout"]["delta_a"]) for r in rs],
                    yerr=[r["heldout"]["accuracy_block_std"] for r in rs], fmt=mk, ms=5,
                    color=col, mfc="none" if budget else col, mec=col if budget else "white",
                    mew=1.0 if budget else 0.8, elinewidth=1, capsize=0, zorder=3,
                    label=LABELS.get(g.split("_budget")[0], g) + (" (budget-matched)" if budget else ""))
    ax.axhline(rep["config"]["a_tol"], color=_INK, lw=0.6, ls="-", alpha=0.6, label=r"$\Delta_{tol}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Redundancy $R/R_{max}$")
    ax.set_ylabel(r"Held-out accuracy drop $\Delta A$")
    ax.set_xlim(0, 1.02)
    ax.legend(fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def fig_accuracy_curve(run_dir, out, group="qmix", window=25):
    plt = _setup()
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    alphas = sorted({os.path.basename(p).split("_s")[0] for p in glob.glob(os.path.join(run_dir, group, "a*_s*"))})
    for k, a in enumerate(alphas):
        curves = []
        for p in sorted(glob.glob(os.path.join(run_dir, group, f"{a}_s*", "train_log.jsonl"))):
            acc = [json.loads(l)["accuracy"] for l in open(p)]
            if len(acc) >= window:
                curves.append(np.convolve(acc, np.ones(window) / window, mode="valid"))
        if not curves:
            continue
        L = min(map(len, curves)); C = np.stack([c[:L] for c in curves])
        m = C.mean(0); se = C.std(0, ddof=1) / np.sqrt(len(C)) if len(C) > 1 else np.zeros(L)
        x = np.arange(L) + window
        ax.plot(x, m, color=_SLOTS[k], label=rf"$\alpha$={float(a[1:]):.1f}")
        ax.fill_between(x, m - se, m + se, color=_SLOTS[k], alpha=0.2, lw=0)
    ax.set_xlabel("Training iteration"); ax.set_ylabel("Accuracy under faults")
    ax.legend(ncol=4, fontsize=7)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_selection_vs_queries(rep, run_dir, out):
    plt = _setup()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    groups = sorted({r["group"] for r in rep["runs"]})
    for g in groups:
        col, mk = _style(g)
        for p in glob.glob(os.path.join(run_dir, g, "a0.200_s*", "result.json")):
            d = json.load(open(p))
            curve = d.get("extra", {}).get("selection_curve")
            if curve:
                best, xs, ys = -np.inf, [], []
                for c in curve:
                    best = max(best, c["score"]); xs.append(c["iter"]); ys.append(best)
                ax.plot(xs, ys, color=col, lw=1.2, marker=mk, ms=3,
                        label=LABELS.get(g, g) if p.endswith("s0/result.json") else None)
    ax.set_xlabel("Training queries (whole-model evaluations)")
    ax.set_ylabel(r"Best selection score ($\alpha$=0.2)")
    ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_ber(rep, out):
    plt = _setup()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    rows = rep["ber_sweep"]
    keys = sorted({(r["group"], r["alpha"], r["seed"]) for r in rows}, key=lambda k: (k[0], k[1] or 0, k[2] or 0))
    k_i = 0
    for g, a, s in keys:
        if g != "unprotected" and s not in (0, None):
            continue
        rr = sorted([r for r in rows if (r["group"], r["alpha"], r["seed"]) == (g, a, s)], key=lambda r: r["ber"])
        col = _MUTED if g == "unprotected" else _SLOTS[k_i % 8]
        if g != "unprotected":
            k_i += 1
        ax.plot([r["ber"] for r in rr], [r["accuracy"] for r in rr], marker="o", ms=3, color=col,
                label="unprotected" if g == "unprotected" else f"{LABELS.get(g, g)} α={a:.1f}")
    ax.set_xscale("log"); ax.set_xlabel("Bit-error rate"); ax.set_ylabel("Held-out accuracy")
    ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_hypervolume(rep, out):
    plt = _setup()
    items = sorted(rep["hypervolume"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(3.5, 0.18 * len(items) + 0.6))
    cols = [_style(k)[0] if not k.startswith("matched:") else _MUTED for k, _ in items]
    ax.barh(range(len(items)), [v for _, v in items], color=cols, height=0.7)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([LABELS.get(k, k.replace("matched:", "rule @ matched cost: ")) for k, _ in items], fontsize=6)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=5.5, color=_INK)
    ax.set_xlabel("Frontier hypervolume (higher is better)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def make_all(run_dir: str) -> None:
    rep_path = os.path.join(run_dir, "report", "heldout_all.json")
    rep = json.load(open(rep_path))
    fd = os.path.join(run_dir, "report", "figures"); os.makedirs(fd, exist_ok=True)
    fig_frontier(rep, os.path.join(fd, "fig_heldout_frontier.pdf"))
    fig_accuracy_curve(run_dir, os.path.join(fd, "fig_accuracy_curve.pdf"))
    fig_selection_vs_queries(rep, run_dir, os.path.join(fd, "fig_selection_vs_queries.pdf"))
    if rep["ber_sweep"]:
        fig_ber(rep, os.path.join(fd, "fig_ber_sweep.pdf"))
    fig_hypervolume(rep, os.path.join(fd, "fig_hypervolume.pdf"))
    print(f"figures written to {fd}")
