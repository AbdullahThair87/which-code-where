"""Render figures, tables and LaTeX macros from data/agg.json (the per-cell
means/stds produced by analyze.py over all seeds)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

A = json.load(open("data/agg.json"))
CELLS = A["cells"]
NETS = {"resnet18": "ResNet-18 / CIFAR-10", "mobilenetv2": "MobileNetV2 / CIFAR-100"}
SHORT = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2"}
MAIN = ["iid_3e-3", "burst0.30_3e-3", "burst0.60_3e-3"]
SWEEP = [("iid_3e-3", 0.0), ("burst0.15_3e-3", 0.15), ("burst0.30_3e-3", 0.30),
         ("burst0.45_3e-3", 0.45), ("burst0.60_3e-3", 0.60)]
TITLE = {"iid_3e-3": r"iid flips, $p=3\times10^{-3}$", "burst0.30_3e-3": r"bursts $q=0.30$, $p=3\times10^{-3}$",
         "burst0.60_3e-3": r"bursts $q=0.60$, $p=3\times10^{-3}$"}
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "gray": "#555555"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444"})


def get(net, fl, m, menu="-", fr=None):
    return CELLS.get(f"{net}|{fl}|{m}|{menu}|{fr}")


def fig_budget():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.7))
    for r_, net in enumerate(NETS):
        for c_, fl in enumerate(MAIN):
            ax = axs[r_, c_]
            ax.grid(axis="y", color="#e8e8e8", lw=.6); ax.set_axisbelow(True)
            for m, menu, col, ls, lab in [("rank", "codes", C["aqua"], "-", "Ranking (SECDED on/off)"),
                                          ("mckp_refine", "codes", C["blue"], "-", "Knapsack+refine, codes"),
                                          ("mckp_refine", "codes+il", C["orange"], "--", "Knapsack+refine, codes+il")]:
                pts = [get(net, fl, m, menu, f) for f in (0.25, 0.5, 1.0, 1.5, 2.0)]
                pts = [p for p in pts if p]
                ax.errorbar([p[3] for p in pts], [p[0] for p in pts], yerr=[p[1] for p in pts], color=col, ls=ls,
                            lw=1.5, marker="o", ms=3.2, capsize=1.5, label=lab, mec="white", mew=.6)
            for o, mk, lab in [("none", "o", "Uniform none"), ("secded", "s", "Uniform SECDED"),
                               ("secded_il4", "D", "Uniform SECDED x4"), ("dected", "^", "Uniform DEC-TED"),
                               ("dected_il4", "v", "Uniform DEC-TED x4")]:
                p = get(net, fl, f"uniform[{o}]", "-", None)
                if p:
                    ax.plot(p[3], p[0], mk, color=C["gray"], mfc="white", ms=5, mew=1.1, label=lab)
            ax.set_title(TITLE[fl], fontsize=7.5, loc="left")
            if c_ == 0:
                ax.set_ylabel(f"{SHORT[net]}\nheld-out accuracy (%)")
            ax.set_xlim(-0.08, 2.0)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, frameon=False)
    fig.supxlabel(r"check bits spent ($\times$ SECDED on every layer)", fontsize=8, y=0.1)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig("figures/fig_budget.pdf"); plt.close(fig)


def fig_sweep():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, net in enumerate(NETS):
        ax = axs[k]
        ax.grid(axis="y", color="#e8e8e8", lw=.6); ax.set_axisbelow(True)
        for m, menu, fr, col, ls, lab in [
                ("mckp_refine", "codes", 1.0, C["blue"], "-", r"Knapsack+refine, codes ($\beta$=1)"),
                ("mckp_refine", "codes+il", 1.0, C["orange"], "--", r"Knapsack+refine, codes+il ($\beta$=1)"),
                ("rank", "codes", 1.0, C["aqua"], "-", r"Ranking ($\beta$=1)"),
                ("uniform[secded]", "-", None, C["gray"], ":", "Uniform SECDED (1.0)"),
                ("uniform[dected]", "-", None, C["yellow"], ":", "Uniform DEC-TED (1.875)"),
                ("uniform[dected_il4]", "-", None, C["magenta"], ":", "Uniform DEC-TED x4 (1.875)")]:
            xs, ys, es = [], [], []
            for fl, q in SWEEP:
                p = get(net, fl, m, menu, fr)
                if p:
                    xs.append(q); ys.append(p[0]); es.append(p[1])
            ax.errorbar(xs, ys, yerr=es, color=col, ls=ls, lw=1.5, marker="o", ms=3.2, capsize=1.5, label=lab,
                        mec="white", mew=.6)
        ax.set_title(NETS[net] + r", $p=3\times10^{-3}$", fontsize=7.5, loc="left")
        ax.set_xlabel("burst share $q$")
        if k == 0:
            ax.set_ylabel("held-out accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig("figures/fig_sweep.pdf"); plt.close(fig)


def fig_values():
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.6))
    for ax, key, title in [(axs[0], "mobilenetv2|iid_3e-3", r"MobileNetV2, iid flips, $p=3\times10^{-3}$"),
                           (axs[1], "mobilenetv2|burst0.60_3e-3", r"MobileNetV2, bursts $q=0.60$, $p=3\times10^{-3}$")]:
        d = A["V"][key]
        V = np.array(d["V"])
        lim = np.percentile(np.abs(V), 98)
        im = ax.imshow(V.T, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_yticks(range(len(d["menu"])))
        ax.set_yticklabels([m.replace("_il", " x").replace("secded", "SECDED").replace("dected", "DEC-TED")
                            .replace("parity", "parity").replace("none", "none") for m in d["menu"]], fontsize=6.3)
        ax.set_title(title, fontsize=7.5, loc="left")
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03); cb.ax.tick_params(labelsize=6)
        cb.set_label(r"$V_i(o)$ (points)", fontsize=6.5)
        ax.spines[["top", "right"]].set_visible(True)
    axs[1].set_xlabel("layer index $i$ (input to output)")
    fig.tight_layout()
    fig.savefig("figures/fig_values.pdf"); plt.close(fig)


def fig_alloc():
    menu = ["none", "parity", "secded", "secded_il2", "secded_il4", "dected", "dected_il4"]
    names = ["none", "parity", "SECDED", "SECDED x2", "SECDED x4", "DEC-TED", "DEC-TED x4"]
    cols = ["#f0f0f0", "#b7d3f6", "#2a78d6", "#fbd2be", "#eb6834", "#104281", "#8a2c09"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [21, 53]})
    for ax, net in zip(axs, ("resnet18", "mobilenetv2")):
        rows, labels = [], []
        for n_, fl, mn, lv in A["alloc"]:
            if n_ != net:
                continue
            rows.append([menu.index(o) for o in lv])
            labels.append(f"{'iid' if fl.startswith('iid') else 'q=' + fl[5:9]}, {mn}")
        ax.imshow(np.array(rows), aspect="auto", cmap=ListedColormap(cols), vmin=-0.5, vmax=6.5,
                  interpolation="nearest")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.3)
        ax.set_xlabel("layer index", fontsize=7); ax.set_title(SHORT[net] + r", $\beta=1$, seed 0", fontsize=7.5, loc="left")
        ax.spines[["top", "right"]].set_visible(True)
        if net == "mobilenetv2":
            ax.set_yticklabels([])
    fig.legend([Patch(color=c, ec="#999") for c in cols], names, ncol=7, fontsize=6.5, loc="lower center",
               frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("figures/fig_alloc.pdf"); plt.close(fig)


def fig_trace():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, net in zip(axs, NETS):
        ax.grid(axis="y", color="#e8e8e8", lw=.6); ax.set_axisbelow(True)
        for m, col, lab in [("greedy", C["yellow"], "Greedy"), ("ga", C["magenta"], "GA"), ("cem", C["green"], "CEM"),
                            ("qmix", C["orange"], "QMIX"), ("vdn", C["aqua"], "VDN")]:
            t = A["trace"].get(f"{net}|{m}")
            if t:
                ax.plot(np.arange(len(t)) * 5, t, color=col, lw=1.5, label=lab)
        ax.set_title(NETS[net] + r", $q=0.30$, codes, $\beta=1$", fontsize=7.5, loc="left")
        ax.set_xlabel("search-split evaluations")
        if net == "resnet18":
            ax.set_ylabel("best feasible search acc. (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("figures/fig_trace.pdf"); plt.close(fig)


METH = [("mckp", "Knapsack"), ("mckp_refine", "Knapsack + refine"), ("rank", "Ranking"), ("greedy", "Greedy"),
        ("ga", "GA"), ("cem", "CEM"), ("qmix", "QMIX"), ("vdn", "VDN")]


def table_main():
    cols = [(fl, "codes", 0.5) for fl in MAIN] + [(fl, "codes", 1.0) for fl in MAIN] + [(fl, "codes+il", 1.0) for fl in MAIN]
    out = ["\\begin{tabular}{@{}l" + "r" * 9 + "@{}}", "\\toprule",
           " & \\multicolumn{3}{c}{codes, $\\beta=0.5$} & \\multicolumn{3}{c}{codes, $\\beta=1$} & \\multicolumn{3}{c}{codes+il, $\\beta=1$} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
           "Method & iid & $q$=.3 & $q$=.6 & iid & $q$=.3 & $q$=.6 & iid & $q$=.3 & $q$=.6 \\\\", "\\midrule"]
    for net in NETS:
        out.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{NETS[net]}}}}} \\\\")
        best = {}
        for col in cols:
            vals = [get(net, col[0], m, col[1], col[2]) for m, _ in METH]
            best[col] = max(v[0] for v in vals if v)
        for m, name in METH:
            row = [name]
            for col in cols:
                p = get(net, col[0], m, col[1], col[2])
                if not p:
                    row.append("--"); continue
                s = f"{p[0]:.1f}"
                if abs(p[0] - best[col]) < 1e-9:
                    s = f"\\textbf{{{s}}}"
                row.append(s)
            out.append(" & ".join(row) + " \\\\")
        out.append("\\addlinespace[2pt]\\multicolumn{10}{@{}l}{\\footnotesize\\itshape uniform codes (own cost)} \\\\")
        for o, name, cost in [("secded", "SECDED", "1.0"), ("dected_il4", "DEC-TED$_{\\times4}$", "1.875")]:
            row = [f"{name} ({cost})"]
            for col in cols:
                p = get(net, col[0], f"uniform[{o}]", "-", None)
                row.append(f"{p[0]:.1f}")
            out.append(" & ".join(row) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out.append("\\end{tabular}")
    open("tables/tab_main.tex", "w").write("\n".join(out) + "\n")


def table_uniform():
    out = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
           "Network & Fault & none & parity & SECDED & SECDED$_{\\times4}$ & DEC-TED & DEC-TED$_{\\times4}$ \\\\",
           " & check bits & 0 & 0.125 & 1 & 1 & 1.875 & 1.875 \\\\", "\\midrule"]
    for net in NETS:
        for fl in ["iid_3e-3", "burst0.15_3e-3", "burst0.30_3e-3", "burst0.45_3e-3", "burst0.60_3e-3", "burst0.30_1e-3"]:
            lab = {"iid_3e-3": "iid", "burst0.30_1e-3": "$q$=.30, $p$=1e-3"}.get(fl, f"$q$={fl[5:9].lstrip('0')}")
            row = [SHORT[net] if fl == "iid_3e-3" else "", lab]
            for o in ("none", "parity", "secded", "secded_il4", "dected", "dected_il4"):
                p = get(net, fl, f"uniform[{o}]", "-", None)
                row.append(f"{p[0]:.1f}")
            out.append(" & ".join(row) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out.append("\\end{tabular}")
    open("tables/tab_uniform.tex", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
    fig_budget(); fig_sweep(); fig_values(); fig_alloc(); fig_trace(); table_main(); table_uniform()
    print("ok")
