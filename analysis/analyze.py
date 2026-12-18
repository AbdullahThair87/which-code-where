"""Aggregate runs/codealloc/<model>/<fault>/seed<k>/results.json into tables,
figures and LaTeX macros for the article-2 manuscript.

    python scripts/analyze.py --runs data/runs --out .
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

NETS = {"resnet18": "ResNet-18 / CIFAR-10", "mobilenetv2": "MobileNetV2 / CIFAR-100"}
MAIN = ["iid_3e-3", "burst0.30_3e-3", "burst0.60_3e-3"]
SWEEP_Q = [("iid_3e-3", 0.0), ("burst0.15_3e-3", 0.15), ("burst0.30_3e-3", 0.30),
           ("burst0.45_3e-3", 0.45), ("burst0.60_3e-3", 0.60)]
FLABEL = {"iid_3e-3": r"iid, $p{=}3{\times}10^{-3}$", "burst0.15_3e-3": r"$q{=}0.15$",
          "burst0.30_3e-3": r"$q{=}0.30$, $p{=}3{\times}10^{-3}$", "burst0.45_3e-3": r"$q{=}0.45$",
          "burst0.60_3e-3": r"$q{=}0.60$, $p{=}3{\times}10^{-3}$", "burst0.30_1e-3": r"$q{=}0.30$, $p{=}10^{-3}$"}
FLABEL_PLAIN = {"iid_3e-3": "iid, p=3e-3", "burst0.30_3e-3": "q=0.30, p=3e-3",
                "burst0.60_3e-3": "q=0.60, p=3e-3", "burst0.15_3e-3": "q=0.15, p=3e-3",
                "burst0.45_3e-3": "q=0.45, p=3e-3", "burst0.30_1e-3": "q=0.30, p=1e-3"}
METHOD_NAME = {"mckp": "Knapsack", "mckp_refine": "Knapsack + refine", "rank": "Ranking (SECDED)",
               "greedy": "Greedy", "ga": "GA", "cem": "CEM", "qmix": "QMIX", "vdn": "VDN"}
UNI_NAME = {"none": "None", "parity": "Parity", "secded": "SECDED", "secded_il4": r"SECDED$_{\times4}$",
            "dected": "DEC-TED", "dected_il4": r"DEC-TED$_{\times4}$"}
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "gray": "#555555"}


def load(runs):
    best = {}                      # (model, fault, seed) -> most complete copy
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        k = (d["model"], d["fault"].replace(":", "_"), d["seed"])
        if k not in best or len(d["done"]) > len(best[k]["done"]):
            best[k] = d
    R = defaultdict(list)          # (model, fault) -> list of seed dicts
    for (m, fl, _), d in sorted(best.items()):
        R[(m, fl)].append(d)
    return R


def recs(seeds, method, menu=None, frac=None):
    """{seed: record} for one (method, menu, budget)."""
    out = {}
    for d in seeds:
        for r in d["records"]:
            if r["method"] != method:
                continue
            if menu is not None and r["menu"] != menu:
                continue
            if frac is not None and (r["budget_frac"] is None or abs(r["budget_frac"] - frac) > 1e-9):
                continue
            out[d["seed"]] = r
    return out


def ms(rs, key="acc", scale=100.0):
    v = np.array([r[key] for r in rs.values()]) * scale
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))


def paired_p(a, b):
    """Wilcoxon signed-rank on (seed, fault draw) pairs; a, b: {seed: record}."""
    common = sorted(set(a) & set(b))
    x = np.concatenate([np.array(a[s]["per_trial"]) for s in common]) if common else np.array([])
    y = np.concatenate([np.array(b[s]["per_trial"]) for s in common]) if common else np.array([])
    if len(x) < 5 or np.allclose(x, y):
        return float("nan"), 0.0
    return float(wilcoxon(x, y).pvalue), float(100 * (x.mean() - y.mean()))


def fig_budget(R, out):
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    for r_, net in enumerate(NETS):
        for c_, fl in enumerate(MAIN):
            ax = axs[r_, c_]
            seeds = R.get((net, fl), [])
            if not seeds:
                ax.set_visible(False); continue
            ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
            for meth, menu, col, ls, lab in [("mckp_refine", "codes", C["blue"], "-", "Knapsack+refine, codes"),
                                             ("mckp_refine", "codes+il", C["orange"], "--", "Knapsack+refine, codes+il"),
                                             ("rank", "codes", C["aqua"], "-", "Ranking (SECDED on/off)")]:
                xs, ys, es = [], [], []
                for f in (0.25, 0.5, 1.0, 1.5, 2.0):
                    rs = recs(seeds, meth, menu, f)
                    if rs:
                        xs.append(f); m, s, _ = ms(rs); ys.append(m); es.append(s)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, color=col, ls=ls, lw=1.6, marker="o", ms=3.5,
                                capsize=2, label=lab)
            for o, mk in [("none", "o"), ("secded", "s"), ("secded_il4", "D"), ("dected", "^"), ("dected_il4", "v")]:
                rs = recs(seeds, f"uniform[{o}]")
                if rs:
                    bits = list(rs.values())[0]["bits_frac"]
                    ax.plot(bits, ms(rs)[0], mk, color=C["gray"], mfc="white", ms=5.5, mew=1.1,
                            label=f"Uniform {UNI_NAME[o]}".replace("$", "") if (r_, c_) == (0, 0) else None)
            ax.set_title(FLABEL[fl], fontsize=8, loc="left")
            if c_ == 0:
                ax.set_ylabel(f"{NETS[net].split(' /')[0]}\nheld-out acc. (%)", fontsize=8)
            if r_ == 1:
                ax.set_xlabel(r"check bits ($\times$ SECDED everywhere)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, [x.replace("_{\\times4}", "x4") for x in l], loc="lower center", ncol=4, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "figures", "fig_budget.pdf")); plt.close(fig)


def fig_sweep(R, out, frac=1.0):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, net in enumerate(NETS):
        ax = axs[k]
        ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
        series = [("mckp_refine", "codes", C["blue"], "-", "Knapsack+refine, codes"),
                  ("mckp_refine", "codes+il", C["orange"], "--", "Knapsack+refine, codes+il"),
                  ("rank", "codes", C["aqua"], "-", "Ranking"),
                  ("uniform[secded]", None, C["gray"], ":", "Uniform SECDED"),
                  ("uniform[dected]", None, C["yellow"], ":", "Uniform DEC-TED (1.875x)")]
        for meth, menu, col, ls, lab in series:
            xs, ys, es = [], [], []
            for fl, q in SWEEP_Q:
                seeds = R.get((net, fl), [])
                rs = recs(seeds, meth, menu, None if menu is None else frac)
                if rs:
                    m, s, _ = ms(rs); xs.append(q); ys.append(m); es.append(s)
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=col, ls=ls, lw=1.6, marker="o", ms=3.5, capsize=2, label=lab)
        ax.set_title(NETS[net] + r", $p{=}3{\times}10^{-3}$, $\beta{=}1$", fontsize=8, loc="left")
        ax.set_xlabel("burst share $q$", fontsize=8)
        if k == 0:
            ax.set_ylabel("held-out acc. (%)", fontsize=8)
        ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "figures", "fig_sweep.pdf")); plt.close(fig)


def fig_values(R, out, net="mobilenetv2", fl="burst0.60_3e-3"):
    seeds = R.get((net, fl), [])
    if not seeds or "codes+il" not in seeds[0]["values"]:
        return
    menu = seeds[0]["values"]["codes+il"]["menu"]
    V = np.mean([np.array(d["values"]["codes+il"]["V"]) for d in seeds if "codes+il" in d["values"]], 0) * 100
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    lim = np.abs(V).max()
    im = ax.imshow(V.T, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(menu)))
    ax.set_yticklabels([m.replace("_il", " x") for m in menu], fontsize=6.5)
    ax.set_xlabel("layer index (input to output)", fontsize=8)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.ax.tick_params(labelsize=6.5)
    cb.set_label(r"$V_i(o)$ (acc. points)", fontsize=7)
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig_values.pdf")); plt.close(fig)


def fig_alloc(R, out, frac=1.0):
    menu = ["none", "parity", "secded", "secded_il2", "secded_il4", "dected", "dected_il4"]
    cols = ["#f2f2f2", "#cde2fb", "#86b6ef", "#fbd2be", "#eb6834", "#2a78d6", "#8a2c09"]
    from matplotlib.colors import ListedColormap
    rows, labels = [], []
    for net in NETS:
        for fl in MAIN:
            seeds = R.get((net, fl), [])
            rs = recs(seeds, "mckp_refine", "codes+il", frac)
            if 0 in rs:
                rows.append([menu.index(o) for o in rs[0]["levels"]])
                labels.append(f"{net.replace('mobilenetv2', 'MNV2').replace('resnet18', 'R18')}, {FLABEL_PLAIN[fl]}")
    if not rows:
        return
    L = max(len(r) for r in rows)
    M = np.full((len(rows), L), np.nan)
    for i, r in enumerate(rows):
        M[i, :len(r)] = r
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.imshow(M, aspect="auto", cmap=ListedColormap(cols), vmin=-0.5, vmax=6.5, interpolation="nearest")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("layer index", fontsize=8); ax.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for c in cols], [m.replace("_il", " x") for m in menu], ncol=7, fontsize=6,
              loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig_alloc.pdf")); plt.close(fig)


def fig_trace(R, out, frac=1.0, menu="codes"):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for k, net in enumerate(NETS):
        ax = axs[k]; seeds = R.get((net, "burst0.30_3e-3"), [])
        for meth, col in [("greedy", C["yellow"]), ("ga", C["magenta"]), ("cem", C["green"]),
                          ("qmix", C["orange"]), ("vdn", C["aqua"])]:
            rs = recs(seeds, meth, menu, frac)
            tr = [np.array(r["trace"]) * 100 for r in rs.values() if r.get("trace")]
            if not tr:
                continue
            L = min(len(t) for t in tr)
            m = np.mean([t[:L] for t in tr], 0)
            ax.plot(np.arange(L) * 5, m, color=col, lw=1.5, label=METHOD_NAME[meth])
        rs = recs(seeds, "mckp_refine", menu, frac)
        if rs:
            ax.axhline(ms(rs)[0], color=C["blue"], lw=1.5, ls="--", label="Knapsack+refine (held-out)")
        ax.set_title(NETS[net] + r", $q{=}0.30$, $\beta{=}1$", fontsize=8, loc="left")
        ax.set_xlabel("search queries", fontsize=8)
        if k == 0:
            ax.set_ylabel("best search-split acc. (%)", fontsize=8)
        ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "figures", "fig_trace.pdf")); plt.close(fig)


def fmt(m, s):
    return f"{m:.2f}\\,$\\pm$\\,{s:.2f}"


def table_main(R, out, summary):
    methods = ["mckp", "mckp_refine", "rank", "greedy", "ga", "cem", "qmix", "vdn"]
    cols = [(fl, "codes", 0.5) for fl in MAIN] + [(fl, "codes", 1.0) for fl in MAIN] + \
           [(fl, "codes+il", 1.0) for fl in MAIN]
    lines = []
    for net in NETS:
        lines.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{NETS[net]}}}}} \\\\")
        best = {}
        for col in cols:
            vals = [ms(recs(R.get((net, col[0]), []), m, col[1], col[2]))[0]
                    for m in methods if recs(R.get((net, col[0]), []), m, col[1], col[2])]
            best[col] = max(vals) if vals else None
        for m in methods:
            if m == "rank":
                cells = []
            row = [METHOD_NAME[m]]
            for col in cols:
                rs = recs(R.get((net, col[0]), []), m, col[1], col[2])
                if not rs:
                    row.append("--"); continue
                mu, sd, n = ms(rs)
                cell = f"{mu:.1f}"
                if best[col] is not None and abs(mu - best[col]) < 1e-9:
                    cell = f"\\textbf{{{cell}}}"
                row.append(cell)
                summary.setdefault(net, {}).setdefault(f"{col[0]}|{col[1]}|{col[2]}", {})[m] = \
                    {"mean": mu, "std": sd, "n": n, "bits": float(np.mean([r["bits_frac"] for r in rs.values()]))}
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    head = ("\\begin{tabular}{@{}l" + "c" * 9 + "@{}}\n\\toprule\n"
            " & \\multicolumn{3}{c}{codes, $\\beta=0.5$} & \\multicolumn{3}{c}{codes, $\\beta=1$} & "
            "\\multicolumn{3}{c}{codes+il, $\\beta=1$} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n"
            "Method & iid & $q$=.3 & $q$=.6 & iid & $q$=.3 & $q$=.6 & iid & $q$=.3 & $q$=.6 \\\\\n\\midrule\n")
    open(os.path.join(out, "tables", "tab_main.tex"), "w").write(head + "\n".join(lines) + "\n\\end{tabular}\n")


def table_uniform(R, out, summary):
    lines = []
    for net in NETS:
        row = [NETS[net].split(" /")[0]]
        for fl in MAIN:
            for o in ("none", "secded", "secded_il4", "dected", "dected_il4"):
                rs = recs(R.get((net, fl), []), f"uniform[{o}]")
                if rs:
                    mu = ms(rs)[0]
                    summary.setdefault(net, {}).setdefault(f"uniform|{fl}", {})[o] = mu
                    row.append(f"{mu:.1f}")
                else:
                    row.append("--")
        lines.append(" & ".join(row) + " \\\\")
    open(os.path.join(out, "tables", "tab_uniform.tex"), "w").write("\n".join(lines) + "\n")


def stats(R, out, summary):
    """Paired tests: knapsack+refine vs every other method, same column."""
    rows = []
    for net in NETS:
        for fl in MAIN:
            for menu, f in (("codes", 0.5), ("codes", 1.0), ("codes+il", 1.0)):
                a = recs(R.get((net, fl), []), "mckp_refine", menu, f)
                for m in ("rank", "greedy", "ga", "cem", "qmix", "vdn"):
                    b = recs(R.get((net, fl), []), m, menu, f)
                    if a and b:
                        p, d = paired_p(a, b)
                        rows.append({"net": net, "fault": fl, "menu": menu, "beta": f, "vs": m, "delta": d, "p": p})
                bu = recs(R.get((net, fl), []), "uniform[secded]")
                if a and bu and menu == "codes" and f == 1.0:
                    p, d = paired_p(a, bu)
                    rows.append({"net": net, "fault": fl, "menu": menu, "beta": f, "vs": "uniform[secded]", "delta": d, "p": p})
    summary["tests"] = rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    R = load(a.runs)
    print({k: sorted(d["seed"] for d in v) for k, v in R.items()})
    summary = {}
    fig_budget(R, a.out); fig_sweep(R, a.out); fig_values(R, a.out); fig_alloc(R, a.out); fig_trace(R, a.out)
    table_main(R, a.out, summary); table_uniform(R, a.out, summary); stats(R, a.out, summary)
    # value-table facts and sweep numbers
    vf = {}
    for (net, fl), seeds in R.items():
        Vs = [np.array(d["values"]["codes+il"]["V"]) for d in seeds if "codes+il" in d.get("values", {})]
        if not Vs:
            continue
        menu = seeds[0]["values"]["codes+il"]["menu"]
        V = np.mean(Vs, 0)
        j = menu.index("secded")
        vf[f"{net}|{fl}"] = {"frac_secded_negative": float((V[:, j] < 0).mean()),
                             "best_option_counts": {o: int((V.argmax(1) == k).sum()) for k, o in enumerate(menu)},
                             "table_probes": int(2 + 2 * V.shape[0] * (len(menu) - 1))}
        for meth, menu_n in (("mckp_refine", "codes"), ("mckp_refine", "codes+il"), ("rank", "codes")):
            for fr in (0.25, 0.5, 1.0, 1.5, 2.0):
                rs = recs(seeds, meth, menu_n, fr)
                if rs:
                    m, s, n = ms(rs)
                    vf[f"{net}|{fl}"][f"{meth}|{menu_n}|{fr}"] = [round(m, 2), round(s, 2), n,
                        round(float(np.mean([r["bits_frac"] for r in rs.values()])), 3)]
        for o in ("none", "parity", "secded", "secded_il4", "dected", "dected_il4"):
            rs = recs(seeds, f"uniform[{o}]")
            if rs:
                vf[f"{net}|{fl}"][f"uniform[{o}]"] = round(ms(rs)[0], 2)
    summary["settings"] = vf
    json.dump(summary, open(os.path.join(a.out, "data", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
