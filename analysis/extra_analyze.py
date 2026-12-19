"""Summaries and LaTeX tables for the second-review runs (B1, B2, D3, A4, B7).

    python extra_analyze.py --extra <dir with extra/<model>/...> --runs <main-study results> --out out/
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, wilcoxon
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A

NETS = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2"}
MAIN = ["iid:3e-3", "burst0.30:3e-3", "burst0.60:3e-3"]
FL = {"iid:3e-3": "iid", "burst0.30:3e-3": "$q$=.30", "burst0.60:3e-3": "$q$=.60"}


def jl(p):
    return json.load(open(p)) if os.path.isfile(p) else []


def safeguard(extra, out, S):
    rows = []
    for net in NETS:
        sg = jl(os.path.join(extra, net, "safeguard.json"))
        if not sg:
            continue
        g = defaultdict(list)
        for x in sg:
            g[(x["fault"], x["menu"], x["beta"])].append(x)
        n_pick = sum(x["picked"] != "kr" for x in sg)
        S[f"safeguard|{net}"] = {"n": len(sg), "n_uniform_picked": n_pick,
                                 "picked": sorted({(x["fault"], x["menu"], x["beta"], x["seed"], x["picked"]) for x in sg if x["picked"] != "kr"})}
        for k, xs in sorted(g.items()):
            kr = 100 * np.mean([x["acc_kr"] for x in xs]); fin = 100 * np.mean([x["acc"] for x in xs])
            if abs(fin - kr) > 1e-9:
                rows.append((net, *k, round(kr, 2), round(fin, 2), sum(x["picked"] != "kr" for x in xs), len(xs)))
    S["safeguard_changed_cells"] = rows
    return rows


def ablation(extra, out, S):
    lines, res = [], {}
    for net in NETS:
        ab = jl(os.path.join(extra, net, "ablation.json"))
        g = defaultdict(list)
        for x in ab:
            g[(x["fault"], x["menu"], x["beta"], x["variant"])].append(x)
        for k, xs in g.items():
            res[(net, *k)] = (100 * np.mean([x["acc"] for x in xs]), np.mean([x["bits_frac"] for x in xs]), len(xs))
    S["ablation"] = {"|".join(map(str, k)): v for k, v in res.items()}
    # LaTeX: rows net/menu/variant, columns 3 main faults, beta = 1
    out_l = [r"\begin{tabular}{@{}lllrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{iid} & \multicolumn{2}{c}{$q=0.30$} & \multicolumn{2}{c}{$q=0.60$} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Network & Menu & Value model & acc. & bits & acc. & bits & acc. & bits \\", r"\midrule"]
    vname = {"weak": "weak only", "strong": "strong only", "avg": "two-context"}
    for net in NETS:
        first = True
        for menu in ("codes", "codes+il"):
            for var in ("weak", "strong", "avg"):
                cells = []
                for fl in MAIN:
                    v = res.get((net, fl, menu, 1.0, var))
                    cells += [f"{v[0]:.1f}", f"{v[1]:.2f}"] if v else ["--", "--"]
                best = []
                out_l.append(f"{NETS[net] if first else ''} & {menu if var == 'weak' else ''} & {vname[var]} & " + " & ".join(cells) + r" \\")
                first = False
            if menu == "codes":
                out_l.append(r"\addlinespace[2pt]")
        if net == "resnet18":
            out_l.append(r"\midrule")
    out_l += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_ablation.tex"), "w").write("\n".join(out_l) + "\n")
    return res


def additivity(extra, out, S):
    res = {}
    for net in NETS:
        ad = jl(os.path.join(extra, net, "additivity.json"))
        g = defaultdict(list)
        for x in ad:
            g[(x["fault"], x["menu"])].append(x)
        for k, xs in g.items():
            a = np.array([x["acc"] for x in xs]) * 100
            d = {}
            for var in ("avg", "weak", "strong"):
                p = np.array([x[f"pred_{var}"] for x in xs]) * 100
                ss = ((a - a.mean()) ** 2).sum()
                d[var] = {"r2": float(1 - ((a - p) ** 2).sum() / ss), "rho": float(spearmanr(a, p).correlation),
                          "bias": float((p - a).mean())}
            # best additive model of the measured accuracies is not identifiable from 60 points;
            # report the share of variance unexplained by the fixed surrogate and a linear recalibration
            p = np.array([x["pred_avg"] for x in xs]) * 100
            c = np.polyfit(p, a, 1); r = a - np.polyval(c, p)
            d["avg_recal_r2"] = float(1 - (r ** 2).sum() / ((a - a.mean()) ** 2).sum())
            d["n"] = len(xs)
            res[(net, *k)] = d
    S["additivity"] = {"|".join(k): v for k, v in res.items()}
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{two-context} & \multicolumn{2}{c}{weak only} & \multicolumn{2}{c}{strong only} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Network & Fault & $\rho$ & $R^2$ & $\rho$ & $R^2$ & $\rho$ & $R^2$ \\", r"\midrule"]
    for net in NETS:
        for i, fl in enumerate(MAIN):
            d = res.get((net, fl, "codes"))
            if not d:
                continue
            c = []
            for var in ("avg", "weak", "strong"):
                c += [f"{d[var]['rho']:.2f}", f"{d[var]['r2']:.2f}"]
            lines.append(f"{NETS[net] if i == 0 else ''} & {FL[fl]} & " + " & ".join(c) + r" \\")
        if net == "resnet18":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_additivity.tex"), "w").write("\n".join(lines) + "\n")
    return res


def search738(extra, runs, out, S):
    R = A.load(runs)
    files = glob.glob(os.path.join(extra, "*", "search", "**", "results.json"), recursive=True)
    new = defaultdict(dict)                  # (fault, menu, method) -> {seed: record}
    for p in files:
        d = json.load(open(p))
        for r in d["records"]:
            new[(d["fault"].replace(":", "_"), r["menu"], r["method"])][d["seed"]] = r
    rows = []
    for (fl, menu, m), nr in sorted(new.items()):
        seeds = sorted(nr)
        old = A.recs(R[("mobilenetv2", fl)], m, menu, 1.0)
        kr = A.recs(R[("mobilenetv2", fl)], "mckp_refine", menu, 1.0)
        s = [k for k in seeds if k in old and k in kr]
        if not s:
            continue
        a738 = 100 * np.mean([nr[k]["acc"] for k in s]); a300 = 100 * np.mean([old[k]["acc"] for k in s])
        akr = 100 * np.mean([kr[k]["acc"] for k in s])
        x = np.concatenate([kr[k]["per_trial"] for k in s]); y = np.concatenate([nr[k]["per_trial"] for k in s])
        p = float(wilcoxon(x, y).pvalue) if not np.allclose(x, y) else float("nan")
        rows.append({"fault": fl, "menu": menu, "method": m, "seeds": s, "acc300": a300, "acc738": a738,
                     "acc_kr": akr, "p_kr_vs_738": p, "bits738": float(np.mean([nr[k]["bits_frac"] for k in s]))})
    S["search738"] = rows
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{iid} & \multicolumn{2}{c}{$q=0.30$} & \multicolumn{2}{c}{$q=0.60$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Menu & Method & 300 & 738 & 300 & 738 & 300 & 738 \\", r"\midrule"]
    idx = {(r["fault"], r["menu"], r["method"]): r for r in rows}
    for menu in ("codes", "codes+il"):
        first = True
        for m in ("ga", "cem", "qmix", "vdn"):
            c = []
            for fl in ("iid_3e-3", "burst0.30_3e-3", "burst0.60_3e-3"):
                r = idx.get((fl, menu, m))
                c += [f"{r['acc300']:.1f}", f"{r['acc738']:.1f}"] if r else ["--", "--"]
            if any(x != "--" for x in c):
                lines.append(f"{menu if first else ''} & {m.upper()} & " + " & ".join(c) + r" \\")
                first = False
        krs = []
        for fl in ("iid_3e-3", "burst0.30_3e-3", "burst0.60_3e-3"):
            r = next((x for x in rows if x["fault"] == fl and x["menu"] == menu), None)
            krs += [r"\multicolumn{2}{c}{" + f"{r['acc_kr']:.1f}" + "}"] if r else [r"\multicolumn{2}{c}{--}"]
        if not first:
            lines.append(f" & Knapsack + refine & " + " & ".join(krs) + r" \\")
            if menu == "codes":
                lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_search738.tex"), "w").write("\n".join(lines) + "\n")
    return rows


def crosscheck(extra, S):
    cc = jl(os.path.join(extra, "mobilenetv2", "crosscheck.json"))
    S["crosscheck"] = [{k: x[k] for k in ("ckpt", "fault_model", "level", "clean", "a1img_acc", "heldout_acc")} for x in cc]
    return S["crosscheck"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {}
    for f, args in ((safeguard, (a.extra, a.out, S)), (ablation, (a.extra, a.out, S)), (additivity, (a.extra, a.out, S)),
                    (search738, (a.extra, a.runs, a.out, S)), (crosscheck, (a.extra, S))):
        try:
            f(*args)
        except Exception as e:
            print(f.__name__, "failed:", repr(e))
    json.dump(S, open(os.path.join(a.out, "extra_summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 2500 else str(v)[:2500]) for k, v in S.items()}, indent=1, default=str))
