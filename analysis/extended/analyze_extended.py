"""Turn the run outputs (results/extended/<tag>/extended/...) and the
main-study runs (refruns/a2runs, refruns/r50runs) into numbers and LaTeX tables.
    python analysis/extended/analyze_extended.py          (run from the repo root)
Writes results/extended/extended_numbers.json and tables/tab_*.tex."""
import json, glob, os, sys, zlib, math
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

RES = "results/extended"
TAB = "tables"
OUT = {}
MAIN = ["iid:3e-3", "burst0.30:3e-3", "burst0.60:3e-3"]
FN = {"iid:3e-3": "iid", "burst0.30:3e-3": "$q=0.30$", "burst0.60:3e-3": "$q=0.60$"}
NN = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2", "resnet50": "ResNet-50"}


def jl(p):
    return json.load(open(p)) if os.path.isfile(p) else None


def boot(D, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    D = np.atleast_2d(D)
    S, T = D.shape
    out = np.empty(B)
    for b in range(B):
        out[b] = D[np.ix_(rng.integers(0, S, S), rng.integers(0, T, T))].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def sd(key):
    return zlib.crc32(key.encode())


def load_main(root):
    best = {}
    for p in glob.glob(os.path.join(root, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        k = (d["model"], d["fault"], d["seed"])
        if k not in best or len(d["done"]) > len(best[k]["done"]):
            best[k] = d
    return best


A2 = load_main("refruns/a2runs")
A2.update(load_main("refruns/r50runs"))


def rec(d, method, menu=None, f=None):
    for r in d["records"]:
        if r["method"] == method and (menu is None or r["menu"] == menu) and \
                (f is None or (r["budget_frac"] is not None and abs(r["budget_frac"] - f) < 1e-9)):
            return r
    return None


def f2(x, nd=1):
    return f"{x:.{nd}f}".replace("-", "$-$")


# ---------------------------------------------------------------- A. solver ablation
def solver():
    rows = []
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc"), ("resnet50", "r50")):
        P = jl(f"{RES}/{tag}/extended/{net}/policies.json")
        if not P:
            continue
        g = defaultdict(list)
        for r in P:
            g[(r["fault"], r["menu"], r["beta"], r["method"])].append(r)
        for (fl, menu, beta, meth), v in g.items():
            D, E = [], []
            for r in sorted(v, key=lambda x: x["seed"]):
                d = A2.get((net, fl, r["seed"]))
                ex = rec(d, "mckp", menu, beta) if d else None
                if ex is None:
                    continue
                D.append(np.array(r["per_trial"]) * 100 - np.array(ex["per_trial"]) * 100)
                E.append(ex["acc"] * 100)
            if not D:
                continue
            D = np.array(D)
            lo, hi = boot(D, seed=sd(f"{net}{fl}{menu}{beta}{meth}"))
            rows.append({"net": net, "fault": fl, "menu": menu, "beta": beta, "method": meth,
                         "n": len(D), "acc": float(np.mean([x["acc"] for x in v]) * 100),
                         "exact": float(np.mean(E)), "delta": float(D.mean()), "ci": [lo, hi],
                         "same": int(sum(x["same_as_exact"] for x in v)),
                         "bits": float(np.mean([x["bits_frac"] for x in v]))})
    OUT["solver"] = rows
    # table: columns codes b=.5, codes b=1, codes+il b=1 ; rows net x fault ; cells exact / greedy / density
    idx = {(r["net"], r["fault"], r["menu"], r["beta"], r["method"]): r for r in rows}
    cols = [("codes", 0.5), ("codes", 1.0), ("codes+il", 1.0)]
    L = [r"\begin{tabular}{@{}llrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Codes, $\beta=0.5$} & \multicolumn{3}{c}{Codes, $\beta=1$} & \multicolumn{3}{c}{Codes+il, $\beta=1$} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Network & Faults & Exact & Greedy & Density & Exact & Greedy & Density & Exact & Greedy & Density \\", r"\midrule"]
    for net in ("resnet18", "mobilenetv2", "resnet50"):
        fls = MAIN if net != "resnet50" else ["iid:1e-3", "iid:3e-3", "beam28:1e-3", "beam28:3e-3"]
        first = True
        any_ = False
        for fl in fls:
            cells = []
            for menu, b in cols:
                e = idx.get((net, fl, menu, b, "greedy_mckp"))
                dd = idx.get((net, fl, menu, b, "density"))
                if not e or not dd:
                    cells += ["--"] * 3
                    continue
                def mark(r):
                    s = f2(r["acc"])
                    if r["ci"][0] > 0: s = r"\textbf{" + s + "}"
                    elif r["ci"][1] < 0: s = r"\underline{" + s + "}"
                    return s
                cells += [f2(e["exact"]), mark(e), mark(dd)]
            if all(c == "--" for c in cells):
                continue
            any_ = True
            fname = FN.get(fl, fl.replace("beam28", r"\textsc{beam28}").replace(":", ", $p=").replace("1e-3", r"10^{-3}$").replace("3e-3", r"3\times10^{-3}$").replace("iid", "iid"))
            L.append(f"{NN[net] if first else ''} & {fname} & " + " & ".join(cells) + r" \\")
            first = False
        if any_:
            L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(f"{TAB}/tab_solver.tex", "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- B. uniform codes, 100 draws
def uniform100():
    rows = []
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc"), ("mobilenetv2_s7", "mnv2-s7"), ("resnet50", "r50")):
        U = jl(f"{RES}/{tag}/extended/{net}/uniform100.json")
        if not U:
            continue
        for r in U:
            pt = np.array(r["per_trial"]) * 100
            rows.append({"net": net, "fault": r["fault"], "option": r["option"], "n": len(pt),
                         "acc": float(pt.mean()), "sd": float(pt.std(ddof=1)),
                         "se": float(pt.std(ddof=1) / math.sqrt(len(pt))), "bits": r["bits_frac"]})
    OUT["uniform100"] = rows


# ---------------------------------------------------------------- C. guard
def guard():
    rows = []
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc")):
        G = jl(f"{RES}/{tag}/extended/{net}/guard.json")
        if not G:
            continue
        for r in G:
            rows.append({k: r[k] for k in ("model", "fault", "seed", "menu", "beta", "method", "picked", "acc", "acc_policy")})
    OUT["guard"] = rows
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["fault"], r["menu"], r["beta"], r["method"])].append(r)
    OUT["guard_agg"] = [{"net": k[0], "fault": k[1], "menu": k[2], "beta": k[3], "method": k[4],
                         "n": len(v), "acc": float(np.mean([x["acc"] for x in v]) * 100),
                         "acc_policy": float(np.mean([x["acc_policy"] for x in v]) * 100),
                         "n_uniform": sum(x["picked"] != "policy" for x in v)} for k, v in agg.items()]


# ---------------------------------------------------------------- D. measured harm ratio
KAPPA = {"iid:3e-3": None}


def harm():
    T = {}
    for line in open("tables/tab_harm.tex"):
        pass
    res = {}
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc")):
        R = jl(f"{RES}/{tag}/extended/{net}/ratio_{net}.json")
        if not R:
            continue
        R = sorted(R, key=lambda r: int(r["key"]))
        res[net] = [{"layer": r["layer"], "ratio": r["ratio"], "g_zero": r["g_zero"], "g_flip": r["g_flip"],
                     "nz": r["nonzero_frac"], "rms": r["rms_int"],
                     "se_zero": float(np.std(r["acc_zero"], ddof=1) / math.sqrt(len(r["acc_zero"])) / r["k"]),
                     "se_flip": float(np.std(r["acc_flip"], ddof=1) / math.sqrt(len(r["acc_flip"])) / r["k"])}
                    for r in R]
    OUT["ratio"] = res


# ---------------------------------------------------------------- E. held-out additivity
def addheld():
    rows = []
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc")):
        A = jl(f"{RES}/{tag}/extended/{net}/addheld.json")
        if not A:
            continue
        g = defaultdict(list)
        for r in A:
            g[(r["fault"], r["menu"])].append(r)
        for (fl, menu), v in g.items():
            meas = np.array([x["acc_heldout"] for x in v]) * 100
            base = np.array([x["acc_none_heldout"] for x in v]) * 100
            pred = base + np.array([x["gain_pred_avg"] for x in v]) * 100
            rho = spearmanr(pred, meas).correlation
            r2 = 1 - np.sum((pred - meas) ** 2) / np.sum((meas - meas.mean()) ** 2)
            A_ = np.vstack([pred, np.ones_like(pred)]).T
            coef, *_ = np.linalg.lstsq(A_, meas, rcond=None)
            r2c = 1 - np.sum((A_ @ coef - meas) ** 2) / np.sum((meas - meas.mean()) ** 2)
            rows.append({"net": net, "fault": fl, "menu": menu, "n": len(v), "rho": float(rho),
                         "r2": float(r2), "r2_cal": float(r2c), "bias": float((pred - meas).mean())})
    OUT["addheld"] = rows


if __name__ == "__main__":
    solver(); uniform100(); guard(); harm(); addheld()
    json.dump(OUT, open("results/extended/extended_numbers.json", "w"), indent=1)
    print({k: len(v) for k, v in OUT.items()})


# ---------------------------------------------------------------- D2. harm condition with measured ratio
KAP = {"iid:3e-3": 1.25, "burst0.15:3e-3": 0.72, "burst0.30:3e-3": 0.50, "burst0.45:3e-3": 0.39,
       "burst0.60:3e-3": 0.32, "burst0.30:1e-3": 0.53}


def harm_test():
    out = []
    for net, R in OUT.get("ratio", {}).items():
        ratio = np.array([r["ratio"] for r in R], dtype=float)
        nz = np.array([r["nz"] for r in R])
        for fl, kap in KAP.items():
            Vs = []
            for s in range(5):
                d = A2.get((net, fl, s))
                if d:
                    vt = d["values"]["codes"]
                    j = vt["menu"].index("secded")
                    Vs.append([row[j] for row in vt["V"]])
            if not Vs:
                continue
            V = np.mean(Vs, axis=0) * 100
            m = np.abs(V) > 0.1
            meas_harm = V < 0
            pred_meas = ratio > kap
            pred_sat = nz > kap
            out.append({"net": net, "fault": fl, "kappa": kap, "n_layers": int(m.sum()),
                        "n_harm": int((meas_harm & m).sum()),
                        "agree_measured": float((pred_meas[m] == meas_harm[m]).mean()) if m.any() else None,
                        "agree_saturating": float((pred_sat[m] == meas_harm[m]).mean()) if m.any() else None,
                        "pred_harm_measured": int(pred_meas.sum()), "N": len(ratio)})
    OUT["harm_test"] = out
    for net, R in OUT.get("ratio", {}).items():
        r = np.array([x["ratio"] for x in R], dtype=float)
        OUT.setdefault("ratio_summary", {})[net] = {"median": float(np.nanmedian(r)), "min": float(np.nanmin(r)),
                                                     "max": float(np.nanmax(r)), "n": len(r)}


if __name__ == "__main__":
    harm_test()
    json.dump(OUT, open("results/extended/extended_numbers.json", "w"), indent=1)
    for x in OUT["harm_test"]: print(x)
    print(OUT.get("ratio_summary"))
    for x in OUT["addheld"]: print(x)


# ---------------------------------------------------------------- F/G/H. study runs (pass-through, BER sweep, seed 7)
def studies():
    g = defaultdict(list)
    for p in glob.glob(f"{RES}/*/extended/study/*/*/seed*/results.json"):
        d = json.load(open(p))
        net = p.split("/study/")[1].split("/")[0]
        g[(net, d["fault"])].append(d)
    rows = []
    for (net, fl), ds in sorted(g.items()):
        def agg(method, menu, f):
            v = [rec(d, method, menu, f) for d in ds]
            v = [x for x in v if x]
            if not v:
                return None
            a = np.array([x["acc"] for x in v]) * 100
            return {"acc": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a),
                    "bits": float(np.mean([x["bits_frac"] for x in v]))}
        row = {"net": net, "fault": fl, "seeds": sorted(d["seed"] for d in ds)}
        for o in ("none", "parity", "secded", "secded_il4", "dected", "dected_il4"):
            row["u_" + o] = agg(f"uniform[{o}]", None, None)
        for menu in ("codes", "codes+il"):
            for f in (0.25, 0.5, 1.0, 1.5, 2.0):
                for m in ("mckp", "mckp_refine", "mckp_refine_guard"):
                    x = agg(m, menu, f)
                    if x: row[f"{m}|{menu}|{f}"] = x
        for f in (0.5, 1.0):
            x = agg("rank", "codes", f)
            if x: row[f"rank|codes|{f}"] = x
        rows.append(row)
    OUT["studies"] = rows


if __name__ == "__main__":
    studies()
    json.dump(OUT, open("results/extended/extended_numbers.json", "w"), indent=1)
    for r in OUT["studies"]:
        def g_(k): x = r.get(k); return f"{x['acc']:.1f}" if x else "--"
        print(f"{r['net']:15s} {r['fault']:24s} n={len(r['seeds'])} none={g_('u_none')} par={g_('u_parity')} sec={g_('u_secded')} sec4={g_('u_secded_il4')} dec={g_('u_dected')} dec4={g_('u_dected_il4')} | "
              f"KRc.5={g_('mckp_refine_guard|codes|0.5')} KRc1={g_('mckp_refine_guard|codes|1.0')} KRi1={g_('mckp_refine_guard|codes+il|1.0')} rank1={g_('rank|codes|1.0')} mckpc1={g_('mckp|codes|1.0')}")


# ---------------------------------------------------------------- Table 9 with pass-through rows and guarded reload
def tab_decoder():
    S = {(r["net"], r["fault"]): r for r in OUT["studies"]}
    GA = {(r["net"], r["fault"], r["menu"], r["beta"], r["method"]): r for r in OUT.get("guard_agg", [])}
    old = open("tables/tab_decoder.tex").read().split("\n")
    out, net, fk = [], None, None
    FK = {"iid": "iid", "$q$=.30": "burst0.30", "$q$=.60": "burst0.60"}
    for L in old:
        if "pass-through" in L:
            continue
        if L.startswith("ResNet-18"): net = "resnet18"
        if L.startswith("MobileNetV2"): net = "mobilenetv2"
        c = [x.strip() for x in L.rstrip(" \\").split("&")]
        if len(c) == 10 and c[1] in FK: fk = FK[c[1]]
        if len(c) == 10 and c[2] == "count, reload":
            g = GA.get((net, f"{fk}_reload:3e-3", "codes+il", 1.0, "mckp_refine"))
            if g:
                c[9] = f"{g['acc']:.1f}" + (r"$^{\ast}$" if g["n_uniform"] else "")
            L = " & ".join(c) + r" \\"
            out.append(L)
            for dec, suf in (("count, pass-through", "_keep"), ("Hsiao, pass-through", "_hsiao_keep")):
                r = S.get((net, f"{fk}{suf}:3e-3"))
                def v(k):
                    x = r.get(k) if r else None
                    return f"{x['acc']:.1f}" if x else "--"
                out.append(" &  & " + dec + " & " + " & ".join([v("u_none"), v("u_secded"), v("u_secded_il4"), v("u_dected"),
                           v("rank|codes|1.0"), v("mckp_refine_guard|codes|1.0"), v("mckp_refine_guard|codes+il|1.0")]) + r" \\")
            continue
        out.append(L)
    open("tables/tab_decoder.tex", "w").write("\n".join(out))


if __name__ == "__main__":
    tab_decoder()
    print(open("tables/tab_decoder.tex").read())


# ---------------------------------------------------------------- bootstrap against guarded baselines + sweep
def boot_guarded():
    G = {}
    for net, tag in (("resnet18", "r18"), ("mobilenetv2", "mnv2-misc")):
        for r in jl(f"{RES}/{tag}/extended/{net}/guard.json") or []:
            if "reload" not in r["fault"]:
                G[(net, r["fault"], r["seed"], r["menu"], r["beta"], r["method"])] = r
    cols = [("codes", 0.5), ("codes", 1.0), ("codes+il", 1.0)]
    rows = []
    for net in ("resnet18", "mobilenetv2"):
        for fl in MAIN:
            for menu, f in cols:
                for m in ("rank", "greedy", "ga", "cem", "qmix", "vdn"):
                    X, Y = [], []
                    for s in range(5):
                        d = A2.get((net, fl, s))
                        if not d: continue
                        a = rec(d, "mckp_refine", menu, f); b = rec(d, m, menu, f)
                        if not a or not b: continue
                        g = G.get((net, fl, s, menu, f, m))
                        X.append(np.array(a["per_trial"]) * 100)
                        Y.append(np.array(g["per_trial"] if g else b["per_trial"]) * 100)
                    if not X: continue
                    D = np.array(X) - np.array(Y)
                    lo, hi = boot(D, seed=zlib.crc32(f"{net}|{fl}|{menu}|{f}|{m}".encode()))
                    v = "better" if lo > 0 else "worse" if hi < 0 else "tie"
                    rows.append({"net": net, "fault": fl, "menu": menu, "beta": f, "vs": m, "delta": float(D.mean()),
                                 "ci": [lo, hi], "verdict": v, "base_acc": float(np.mean(Y)),
                                 "seeds_better": int((D.mean(1) > 0).sum())})
    OUT["boot_guarded"] = rows
    summ = {}
    for fam, ms in (("rank", ["rank"]), ("greedy", ["greedy"]), ("GA", ["ga"]), ("CEM", ["cem"]), ("QMIX", ["qmix"]),
                    ("VDN", ["vdn"]), ("search4", ["ga", "cem", "qmix", "vdn"])):
        rr = [r for r in rows if r["vs"] in ms]
        summ[fam] = {k: sum(r["verdict"] == k for r in rr) for k in ("better", "tie", "worse")}
        summ[fam]["n"] = len(rr); summ[fam]["all_seeds"] = sum(r["seeds_better"] == 5 for r in rr)
    OUT["boot_guarded_summary"] = summ
    S = jl(f"{RES}/mnv2-misc/extended/mobilenetv2/sweep.json") or []
    g = defaultdict(list)
    for r in S:
        g[(r["method"], json.dumps(r["params"]))].append(r)
    OUT["sweep"] = [{"method": k[0], "params": json.loads(k[1]), "n": len(v),
                     "acc": float(np.mean([x["acc"] for x in v]) * 100),
                     "acc_guard": float(np.mean([x.get("acc_guard", x["acc"]) for x in v]) * 100),
                     "seeds": sorted(x["seed"] for x in v)} for k, v in g.items()]


if __name__ == "__main__":
    boot_guarded()
    json.dump(OUT, open("results/extended/extended_numbers.json", "w"), indent=1)
    print(OUT["boot_guarded_summary"])
    for x in OUT["sweep"]: print(x)
