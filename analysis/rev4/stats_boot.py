"""Referee item 4: two-way (seed x fault draw) cluster bootstrap CIs for the
paired differences of Table 5 (knapsack + refine vs every compared method),
plus the original Wilcoxon/Holm counts for reference and per-family counts.

    python paper2/rev4/stats_boot.py refruns/a2runs out.json
"""
import json, sys, glob, os, zlib
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

MAIN = ["iid:3e-3", "burst0.30:3e-3", "burst0.60:3e-3"]
COLS = [("codes", 0.5), ("codes", 1.0), ("codes+il", 1.0)]
VS = ["rank", "greedy", "ga", "cem", "qmix", "vdn"]


def load(runs):
    best = {}
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        if any(s in d["fault"] for s in ("hsiao", "reload", "keep")):
            continue
        k = (d["model"], d["fault"], d["seed"])
        if k not in best or len(d["done"]) > len(best[k]["done"]):
            best[k] = d
    R = defaultdict(list)
    for (m, f, s), d in sorted(best.items()):
        R[(m, f)].append(d)
    return R


def rec(d, method, menu, f):
    for r in d["records"]:
        if r["method"] == method and r["menu"] == menu and r["budget_frac"] is not None \
                and abs(r["budget_frac"] - f) < 1e-9:
            return r
    return None


def boot(D, B=10000, seed=0):
    """D: seeds x draws matrix of paired differences. Resample seeds and draws
    independently (two-way cluster bootstrap) and return the 95% percentile CI."""
    rng = np.random.default_rng(seed)
    S, T = D.shape
    out = np.empty(B)
    for b in range(B):
        si = rng.integers(0, S, S)
        ti = rng.integers(0, T, T)
        out[b] = D[np.ix_(si, ti)].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def holm(ps, alpha=0.05):
    idx = np.argsort(ps)
    m = len(ps)
    rej = np.zeros(m, bool)
    for k, i in enumerate(idx):
        if ps[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def main(runs, out):
    R = load(runs)
    rows = []
    for net in ("resnet18", "mobilenetv2"):
        for fl in MAIN:
            seeds = R.get((net, fl), [])
            for menu, f in COLS:
                for m in VS:
                    pairs = [(rec(d, "mckp_refine", menu, f), rec(d, m, menu, f)) for d in seeds]
                    pairs = [(a, b) for a, b in pairs if a and b]
                    if not pairs:
                        continue
                    X = np.array([a["per_trial"] for a, b in pairs]) * 100
                    Y = np.array([b["per_trial"] for a, b in pairs]) * 100
                    D = X - Y
                    lo, hi = boot(D, seed=zlib.crc32(f"{net}|{fl}|{menu}|{f}|{m}".encode()))
                    x, y = X.ravel(), Y.ravel()
                    p = float(wilcoxon(x, y).pvalue) if not np.allclose(x, y) else 1.0
                    seed_means = D.mean(1)
                    rows.append({"net": net, "fault": fl, "menu": menu, "beta": f, "vs": m,
                                 "n_seeds": len(pairs), "delta": float(D.mean()), "ci": [lo, hi],
                                 "p_wilcoxon": p, "seeds_better": int((seed_means > 0).sum()),
                                 "seeds_worse": int((seed_means < 0).sum())})
    ps = np.array([r["p_wilcoxon"] for r in rows])
    rej = holm(ps)
    for r, h in zip(rows, rej):
        r["holm_sig"] = bool(h)
        r["ci_verdict"] = "better" if r["ci"][0] > 0 else ("worse" if r["ci"][1] < 0 else "tie")
    fam = {"ranking": ["rank"], "greedy": ["greedy"], "GA": ["ga"], "CEM": ["cem"],
           "QMIX": ["qmix"], "VDN": ["vdn"], "GA/CEM/QMIX/VDN": ["ga", "cem", "qmix", "vdn"]}
    summ = {"n": len(rows)}
    for name, ms in fam.items():
        rr = [r for r in rows if r["vs"] in ms]
        summ[name] = {"n": len(rr),
                      "ci_better": sum(r["ci_verdict"] == "better" for r in rr),
                      "ci_tie": sum(r["ci_verdict"] == "tie" for r in rr),
                      "ci_worse": sum(r["ci_verdict"] == "worse" for r in rr),
                      "holm_better": sum(r["holm_sig"] and r["delta"] > 0 for r in rr),
                      "holm_worse": sum(r["holm_sig"] and r["delta"] < 0 for r in rr),
                      "all_seeds_better": sum(r["seeds_better"] == r["n_seeds"] for r in rr)}
    summ["all"] = {"ci_better": sum(r["ci_verdict"] == "better" for r in rows),
                   "ci_tie": sum(r["ci_verdict"] == "tie" for r in rows),
                   "ci_worse": sum(r["ci_verdict"] == "worse" for r in rows),
                   "holm_better": int(sum(r["holm_sig"] and r["delta"] > 0 for r in rows)),
                   "holm_worse": int(sum(r["holm_sig"] and r["delta"] < 0 for r in rows)),
                   "all_seeds_better": sum(r["seeds_better"] == r["n_seeds"] for r in rows)}
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
