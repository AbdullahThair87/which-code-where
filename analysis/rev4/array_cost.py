"""Referee item 6: array cost of the allocations under physical layouts.
Costs are extra bits beyond the data bits, relative to the check bits of
SECDED everywhere (= the paper's beta scale).
  check   : check bits only (the paper's cost model)
  banked  : one bank per word width (64/65/72/79 bits); each bank's word count
            rounded up to G words (G = 4096 words, i.e. 32 KiB data per bank unit)
  row79   : one common row width = widest code used (79 bits if any DEC-TED)
    python paper2/rev4/array_cost.py refruns/a2runs out.json
"""
import json, sys, glob, os, math
from collections import defaultdict
import numpy as np

CB = {"none": 0, "parity": 1, "secded": 8, "dected": 15}
G = 4096


def base(o):
    return o.split("_il")[0]


def costs(nw, levels):
    words = [math.ceil(n / 8) for n in nw]
    secded = 8 * sum(words)
    chk = sum(w * CB[base(o)] for w, o in zip(words, levels))
    per = defaultdict(int)
    for w, o in zip(words, levels):
        per[64 + CB[base(o)]] += w
    banked = sum(math.ceil(c / G) * G * width for width, c in per.items()) - 64 * sum(words)
    wmax = max(per)
    row = wmax * sum(words) - 64 * sum(words)
    return chk / secded, banked / secded, row / secded, sorted(per)


def main(runs, out):
    best = {}
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        if any(s in d["fault"] for s in ("hsiao", "reload", "keep")):
            continue
        k = (d["model"], d["fault"], d["seed"])
        if k not in best or len(d["done"]) > len(best[k]["done"]):
            best[k] = d
    agg = defaultdict(list)
    for (m, f, s), d in best.items():
        for r in d["records"]:
            if r["method"] in ("mckp_refine", "rank") or r["method"].startswith("uniform["):
                key = (m, f, r["method"], r["menu"], r["budget_frac"])
                agg[key].append(costs(d["n_weights"], r["levels"])[:3])
    rows = []
    for (m, f, meth, menu, b), v in sorted(agg.items(), key=lambda t: str(t[0])):
        a = np.array(v)
        rows.append({"net": m, "fault": f, "method": meth, "menu": menu, "beta": b,
                     "check": float(a[:, 0].mean()), "banked": float(a[:, 1].mean()),
                     "row79": float(a[:, 2].mean()), "n": len(v)})
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        if r["fault"] in ("burst0.60:3e-3", "iid:3e-3") and (r["beta"] in (0.25, 0.5, 1.0) or r["method"].startswith("uniform")):
            print(f"{r['net']:12s} {r['fault']:15s} {r['method']:18s} {r['menu']:9s} {r['beta']!s:5s} "
                  f"check={r['check']:.3f} banked={r['banked']:.3f} row={r['row79']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
