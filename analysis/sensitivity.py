"""Decoder-sensitivity table: conservative count decoder with DUE zeroing (main
study) vs the real (72,64) Hsiao decoder and vs DUE reload.

    python scripts/sensitivity.py --runs <dir with codealloc/<model>/<fault>/seed*/results.json> --out .
Writes tables/tab_decoder.tex and data/sensitivity.json."""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np

NETS = [("resnet18", "ResNet-18"), ("mobilenetv2", "MobileNetV2")]
FAULTS = [("iid", "iid"), ("burst0.30", "$q$=.30"), ("burst0.60", "$q$=.60")]
VARIANTS = [("", "count, zero"), ("_hsiao", "Hsiao, zero"), ("_reload", "count, reload")]
COLS = [("uniform[none]", "-", None, "none"), ("uniform[secded]", "-", None, "SECDED"),
        ("uniform[secded_il4]", "-", None, "SECDED$_{\\times4}$"), ("uniform[dected]", "-", None, "DEC-TED"),
        ("rank", "codes", 1.0, "Ranking"), ("mckp_refine", "codes", 1.0, "KR codes"),
        ("mckp_refine", "codes+il", 1.0, "KR codes+il")]


def load(runs):
    D = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(os.path.join(runs, "**", "results.json"), recursive=True):
        d = json.load(open(p))
        fault = d["fault"].split(":")[0]
        if not d["fault"].endswith(":3e-3"):
            continue
        for r in d["records"]:
            D[(d["model"], fault)][(r["method"], r["menu"], r["budget_frac"])].append((d["seed"], 100 * r["acc"]))
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = {int(s) for s in a.seeds.split(",")}
    D = defaultdict(lambda: defaultdict(list))
    for r in a.runs:
        for k, v in load(r).items():
            for kk, vv in v.items():
                D[k][kk] += vv
    out, lines = {}, []
    lines.append("\\begin{tabular}{@{}llr" + "r" * (len(COLS) - 1) + "@{}}")
    lines.append("\\toprule")
    lines.append("Network & Fault & Decoder, DUE & " + " & ".join(c[3] for c in COLS[0:]) .replace("none & ", "none & ", 1) + " \\\\")
    lines[-1] = "Network & Fault & Decoder, DUE & " + " & ".join(c[3] for c in COLS) + " \\\\"
    lines[0] = "\\begin{tabular}{@{}lll" + "r" * len(COLS) + "@{}}"
    lines.append("\\midrule")
    for net, nl in NETS:
        for fi, (f, fl) in enumerate(FAULTS):
            for vi, (suf, vl) in enumerate(VARIANTS):
                cell = D.get((net, f + suf), {})
                vals = []
                for m, menu, fr, _ in COLS:
                    xs = [x for s, x in cell.get((m, menu, fr), []) if s in seeds]
                    vals.append(float(np.mean(xs)) if xs else None)
                out[f"{net}|{f}{suf}"] = dict(zip([c[3] for c in COLS], vals))
                name = nl if fi == 0 and vi == 0 else ""
                fname = fl if vi == 0 else ""
                lines.append(f"{name} & {fname} & {vl} & " + " & ".join("--" if v is None else f"{v:.1f}" for v in vals) + " \\\\")
            if fi < len(FAULTS) - 1:
                lines.append("\\addlinespace[2pt]")
        if net != NETS[-1][0]:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
    open(os.path.join(a.out, "tables", "tab_decoder.tex"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(a.out, "data", "sensitivity.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
