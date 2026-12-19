"""Figure 3 (MAKE rev4): per-row colour scale so the SECDED row is readable.
Each row (option) is divided by its own max |V_i(o)| over layers; the row label
gives that scale in accuracy points."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = json.load(open("data/agg.json"))
out = sys.argv[1] if len(sys.argv) > 1 else "fig_values.pdf"
plt.rcParams.update({"font.size": 8})
NAME = {"none": "none", "parity": "parity", "secded": "SECDED", "dected": "DEC-TED",
        "secded_il2": "SECDED x2", "secded_il4": "SECDED x4", "dected_il4": "DEC-TED x4"}
fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9))
for ax, key, title in [(axs[0], "mobilenetv2|iid_3e-3", r"MobileNetV2, iid flips, $p=3\times10^{-3}$"),
                       (axs[1], "mobilenetv2|burst0.60_3e-3", r"MobileNetV2, bursts $q=0.60$, $p=3\times10^{-3}$")]:
    d = A["V"][key]; V = np.array(d["V"]).T          # options x layers
    menu = d["menu"]
    rows = [j for j, m in enumerate(menu) if m != "none"]
    V = V[rows]; labels = []
    Vn = np.zeros_like(V)
    for r in range(V.shape[0]):
        s = np.max(np.abs(V[r])) or 1.0
        Vn[r] = V[r] / s
        labels.append(f"{NAME.get(menu[rows[r]], menu[rows[r]])} (±{s:.1f})")
    im = ax.imshow(Vn, aspect="auto", cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_title(title, fontsize=7.5, loc="left")
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03); cb.ax.tick_params(labelsize=6)
    cb.set_label("$V_i(o)$ / row max", fontsize=6.5)
axs[1].set_xlabel("layer index $i$ (input to output)")
fig.tight_layout(); fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("ok", out)
