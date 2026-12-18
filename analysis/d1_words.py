import sys, json, math, numpy as np, torch
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eccmarl.faultmodels import get_fault_model, L_MAX, WORD_BITS, CHECK_BITS, word_outcomes
D = (sum(4**b for b in range(7)) + 128**2) / 8.0      # mean squared change of one flipped INT-8 bit
def word_stats(fm_name, ber, n_words=2_000_000, seed=1):
    fm = get_fault_model(fm_name)
    n_phys = n_words * L_MAX
    rng = np.random.default_rng(seed)
    m = int(rng.binomial(n_phys, ber / fm.mean_burst))
    lengths = rng.choice([b for b, _ in fm.burst_pmf], size=m, p=[p for _, p in fm.burst_pmf])
    starts = rng.integers(0, n_phys, m)
    pos = np.repeat(starts, lengths) + (np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths))
    pos = pos[pos < n_phys]
    pos, cnt = np.unique(pos, return_counts=True); pos = pos[cnt % 2 == 1]
    word, bit = pos // L_MAX, pos % L_MAX
    out = {}
    for lvl in ("none", "secded"):
        L = WORD_BITS + CHECK_BITS[lvl]
        w = word[bit < L]
        k = np.bincount(w, minlength=n_words)
        kt = torch.as_tensor(k)
        lands, due, mis = [x.numpy() for x in word_outcomes(lvl, kt)]
        # expected squared error per word in units of D, plus DUE probability
        data_flips_lands = np.bincount(w[(bit[bit < L] < WORD_BITS)], minlength=n_words)
        if lvl == "none":
            out["E_none_D"] = float(data_flips_lands.mean())          # flips per word on data bits
        else:
            out["P_DUE"] = float(due.mean())
            out["M_mis_D"] = float(((data_flips_lands + 1.0) * mis).mean())   # landed data flips + 1 extra
    return out
res = {}
for fm_name, ber in [("iid", 3e-3), ("burst0.15", 3e-3), ("burst0.30", 3e-3), ("burst0.45", 3e-3), ("burst0.60", 3e-3), ("burst0.30", 1e-3)]:
    s = word_stats(fm_name, ber)
    s["m_star"] = (s["E_none_D"] - s["M_mis_D"]) * D / (8 * s["P_DUE"])
    res[f"{fm_name}:{ber:g}"] = s
    print(fm_name, ber, {k: round(v, 5) for k, v in s.items()}, "rms* =", round(math.sqrt(max(s['m_star'], 0)), 1))
json.dump({"D": D, "settings": res}, open("d1_words.json", "w"), indent=1)
