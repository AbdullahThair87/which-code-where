"""
hwcost.py — gate-level cost of the encoders and decoders in the code menu.

Builds explicit, fully parallel (single-cycle) gate netlists for

  parity   (65,64)   even parity
  secded   (72,64)   Hsiao odd-weight-column code (the columns of faultmodels.HSIAO_COLS)
  dected   (79,64)   shortened binary BCH, GF(2^7), p(x) = x^7 + x^3 + 1,
                     columns [alpha^i ; alpha^{3i} ; 1]  (designed distance 6)

with 2-input XOR / AND / OR gates and free inverters, checks each decoder
exhaustively against every single- and double-bit error (and a large sample
of triple errors), and reports gate counts, an area estimate in um^2 from the
Nangate FreePDK45 X1 cell areas, and the logic depth in gate levels.

The double-error-correcting decoder follows the parallel error-locator scheme
of Naseer and Draper (ICECS 2008): with syndromes S1, S3 and overall parity
P, data bit i is in error iff

    sigma(alpha^i) = alpha^{2i} S1 + alpha^i S1^2 + (S1^3 + S3) = 0

(for one error, and for two errors when P = 0); S1^2 is linear over GF(2),
S1^3 needs one GF(2^7) multiplier shared by all bits, and every per-bit term
is a constant (linear) map, i.e. a small XOR network.

The numbers are a pre-synthesis model, not a layout: they rank the codes and
give the ratios the knapsack needs. Run

    python -m eccmarl.hwcost --out runs/hwcost
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .faultmodels import HSIAO_COLS

# Nangate FreePDK45 open cell library, X1 drive strength, area in um^2.
CELL_AREA = {"XOR": 1.596, "AND": 1.064, "OR": 1.064, "NOT": 0.532}

M = 7
POLY = 0b10001001          # x^7 + x^3 + 1 (primitive)


# ---------------------------------------------------------------------------
# A tiny netlist with depth tracking
# ---------------------------------------------------------------------------
@dataclass
class Net:
    n_inputs: int
    gates: List[Tuple[str, int, int]] = field(default_factory=list)
    depth: List[int] = field(default_factory=list)
    n_not: int = 0

    def __post_init__(self):
        self.depth = [0] * self.n_inputs
        self._const = {}

    def _new(self, op, a, b):
        self.gates.append((op, a, b))
        self.depth.append(max(self.depth[a], self.depth[b]) + 1)
        return len(self.depth) - 1

    def g(self, op, a, b):
        return self._new(op, a, b)

    def NOT(self, a):
        self.gates.append(("NOT", a, -1))
        self.depth.append(self.depth[a])      # inverters folded into the next cell
        self.n_not += 1
        return len(self.depth) - 1

    def tree(self, op: str, xs: List[int]) -> int:
        """Balanced tree; shallow signals are combined first (Huffman on depth)."""
        xs = sorted(xs, key=lambda s: self.depth[s])
        assert xs, "empty tree"
        while len(xs) > 1:
            a, b = xs.pop(0), xs.pop(0)
            y = self.g(op, a, b)
            # keep sorted by depth
            d = self.depth[y]
            k = 0
            while k < len(xs) and self.depth[xs[k]] <= d:
                k += 1
            xs.insert(k, y)
        return xs[0]

    def eval(self, x: np.ndarray) -> np.ndarray:
        """x: [batch, n_inputs] uint8 -> values of every signal [batch, n_signals]."""
        v = [x[:, i].astype(np.uint8) for i in range(self.n_inputs)]
        for op, a, b in self.gates:
            if op == "XOR":
                v.append(v[a] ^ v[b])
            elif op == "AND":
                v.append(v[a] & v[b])
            elif op == "OR":
                v.append(v[a] | v[b])
            else:
                v.append(1 - v[a])
        return v

    def stats(self, outs: List[int]) -> Dict:
        cnt = {"XOR": 0, "AND": 0, "OR": 0}
        for op, _, _ in self.gates:
            if op in cnt:
                cnt[op] += 1
        area = sum(CELL_AREA[k] * v for k, v in cnt.items()) + CELL_AREA["NOT"] * self.n_not
        return {"gates": cnt, "inverters": self.n_not,
                "two_input_gates": int(sum(cnt.values())),
                "area_um2": round(area, 1), "depth": int(max(self.depth[o] for o in outs))}


# ---------------------------------------------------------------------------
# GF(2^7)
# ---------------------------------------------------------------------------
def gf_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & (1 << M):
            a ^= POLY
    return r


def gf_pow(a: int, e: int) -> int:
    r = 1
    for _ in range(e % 127):
        r = gf_mul(r, a)
    return r


ALPHA = 0b10


def const_mul_matrix(c: int) -> List[List[int]]:
    """Rows r: which input bits of x feed output bit r of c*x."""
    cols = [gf_mul(c, 1 << j) for j in range(M)]
    return [[j for j in range(M) if (cols[j] >> r) & 1] for r in range(M)]


# ---------------------------------------------------------------------------
# Codes as parity-check matrices (columns as ints), data bits first
# ---------------------------------------------------------------------------
def systematic(cols: List[int], r: int, n: int, k: int) -> List[List[int]]:
    """For an H whose last r columns are the identity, check bit j is the XOR of
    the data bits whose column has bit j set."""
    for j in range(r):
        assert cols[k + j] == 1 << j
    return [[i for i in range(k) if (cols[i] >> j) & 1] for j in range(r)]


def bch_columns() -> Tuple[List[int], List[int]]:
    """(79,64) DEC-TED: raw columns [a^i | a^{3i} << 7 | 1 << 14] for positions
    0..78, then a change of basis on the rows so the last 15 columns become the
    identity (same code, systematic H). Returns (raw_cols, systematic_cols)."""
    raw = [gf_pow(ALPHA, i) | (gf_pow(ALPHA, 3 * i) << M) | (1 << (2 * M)) for i in range(79)]
    # find 15 independent columns among the positions; put the first 64 others as data
    basis, piv = [], []
    for i in range(78, -1, -1):
        v = raw[i]
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            piv.append(i)
        if len(basis) == 15:
            break
    chk = sorted(piv)
    data = [i for i in range(79) if i not in chk]
    order = data + chk
    cols = [raw[i] for i in order]
    # row transform T so that T * cols[64+j] = e_j : solve with GF(2) elimination
    Cm = np.array([[(cols[64 + j] >> r) & 1 for j in range(15)] for r in range(15)], dtype=np.uint8)
    A = np.concatenate([Cm, np.eye(15, dtype=np.uint8)], axis=1)
    for c in range(15):
        p = next(r for r in range(c, 15) if A[r, c])
        A[[c, p]] = A[[p, c]]
        for r in range(15):
            if r != c and A[r, c]:
                A[r] ^= A[c]
    T = A[:, 15:]
    def tr(v):
        x = np.array([(v >> r) & 1 for r in range(15)], dtype=np.uint8)
        y = T.dot(x) % 2
        return int(sum(int(b) << r for r, b in enumerate(y)))
    return [raw[i] for i in order], [tr(c) for c in cols]


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def parity_circuits():
    enc = Net(64)
    p = enc.tree("XOR", list(range(64)))
    dec = Net(65)
    s = dec.tree("XOR", list(range(65)))
    d = dec.stats([s]); d["data_depth"] = 0; d["flag_depth"] = d["depth"]
    return {"encoder": enc.stats([p]), "decoder": d}


def hsiao_circuits(check=True):
    cols = list(HSIAO_COLS)
    eq = systematic(cols, 8, 72, 64)
    enc = Net(64)
    eo = [enc.tree("XOR", e) for e in eq]
    dec = Net(72)
    syn = [dec.tree("XOR", [i for i in range(72) if (cols[i] >> r) & 1]) for r in range(8)]
    nsyn = [dec.NOT(s) for s in syn]
    match = []
    for i in range(72):          # data columns correct; check columns only feed the no-match flag
        lits = [syn[r] if (cols[i] >> r) & 1 else nsyn[r] for r in range(8)]
        match.append(dec.tree("AND", lits))
    out = [dec.g("XOR", i, match[i]) for i in range(64)]
    nz = dec.tree("OR", syn)
    odd = dec.tree("XOR", syn)
    anym = dec.tree("OR", match)
    # DUE: non-zero syndrome that is even, or odd but equal to no column
    due = dec.g("AND", nz, dec.g("OR", dec.NOT(odd), dec.NOT(anym)))
    res = {"encoder": enc.stats(eo), "decoder": dec.stats(out + [due])}
    res["decoder"]["data_depth"] = max(dec.depth[o] for o in out)
    res["decoder"]["flag_depth"] = dec.depth[due]
    if check:
        res["verified"] = _verify(dec, out, due, n=72, codeword=lambda d: _enc_eval(eq, d),
                                  max_correct=1)
    return res


def _enc_eval(eq, d):
    return np.concatenate([d, np.stack([d[:, e].sum(1) % 2 for e in eq], 1)], 1).astype(np.uint8)


def bch_circuits(check=True):
    raw, cols = bch_columns()
    eq = systematic(cols, 15, 79, 64)
    enc = Net(64)
    eo = [enc.tree("XOR", e) for e in eq]

    dec = Net(79)
    # syndromes on the RAW H (S1, S3, P), each bit an XOR tree over the codeword
    S = [dec.tree("XOR", [i for i in range(79) if (raw[i] >> r) & 1]) for r in range(15)]
    S1, S3, P = S[:M], S[M:2 * M], S[2 * M]
    # S1^2 (linear)
    sq_rows = [[j for j in range(M) if (gf_mul(1 << j, 1 << j) >> r) & 1] for r in range(M)]
    S1sq = [dec.tree("XOR", [S1[j] for j in row]) if len(row) > 1 else S1[row[0]] for row in sq_rows]
    # S1^3 = S1^2 * S1 : full GF(2^7) multiplier (M^2 ANDs + reduction XORs)
    prod = {}
    for a in range(M):
        for b in range(M):
            prod[(a, b)] = dec.g("AND", S1sq[a], S1[b])
    # bit r of the product: XOR of a_i b_j over (i, j) with alpha^{i+j} having bit r
    cube = []
    for r in range(M):
        terms = [prod[(a, b)] for a in range(M) for b in range(M) if (gf_pow(ALPHA, a + b) >> r) & 1]
        cube.append(dec.tree("XOR", terms))
    Tsh = [dec.g("XOR", cube[r], S3[r]) for r in range(M)]       # S1^3 + S3 (shared)
    tz = dec.NOT(dec.tree("OR", Tsh))                             # S1^3 == S3
    s1nz = dec.tree("OR", S1)
    nP = dec.NOT(P)
    ok1 = dec.g("AND", P, tz)                                     # single error
    ok2 = dec.g("AND", nP, s1nz)                                  # double error
    okc = dec.g("OR", ok1, ok2)
    # data positions are raw positions order[0..63]; their alpha exponent:
    exps = _bch_data_exponents()
    out = []
    for i, e in enumerate(exps):
        m2 = const_mul_matrix(gf_pow(ALPHA, 2 * e))   # alpha^{2e} * S1
        m1 = const_mul_matrix(gf_pow(ALPHA, e))       # alpha^{e} * S1^2
        bits = []
        for r in range(M):
            ins = [S1[j] for j in m2[r]] + [S1sq[j] for j in m1[r]] + [Tsh[r]]
            bits.append(dec.tree("XOR", ins))
        root = dec.NOT(dec.tree("OR", bits))
        flip = dec.g("AND", root, okc)
        out.append(dec.g("XOR", i, flip))
        # codeword bit i is data bit i in the reordered word
    nz = dec.g("OR", dec.tree("OR", S1 + S3), P)
    due = dec.g("AND", nz, dec.NOT(okc))
    res = {"encoder": enc.stats(eo), "decoder": dec.stats(out + [due])}
    res["decoder"]["data_depth"] = max(dec.depth[o] for o in out)
    res["decoder"]["flag_depth"] = dec.depth[due]
    if check:
        # dec inputs are in the reordered layout (data first) with raw syndromes
        res["verified"] = _verify(dec, out, due, n=79, codeword=lambda d: _enc_eval(eq, d),
                                  max_correct=2)
    return res


def _bch_data_exponents():
    raw = [gf_pow(ALPHA, i) | (gf_pow(ALPHA, 3 * i) << M) | (1 << (2 * M)) for i in range(79)]
    basis, piv = [], []
    for i in range(78, -1, -1):
        v = raw[i]
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v); piv.append(i)
        if len(basis) == 15:
            break
    return [i for i in range(79) if i not in piv]


def _verify(net: Net, out, due, n, codeword, max_correct, n_rand=4000, seed=0):
    """All single and double errors, and n_rand random triple errors, on random data."""
    rng = np.random.default_rng(seed)
    pats = [()] + [(i,) for i in range(n)] + list(itertools.combinations(range(n), 2))
    trip = [tuple(sorted(rng.choice(n, 3, replace=False))) for _ in range(n_rand)]
    allp = pats + trip
    d = rng.integers(0, 2, (len(allp), 64), dtype=np.uint8)
    cw = codeword(d)
    for row, p in enumerate(allp):
        for i in p:
            cw[row, i] ^= 1
    v = net.eval(cw)
    dec = np.stack([v[o] for o in out], 1)
    flag = v[due]
    w = np.array([len(p) for p in allp])
    okdata = (dec == d).all(1)
    res = {}
    for k in range(0, 4):
        sel = w == k
        corr = okdata & (flag == 0)
        det = flag == 1
        res[f"k{k}"] = {"n": int(sel.sum()), "corrected": int((corr & sel).sum()),
                        "detected": int((det & sel).sum()),
                        "silent_wrong": int((~okdata & (flag == 0) & sel).sum())}
    for k in range(max_correct + 1):
        assert res[f"k{k}"]["corrected"] == res[f"k{k}"]["n"], (k, res)
    assert res[f"k{max_correct + 1}"]["silent_wrong"] == 0, res
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/hwcost")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {"cell_area_um2": CELL_AREA, "library": "Nangate FreePDK45 X1 (pre-synthesis estimate)",
           "parity": parity_circuits(), "secded": hsiao_circuits(), "dected": bch_circuits()}
    ref = res["secded"]["decoder"]
    for c in ("parity", "secded", "dected"):
        d = res[c]["decoder"]
        res[c]["decoder_area_vs_secded"] = round(d["area_um2"] / ref["area_um2"], 2)
        res[c]["decoder_depth_vs_secded"] = round(d["data_depth"] / ref["data_depth"], 2)
    with open(os.path.join(a.out, "hwcost.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for c in ("parity", "secded", "dected"):
        e, d = res[c]["encoder"], res[c]["decoder"]
        print(f"{c:7s} enc {e['two_input_gates']:5d} g {e['area_um2']:8.1f} um2 depth {e['depth']:2d} | "
              f"dec {d['two_input_gates']:5d} g {d['area_um2']:8.1f} um2 depth data {d['data_depth']:2d} flag {d['flag_depth']:2d} "
              f"| x{res[c]['decoder_area_vs_secded']} area, x{res[c]['decoder_depth_vs_secded']} depth")
    print(json.dumps({c: res[c].get("verified") for c in ("secded", "dected")}, indent=1))


if __name__ == "__main__":
    main()
