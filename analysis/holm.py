import sys, json, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
from scipy.stats import wilcoxon, ttest_rel
R = A.load(sys.argv[1] if len(sys.argv) > 1 else 'results')  # folder with the per-seed results.json files
rows = A.stats(R, '.', {})
rows = [r for r in rows if r['vs'] != 'uniform[secded]']
print('tests', len(rows))
p = np.array([r['p'] for r in rows]); d = np.array([r['delta'] for r in rows])
m = len(p); order = np.argsort(p); holm = np.empty(m); run = 0
for k, i in enumerate(order):
    run = max(run, min(1, (m - k) * p[i])); holm[i] = run
for r, h in zip(rows, holm): r['p_holm'] = float(h)
sig = lambda pp: (pp < 0.05)
print('raw: better %d tie %d worse %d' % ((sig(p)&(d>0)).sum(), (~sig(p)).sum(), (sig(p)&(d<0)).sum()))
print('holm: better %d tie %d worse %d' % ((sig(holm)&(d>0)).sum(), (~sig(holm)).sum(), (sig(holm)&(d<0)).sum()))
# per-seed paired test: 5 seed means
ps = []
for r in rows:
    a = A.recs(R[(r['net'], r['fault'])], 'mckp_refine', r['menu'], r['beta'])
    b = A.recs(R[(r['net'], r['fault'])], r['vs'], r['menu'], r['beta'])
    s = sorted(set(a) & set(b))
    x = np.array([a[k]['acc'] for k in s]); y = np.array([b[k]['acc'] for k in s])
    r['n_seeds'] = len(s)
    r['p_seed_t'] = float(ttest_rel(x, y).pvalue) if len(s) > 1 and not np.allclose(x, y) else float('nan')
    r['seed_wins'] = int((x > y).sum())
pt = np.array([r['p_seed_t'] for r in rows]); pt = np.nan_to_num(pt, nan=1.0)
order = np.argsort(pt); ht = np.empty(m); run = 0
for k, i in enumerate(order):
    run = max(run, min(1, (m - k) * pt[i])); ht[i] = run
print('seed-level t (raw): better %d tie %d worse %d' % ((sig(pt)&(d>0)).sum(), (~sig(pt)).sum(), (sig(pt)&(d<0)).sum()))
print('seed-level t (holm): better %d tie %d worse %d' % ((sig(ht)&(d>0)).sum(), (~sig(ht)).sum(), (sig(ht)&(d<0)).sum()))
print('all-5-seeds better: %d of %d' % (sum(r['seed_wins']==r['n_seeds'] for r in rows), m), 'n_seeds set', set(r['n_seeds'] for r in rows))
for r, h in zip(rows, ht): r['p_seed_holm'] = float(h)
for r in rows:
    if r['p'] < 0.05 and r['delta'] < 0 or (r['p']<0.05) != (r['p_holm']<0.05):
        print('changed/loss', r['net'], r['fault'], r['menu'], r['beta'], r['vs'], round(r['delta'],2), '%.2g %.2g' % (r['p'], r['p_holm']))
json.dump(rows, open('holm.json', 'w'), indent=1)
