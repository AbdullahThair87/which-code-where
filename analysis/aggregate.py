"""Rebuild paper2/data/agg.json from per-seed results.json files (the input of
render.py). Optional patches: --safeguard (B1) replaces knapsack+refine records
by the uniform code picked on the selection split; --search738 adds the A4
baseline records under method names '<m>@738'."""
import argparse, json, sys
from collections import defaultdict
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A

def cells_of(R):
    cells = {}
    for (net, fl), seeds in R.items():
        groups = defaultdict(list)
        for d in seeds:
            for r in d['records']:
                m = r['method']
                key = (m, '-', None) if m.startswith('uniform[') else (m, r['menu'], r['budget_frac'])
                groups[key].append(r)
        for (m, menu, fr), rs in groups.items():
            v = np.array([r['acc'] for r in rs]) * 100
            cells[f"{net}|{fl}|{m}|{menu}|{fr}"] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                                   len(v), float(np.mean([r['bits_frac'] for r in rs]))]
    return cells

def build(R):
    out = {'cells': cells_of(R)}
    V = {}
    for key in ['mobilenetv2|burst0.60_3e-3', 'mobilenetv2|iid_3e-3', 'resnet18|burst0.60_3e-3', 'resnet18|iid_3e-3']:
        net, fl = key.split('|'); seeds = R[(net, fl)]
        vt = [np.array(d['values']['codes+il']['V']) for d in seeds]
        V[key] = {'menu': seeds[0]['values']['codes+il']['menu'], 'V': np.round(100 * np.mean(vt, 0), 2).tolist()}
    out['V'] = V
    alloc = []
    for net in A.NETS:
        for fl in A.MAIN:
            for menu in ('codes', 'codes+il'):
                r = A.recs([d for d in R[(net, fl)] if d['seed'] == 0], 'mckp_refine', menu, 1.0)
                if r: alloc.append([net, fl, menu, r[0]['levels']])
    out['alloc'] = alloc
    tr = {}
    for net in A.NETS:
        for m in ('greedy', 'ga', 'cem', 'qmix', 'vdn'):
            rs = A.recs(R[(net, 'burst0.30_3e-3')], m, 'codes', 1.0)
            ts = [np.array(r['trace']) for r in rs.values() if r.get('trace')]
            if ts:
                L = min(len(t) for t in ts)
                tr[f"{net}|{m}"] = np.round(100 * np.mean([t[:L] for t in ts], 0), 2).tolist()
    out['trace'] = tr
    rows = A.stats(R, '.', {})
    out['tests'] = [[r['net'], r['fault'], r['menu'], r['beta'], r['vs'], round(r['delta'], 2), r['p']] for r in rows]
    vf = {}
    for (net, fl), seeds in R.items():
        Vs = [np.array(d['values']['codes+il']['V']) for d in seeds if 'codes+il' in d.get('values', {})]
        if not Vs: continue
        menu = seeds[0]['values']['codes+il']['menu']; Vm = np.mean(Vs, 0); j = menu.index('secded')
        vf[f"{net}|{fl}"] = {'frac_secded_negative': float((Vm[:, j] < 0).mean()),
                             'best_option_counts': {o: int((Vm.argmax(1) == k).sum()) for k, o in enumerate(menu)},
                             'table_probes': int(2 + 2 * Vm.shape[0] * (len(menu) - 1))}
    out['vfacts'] = vf
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--safeguard', nargs='*', default=[]); ap.add_argument('--search738', default=None)
    a = ap.parse_args()
    R = A.load(a.runs)
    R = {k: v for k, v in R.items() if '_hsiao' not in k[1] and '_reload' not in k[1]}
    for sg in a.safeguard:
        S = {(x['fault'].replace(':', '_'), x['seed'], x['menu'], x['beta']): x for x in json.load(open(sg))}
        for (net, fl), seeds in R.items():
            for d in seeds:
                for r in d['records']:
                    if r['method'] != 'mckp_refine': continue
                    x = S.get((fl, d['seed'], r['menu'], r['budget_frac']))
                    if x and x.get('model') == net and x['picked'] != 'kr':
                        r.update(acc=x['acc'], per_trial=x['per_trial'], bits_frac=x['bits_frac'], levels=[x['picked']] * len(r['levels']))
    json.dump(build(R), open(a.out, 'w'))
