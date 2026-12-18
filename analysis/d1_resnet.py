import json,glob,numpy as np
import sys
RES = sys.argv[1] if len(sys.argv) > 1 else '.'  # folder with wstats_resnet18.json and d1_words.json
W=json.load(open(RES + '/wstats_resnet18.json'))
D1=json.load(open(RES + '/d1_words.json'))
vals=np.arange(-128,128)
lay=[]
for L in W['layers']:
    h=np.array(L['hist'],float); n=h.sum()
    lay.append(dict(layer=L['layer'],n=int(n),mean_q2=float((h*vals**2).sum()/n),f_nz=float(1-h[128]/n)))
out={"layers":lay,"check":{}}
for key,s in D1['settings'].items():
    fs=key.replace(':','_')
    fs_dir=fs.replace('_0.001','_1e-3').replace('_0.003','_3e-3')
    files=[f for f in glob.glob(f'*/runs/codealloc/resnet18/*/seed*/results.json')]
    Vs=[]
    for f in files:
        d=json.load(open(f))
        if d['fault']!=key.replace(':0.003',':3e-3').replace(':0.001',':1e-3'): continue
        v=d['values'].get('codes');
        if v is None: continue
        menu=v['menu']; V=np.array(v['V'])
        Vs.append(V[:,menu.index('secded')]-V[:,menu.index('none')])
    if not Vs: print('missing',key); continue
    dV=np.mean(Vs,0)
    meas=dV<0
    names=[x['layer'] for x in lay]
    q2=np.array([x['mean_q2'] for x in lay]); fnz=np.array([x['f_nz'] for x in lay])
    pm=q2>s['m_star']; pc=fnz>D1['settings'][key]['m_star']*0+ (s['m_star']*8*s['P_DUE']/D1['D']*0)  # placeholder
    big=np.abs(dV)>0.001
    out["check"][key]=dict(m_star=s['m_star'],rms_star=float(np.sqrt(max(s['m_star'],0))),n_seeds=len(Vs),
        pred_mag=int(pm.sum()),meas=int(meas.sum()),agree_mag=float((pm==meas).mean()),
        n_big=int(big.sum()),agree_mag_big=float((pm[big]==meas[big]).mean()) if big.any() else None,
        rms_layers=[round(float(np.sqrt(x)),1) for x in q2], dV=[float(x) for x in dV])
    c=out["check"][key]; print(key,len(Vs),'rms*',round(c['rms_star'],1),'pred',c['pred_mag'],'meas',c['meas'],'agree',round(c['agree_mag'],2),'big',c['n_big'],c['agree_mag_big'])
print('rms per layer',[round(np.sqrt(x['mean_q2']),1) for x in lay]); print('fnz',[round(x['f_nz'],3) for x in lay])
json.dump(out,open(RES + '/d1_resnet.json','w'),indent=1)
