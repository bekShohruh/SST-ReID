import csv,json,statistics
from pathlib import Path
R=Path('osnet_results');R.mkdir(exist_ok=True)
rows=[]
for path in sorted(R.glob('osnet_*/seed_*/summary.json')):
    obj=json.loads(path.read_text(encoding='utf-8'))
    rows.append({k:obj.get(k) for k in ('model','seed','rank1','rank5','rank10','mAP','params','retrieval_params','checkpoint_sha256')})
if not rows:
    raise SystemExit('No OSNet completed runs in osnet_results; run 02_OSNET_3SEED.bat first')
with (R/'osnet_per_seed.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out=[]
for model in sorted(set(r['model'] for r in rows)):
    rr=[r for r in rows if r['model']==model]
    z={'model':model,'n_seeds':len(rr),'params_training':rr[0]['params'],
       'params_retrieval':rr[0]['retrieval_params']}
    for k in ('rank1','rank5','rank10','mAP'):
        v=[float(r[k]) for r in rr]
        z[k+'_mean']=statistics.mean(v)
        z[k+'_sample_sd']=statistics.stdev(v) if len(v)>1 else None
    out.append(z)
with (R/'osnet_aggregate.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
(R/'osnet_aggregate.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
for r in out:print(r)
print('Results in',R.resolve())
