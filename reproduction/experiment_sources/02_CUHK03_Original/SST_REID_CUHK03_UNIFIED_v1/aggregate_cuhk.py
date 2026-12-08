import json,csv,argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',default='cuhk_results');args=p.parse_args()
root=Path(args.root);summaries=sorted(root.glob('*/*/seed_*/summary.json'))
if not summaries: raise SystemExit(f'No completed CUHK summary.json files in {root}')
rows=[];groups={}
for f in summaries:
 d=json.loads(f.read_text());
 if not (f.parent/'COMPLETE.ok').exists(): continue
 r={k:d.get(k) for k in ['variant','model','seed','reported_epoch','rank1','rank5','rank10','mAP','params','retrieval_params','valid_queries','split_sha256','checkpoint_sha256']}
 rows.append(r);groups.setdefault((r['variant'],r['model']),[]).append(r)
with (root/'cuhk_per_seed.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
agg=[]
for (variant,model),rr in sorted(groups.items()):
 row={'variant':variant,'model':model,'n_seeds':len(rr),'seed_list':';'.join(str(x['seed']) for x in rr)}
 for metric in ('rank1','rank5','rank10','mAP'):
  vals=[float(x[metric]) for x in rr]
  row[metric+'_mean']=float(np.mean(vals));row[metric+'_sample_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
 row['params_training']=rr[0]['params'];row['params_retrieval']=rr[0]['retrieval_params'];agg.append(row)
with (root/'cuhk_aggregate.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
(root/'cuhk_aggregate.json').write_text(json.dumps(agg,indent=2))
print('AGGREGATED',len(rows),'completed runs:',root/'cuhk_aggregate.csv')
