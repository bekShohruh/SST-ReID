import csv,statistics,argparse
from pathlib import Path

def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='remaining_results/ilids_fourframe');a=p.parse_args();root=Path(a.root)
 f=root/'fixed'/'ilids_per_run.csv';r=root/'random'/'ilids_per_run.csv'
 if not f.exists() or not r.exists():raise FileNotFoundError('Run 04_AGGREGATE_FOURFRAME.bat after fixed and random training first.')
 fi={(row['model'],int(row['split']),int(row['seed'])):row for row in read(f)}
 ra={(row['model'],int(row['split']),int(row['seed'])):row for row in read(r)}
 keys=sorted(fi.keys() & ra.keys());assert keys, 'No paired model/split/seed results';rows=[]
 for k in keys:
  d=dict(model=k[0],split=k[1],seed=k[2],fixed_policy='fixed_four',random_policy='random_four')
  for m in ('rank1','rank5','rank10','mAP'):
   d[m+'_fixed']=float(fi[k][m]);d[m+'_random']=float(ra[k][m]);d[m+'_random_minus_fixed']=d[m+'_random']-d[m+'_fixed']
  rows.append(d)
 write(root/'fourframe_training_paired.csv',rows)
 summary=[]
 for model in sorted({r['model'] for r in rows}):
  group=[r for r in rows if r['model']==model]
  d=dict(model=model,n_pairs=len(group),n_splits=len({r['split'] for r in group}),n_seeds=len({r['seed'] for r in group}),note='Matched FOUR-frame tracklet training; stochastic vs fixed indices; fixed-four evaluation; no test-time policy selection')
  for m in ('rank1','rank5','rank10','mAP'):
   v=[r[m+'_random_minus_fixed'] for r in group]
   d['delta_'+m+'_mean']=statistics.mean(v);d['delta_'+m+'_sample_sd']=statistics.stdev(v) if len(v)>1 else None
  summary.append(d)
 write(root/'fourframe_training_summary.csv',summary)
 print('Paired four-frame training experiment:',root.resolve(), 'paired runs:',len(rows))
 if len({r['split'] for r in rows})<10:print('PARTIAL: all ten splits not yet complete. Do not claim ten-split evaluation.')
if __name__=='__main__':main()
