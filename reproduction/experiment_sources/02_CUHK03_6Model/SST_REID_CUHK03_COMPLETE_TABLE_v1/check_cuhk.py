import argparse,json,sys
from pathlib import Path
from cuhk_train import load_cuhk03_np
p=argparse.ArgumentParser();p.add_argument('--data-root',default=None);p.add_argument('--variant',default='detected',choices=['detected','labeled']);args=p.parse_args()
r,f,t,q,g,a=load_cuhk03_np(args.data_root,args.variant)
Path('cuhk_dataset_audit.json').write_text(json.dumps(a,indent=2))
print('DATASET READY. Audit:',Path('cuhk_dataset_audit.json').resolve())
