"""Optional review-ready iLIDS-VID CMC and frame-sampling visualizations.
Uses aggregate CSV only; no checkpoint, no dataset, no retraining.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def main():
    try:import matplotlib
    except ImportError:
        print('matplotlib not installed; CSV outputs remain available. Install with pip install matplotlib if figures are desired.')
        return
    import matplotlib.pyplot as plt
    base=Path('ilids_results'); figure=base/'figures';figure.mkdir(parents=True,exist_ok=True)
    cmcfile=base/'ilids_cmc_per_run.csv'
    if not cmcfile.is_file():
        print('No CMC CSV yet; run 04_AGGREGATE_ILIDS.bat first.');return
    r=rows(cmcfile)
    # Average training seeds within each official split, then weight splits equally.
    per_run=defaultdict(dict)
    for x in r:
        key=(x['model'],int(x['split']),int(x['seed']))
        per_run[key][int(x['rank'])]=float(x['cmc'])
    per_split=defaultdict(list)
    for (model,split,seed),d in per_run.items():
        per_split[(model,split)].append(np.array([d[k] for k in sorted(d)]))
    series=defaultdict(list)
    for (model,split),scores in per_split.items():
        series[model].append(np.mean(np.stack(scores),axis=0))
    plt.figure(figsize=(7.6,4.8))
    for model in sorted(series):
        a=np.stack(series[model]);y=a.mean(0);rank=np.arange(1,len(y)+1)
        plt.plot(rank,y,label=f'{model} (n={len(a)} splits)',linewidth=1.8)
    plt.xlim(1,20);plt.ylim(0,100);plt.xlabel('CMC rank');plt.ylabel('Cumulative match (%)')
    plt.title('iLIDS-VID fixed four-frame cross-camera retrieval')
    plt.grid(alpha=.2);plt.legend(fontsize=8);plt.tight_layout()
    plt.savefig(figure/'ilids_cmc_fixed_4frames.png',dpi=220)
    plt.close()

    p=base/'ilids_sampling_effect.csv'
    if p.is_file():
        data=rows(p)
        names=[r['model'] for r in data]
        vals=[float(r['rank1_diff_mean']) for r in data]
        fig,ax=plt.subplots(figsize=(7.5,4.2))
        ax.bar(names,vals)
        ax.axhline(0,color='black',linewidth=.8)
        ax.set_ylabel('Random − fixed Rank-1 (percentage points)')
        ax.set_title('iLIDS-VID four-frame sampling sensitivity')
        ax.tick_params(axis='x',labelrotation=15);fig.tight_layout()
        fig.savefig(figure/'ilids_sampling_rank1_delta.png',dpi=220)
        plt.close(fig)
    print('FIGURES:',figure.resolve())

if __name__=='__main__':main()
