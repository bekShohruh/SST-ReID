"""CPU-only aggregation of completed zero-shot runs. Fails if a seed is missing."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from protocol_utils import PROJECT,SEEDS,savecsv,savejson,nmeansd

def aggregate(root,models):
    found=[]; cmcs={}
    audit=json.loads((root/'mot20_manifest_audit.json').read_text(encoding='utf-8'))
    if not audit.get('protocol_valid_for_retrieval'):raise RuntimeError('Protocol not validated')
    for model in models:
        group=[]
        for seed in SEEDS:
            folder=root/'transfer_runs'/model/f'seed_{seed}'
            if not (folder/'COMPLETE.ok').is_file():raise RuntimeError(f'Missing final seed {seed} for model {model}. Do not report an incomplete aggregate.')
            z=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            if z['query_manifest_sha256']!=audit['manifest_hashes']['query_sha256'] or z['gallery_manifest_sha256']!=audit['manifest_hashes']['gallery_sha256']:
                raise RuntimeError(f'Inconsistent target manifests for {model}/{seed}')
            group.append(z);found.append(z)
            import csv
            with (folder/'cmc.csv').open(encoding='utf-8-sig',newline='') as f:
                cmcs[(model,seed)]=[float(row['cmc_percent']) for row in csv.DictReader(f)]
    mean=[]
    for model in models:
        group=[x for x in found if x['model']==model]
        row={'model':model,'n_seeds':len(group),'seeds':';'.join(map(str,SEEDS)),
            'query_count':group[0]['total_queries'],'gallery_count':group[0]['gallery_count']}
        for m in ('rank1','rank5','rank10','mAP'):
            d=nmeansd([x[m] for x in group]);row[m+'_mean']=d['mean'];row[m+'_sample_sd']=d['sample_sd']
        mean.append(row)
    savecsv(root/'mot20_per_seed.csv',found)
    savecsv(root/'mot20_aggregate.csv',mean)
    savejson(root/'mot20_aggregate.json',mean)
    fig,ax=plt.subplots(figsize=(7.8,5.2))
    cmcrows=[]
    for model in models:
        n=min(len(cmcs[(model,s)]) for s in SEEDS)
        y=[sum(cmcs[(model,s)][i] for s in SEEDS)/len(SEEDS) for i in range(n)]
        ax.plot(range(1,min(n,50)+1),y[:50],label=model)
        for i,val in enumerate(y):cmcrows.append({'model':model,'rank':i+1,'cmc_percent':val})
    ax.set_xlabel('Gallery rank');ax.set_ylabel('CMC (%)');ax.set_ylim(0,100);ax.set_xlim(1,50)
    ax.set_title('Market-trained → MOT20 custom temporal retrieval (3 seeds)');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(root/'mot20_cmc_comparison.png',dpi=190);plt.close(fig)
    savecsv(root/'mot20_cmc_comparison.csv',cmcrows)
    prose=['# Reviewer R2-07 — custom Market→MOT20 zero-shot reappearance retrieval','','This is a **custom person Re-ID query/gallery evaluation**, not an official MOT20 tracking evaluation. No MOTA, HOTA, IDF1 or ID switches can be inferred.','',f"Manifest hashes: {audit['manifest_hashes']}",'','| Model | Rank-1 mean ± SD | mAP mean ± SD |','|---|---:|---:|']
    for x in mean:prose.append(f"| {x['model']} | {x['rank1_mean']:.2f} ± {x['rank1_sample_sd']:.2f} | {x['mAP_mean']:.2f} ± {x['mAP_sample_sd']:.2f} |")
    prose+=['','All checkpoints were pretrained on Market-1501 with 751 training identities, final epoch 120; no MOT20 fine-tuning, test threshold selection or re-ranking. Same-camera positives were retained, and identity keys were sequence-scoped unless the locked manifest specified global IDs.','']
    (root/'R2_07_READY_TO_REVIEW.md').write_text('\n'.join(prose),encoding='utf-8')
    print('Aggregate written to',root)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(PROJECT/'reviewer_outputs'/'mot20'));p.add_argument('--models',nargs='+',default=['sst_full','no_transformer','eff_avg']);a=p.parse_args()
    aggregate(Path(a.root),a.models)
if __name__=='__main__':main()
