"""Recomputes publication tables from individual finished CUHK03-NP runs.
- Original nine SST/AvgPool CUHK03 runs are present as the *frozen uploaded evidence*.
- Five new architectures are required, each in three 120-epoch seeds.
- Section B's old V2 Market numbers NEVER become matched to 2026 CUHK data.
- No guessed metrics, no protocol substitution, no numeric value for missing runs.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
SEEDS=(2026,4203,8841)
EXPECTED_NEW=('eff_gem','osnet_x0_25','osnet_x0_5','mobilenet_v2','shufflenet_v2_x1_0')
STANDARD=('eff_avg','eff_gem','no_transformer','sst_full','osnet_x0_25','osnet_x0_5','mobilenet_v2','shufflenet_v2_x1_0')
MODELS={
    'eff_avg':'EfficientNet-B0 AvgPool',
    'eff_gem':'EfficientNet-B0 GeM',
    'no_transformer':'SST-ReID, no Transformer',
    'sst_full':'SST-ReID, full',
    'osnet_x0_25':'OSNet-x0.25',
    'osnet_x0_5':'OSNet-x0.5',
    'mobilenet_v2':'MobileNetV2',
    'shufflenet_v2_x1_0':'ShuffleNetV2-x1.0',
}
# Independent old V2 results: identified by the uploaded user's V2 audit; not a matched 2026 result set.
HISTORY=[
 ('EfficientNet-B0',83.88,75.98,'eff_avg'),
 ('MobileNetV2',82.39,70.72,'mobilenet_v2'),
 ('ShuffleNetV2-x1.0',77.20,62.37,'shufflenet_v2_x1_0'),
 ('OSNet-x0.25',62.80,39.06,'osnet_x0_25'),
 ('OSNet-x0.5',77.82,63.13,'osnet_x0_5'),
 ('SST-ReID, full (historical 3 seeds)','92.17 ± 0.28','81.60 ± 0.01','sst_full'),
]

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def write_csv(p,rows,columns):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)

def mean_sd(vals):
    if not vals:return '—'
    if len(vals)!=3:return '—'
    return f'{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}'

def parse_original(csvpath):
    raw=list(csv.DictReader(csvpath.open(encoding='utf-8-sig',newline='')))
    if len(raw)!=9:raise RuntimeError(f'Expected 9 original CUHK seed records, got {len(raw)}: {csvpath}')
    groups=defaultdict(dict);sha=set()
    for r in raw:
        model=r['model'];seed=int(r['seed']);sha.add(r['split_sha256'])
        if model not in ('eff_avg','no_transformer','sst_full') or seed not in SEEDS:
            raise RuntimeError('Unexpected original model/seed in '+str(csvpath))
        if seed in groups[model]:raise RuntimeError('Duplicate original run '+model+str(seed))
        if int(r['reported_epoch'])!=120 or int(r['valid_queries'])!=1400 or r.get('variant')!='detected':
            raise RuntimeError('Original CUHK row is not the 120-epoch official detected protocol: '+repr(r))
        groups[model][seed]=r
    if len(sha)!=1 or any(len(groups[m])!=3 for m in ('eff_avg','no_transformer','sst_full')):
        raise RuntimeError('Original nine runs incomplete or have inconsistent split SHA')
    return groups,next(iter(sha)),raw

def new_runs(root,split_hash):
    groups=defaultdict(dict);rows=[];issues=[]
    for model in EXPECTED_NEW:
        for seed in SEEDS:
            rd=root/'detected'/model/f'seed_{seed}'
            p=rd/'summary.json'
            if not p.is_file() or not (rd/'COMPLETE.ok').is_file():
                issues.append(f'MISSING {model} seed {seed} (summary.json + COMPLETE.ok needed)');continue
            try:
                d=json.loads(p.read_text(encoding='utf-8'))
                required={'rank1','rank5','rank10','mAP','reported_epoch','split_sha256','seed','model','variant','checkpoint_sha256','valid_queries'}
                if not required.issubset(d):raise ValueError('Missing fields: '+repr(sorted(required-set(d))))
                if d['model']!=model or int(d['seed'])!=seed or d['variant']!='detected':
                    raise ValueError('Wrong model/seed/protocol')
                if d['split_sha256']!=split_hash:
                    raise ValueError('Dataset split SHA differs from original CUHK runs; cannot merge')
                if int(d['reported_epoch'])!=120 or int(d['valid_queries'])!=1400:
                    raise ValueError('Wrong number of epochs/valid queries')
                for k in ('rank1','rank5','rank10','mAP'):
                    val=float(d[k])
                    if not math.isfinite(val) or not 0 <= val <= 100:
                        raise ValueError('Invalid retrieval metric '+k)
                ckpt=rd/'reported_epoch.pt'
                if not ckpt.is_file():raise ValueError('Missing checkpoint: '+str(ckpt))
                # SHA check is intentionally mandatory: guards against accidental stale summary.
                ck_sha=sha256(ckpt)
                if d['checkpoint_sha256']!=ck_sha:raise ValueError('Checkpoint SHA256 not consistent with result JSON')
                groups[model][seed]=d
                rows.append(d)
            except Exception as e:
                issues.append(f'INVALID {model} seed {seed}: {e}')
    return groups,rows,issues

def fmt(r,k):return float(r[k])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--new-root',default=str(HERE/'cuhk_extension_results'))
    p.add_argument('--reference',default=str(HERE/'reference'/'cuhk_original_9_runs.csv'))
    p.add_argument('--out',default=str(HERE/'FINAL_TABLES'))
    p.add_argument('--require-all',action='store_true')
    a=p.parse_args()
    ref=Path(a.reference);root=Path(a.new_root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    base,split_hash,orig_rows=parse_original(ref)
    fresh,fresh_rows,issues=new_runs(root,split_hash)
    all_groups={**base,**fresh}
    cols=['Model','Market Rank-1 (%)','Market mAP (%)','CUHK03-NP Rank-1 (%)','CUHK03-NP mAP (%)','CUHK trained seeds','Source/protocol']
    # Matched Market values come from archived controlled Market means, NOT recomputed from CUHK runs.
    market={
        'eff_avg':('91.87 ± 0.17','80.96 ± 0.01'),
        'eff_gem':('91.03 ± 0.19','79.04 ± 0.06'),
        'no_transformer':('92.27 ± 0.10','81.54 ± 0.10'),
        'sst_full':('92.04 ± 0.21','81.33 ± 0.09'),
        'osnet_x0_25':('73.86 ± 0.24','51.74 ± 0.15'),
        'osnet_x0_5':('87.18 ± 0.16','71.16 ± 0.19'),
        'mobilenet_v2':('—','—'),
        'shufflenet_v2_x1_0':('—','—'),
    }
    # The new MobileNet/Shuffle CUHK control does NOT create a matched Market row;
    # keep those entries isolated until a three-seed matched Market run exists.
    table=[];table_ext=[]
    for m in STANDARD:
        rs=all_groups.get(m,{})
        complete=len(rs)==3 and set(rs)==set(SEEDS)
        r1=mean_sd([fmt(rs[s],'rank1') for s in SEEDS]) if complete else '—'
        ma=mean_sd([fmt(rs[s],'mAP') for s in SEEDS]) if complete else '—'
        row={'Model':MODELS[m], 'Market Rank-1 (%)':market[m][0], 'Market mAP (%)':market[m][1],
             'CUHK03-NP Rank-1 (%)':r1,'CUHK03-NP mAP (%)':ma,'CUHK trained seeds':len(rs),
             'Source/protocol':'2026 same CUHK03-NP detected split, three seeds' if m in EXPECTED_NEW else 'previous validated CUHK03-NP detected split, three seeds'}
        if m in ('mobilenet_v2','shufflenet_v2_x1_0'):
            table_ext.append(row)
        else:
            table.append(row)
    write_csv(out/'TABLE_A_MATCHED_SIX_MODELS.csv',table,cols)
    write_csv(out/'TABLE_A_EXTRA_CUHK_CONTROLS.csv',table_ext,cols)
    def markdown(rows,columns):
        lines=['| '+' | '.join(columns)+' |','|'+'|'.join('---' for _ in columns)+'|']
        for r in rows:lines.append('| '+' | '.join(str(r[c]) for c in columns)+' |')
        return '\n'.join(lines)+'\n'
    noteA='''# A. Matched architecture evaluation (three seeds)\n\nMarket-1501 values are the previously completed controlled three-seed Market runs. CUHK03-NP detected values are recomputed from three individual 120-epoch seeds using the exact split SHA256 recorded by the original nine runs. No result is imputed.\n\n'''
    (out/'TABLE_A_MATCHED_SIX_MODELS.md').write_text(noteA+markdown(table,cols)+'\n**Note:** OSNet uses the upstream Torchreid architecture and ImageNet initialization with the shared local training recipe.\n',encoding='utf-8')
    (out/'TABLE_A_EXTRA_CUHK_CONTROLS.md').write_text('''# Additional CUHK03-NP three-seed lightweight controls\n\nThese additional CUHK03 evaluations are legitimate, but MobileNetV2 and ShuffleNetV2 do not yet have the *same-recipe three-seed Market-1501* results. Their historical V2 Market scores must not be placed in the controlled main table as if matched.\n\n'''+markdown(table_ext,cols),encoding='utf-8')
    bc=['Model','Historical V2 Market Rank-1 (%)','Historical V2 Market mAP (%)']
    hist=[dict(zip(bc,[m,str(r1),str(ma)])) for m,r1,ma,_ in HISTORY]
    write_csv(out/'TABLE_B_HISTORICAL_MARKET_ONLY.csv',hist,bc)
    (out/'TABLE_B_HISTORICAL_MARKET_ONLY.md').write_text('''# B. Historical Market-1501 results (unmatched training runs)\n\nThe values below come from the earlier V2 research and should remain a separate appendix table without invented CUHK03-NP columns.\n\n'''+markdown(hist,bc),encoding='utf-8')
    # Optional fully populated table with heterogeneous protocols, clearly marked, no claim of paired comparison.
    cc=['Model','Historic Market Rank-1 (%)','Historic Market mAP (%)','NEW/previous CUHK03-NP Rank-1 (%)','NEW/previous CUHK03-NP mAP (%)','CUHK sources']
    combined=[]
    for model,oldr,oldm,new_model in HISTORY:
        rs=all_groups.get(new_model,{})
        complete=len(rs)==3 and set(rs)==set(SEEDS)
        combined.append({
            'Model':model,'Historic Market Rank-1 (%)':oldr,'Historic Market mAP (%)':oldm,
            'NEW/previous CUHK03-NP Rank-1 (%)':mean_sd([fmt(rs[s],'rank1') for s in SEEDS]) if complete else '—',
            'NEW/previous CUHK03-NP mAP (%)':mean_sd([fmt(rs[s],'mAP') for s in SEEDS]) if complete else '—',
            'CUHK sources': 'Current controlled CUHK03 (not historical V2), 3 seeds' if complete else 'Not available'
        })
    write_csv(out/'TABLE_B_OPTIONAL_MIXED_PROVENANCE.csv',combined,cc)
    (out/'TABLE_B_OPTIONAL_MIXED_PROVENANCE.md').write_text('''# Optional descriptive cross-provenance matrix — NOT a matched comparison\n\n**WARNING:** The Market numbers are from historical V2 experiments (including historical SST H13) while CUHK03 values were obtained from independently trained 2026 runs. These two columns were not trained jointly or under the same recipe. This is NOT recommended as the main journal comparison. Use `TABLE_B_HISTORICAL_MARKET_ONLY.md` as the primary appendix instead.\n\n'''+markdown(combined,cc),encoding='utf-8')
    seed_cols=['variant','model','seed','reported_epoch','rank1','rank5','rank10','mAP','params','retrieval_params','valid_queries','split_sha256','checkpoint_sha256']
    write_csv(out/'NEW_CUHK_PER_SEED.csv',fresh_rows,seed_cols)
    meanrows=[]
    for model in EXPECTED_NEW:
        rs=fresh.get(model,{})
        row={'model':model,'n_seeds':len(rs),'seeds':';'.join(str(s) for s in sorted(rs)),'split_sha256':split_hash}
        for k in ('rank1','rank5','rank10','mAP'):
            if len(rs)==3 and set(rs)==set(SEEDS):
                vals=[fmt(rs[s],k) for s in SEEDS]
                row[k+'_mean']=statistics.mean(vals);row[k+'_sample_sd']=statistics.stdev(vals)
            else:
                row[k+'_mean']='';row[k+'_sample_sd']=''
        meanrows.append(row)
    cols_m=['model','n_seeds','seeds','split_sha256']+[k+s for k in ('rank1','rank5','rank10','mAP') for s in ('_mean','_sample_sd')]
    write_csv(out/'NEW_CUHK_AGGREGATE.csv',meanrows,cols_m)
    needs=sum(3-len(fresh.get(m,{})) for m in EXPECTED_NEW)
    errors=[s for s in issues if s.startswith('INVALID')]
    status={'required_new_runs':15,'completed_new_runs':15-needs,'remaining_new_runs':needs,
            'split_sha256':split_hash,'source_reference':str(ref),
            'source_reference_sha256':sha256(ref),'new_results_root':str(root),
            'models':[{ 'model':m,'completed_seeds':sorted(fresh.get(m,{})),
                        'missing_seeds':[s for s in SEEDS if s not in fresh.get(m,{})]} for m in EXPECTED_NEW],
            'issues':issues,'invalid_runs':errors,
            'section_A_complete':len([r for r in table if r['CUHK03-NP Rank-1 (%)']=='—'])==0,
            'section_B_mixed_provenance_complete':len([r for r in combined if r['NEW/previous CUHK03-NP Rank-1 (%)']=='—'])==0,
            'note':'Section B mixed values, even if complete, must not be described as seed/training matched to historical V2 Market runs.'}
    (out/'TABLE_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    (out/'MISSING_RUNS.txt').write_text(('\n'.join(issues) if issues else 'None; all 15 new CUHK03 runs validated.')+'\n',encoding='utf-8')
    (out/'PROVENANCE_NOTES.md').write_text('''# Manuscript evidence provenance and limits\n\n- Main table A has six models: three frozen baseline SST/AvgPool CUHK03 records plus the three missing model families trained on the same official split and same 120-epoch recipe.\n- Extra MobileNetV2/ShuffleNetV2 CUHK03 results have identical local training recipe but **do not have matched three-seed Market-1501 counterparts**; report separately or run new Market controls.\n- Section B old Market results (V2) are historical, not trained with the new CUHK03 runs.\n- `TABLE_B_OPTIONAL_MIXED_PROVENANCE` shows a fully filled descriptive matrix only if all new runs are available, with explicit source differences. Do not use it to claim matched superiority or cross-dataset transfer.\n- The historical SST-ReID Market mAP 81.60 ± 0.01 is not the newer controlled mean 81.33 ± 0.09; these are different experiment batches.\n- CUHK03-NP is the official 767/700 detected split; no custom CUHK03-FBV-S numbers are substituted.\n- Every new result requires 120 epochs, source split SHA, 1400 scored queries, `COMPLETE.ok`, and a checkpoint file matching recorded SHA256.\n- No pair-level binary threshold classification enters these Re-ID retrieval tables.\n''',encoding='utf-8')
    zip_path=out/'CUHK03_PAPER_TABLE_EVIDENCE.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as zz:
        for p in sorted(out.glob('*')):
            if p.is_file() and p!=zip_path:zz.write(p,p.name)
    print('[TABLES] Created:',out)
    print('[RESULTS] Verified',15-needs,'of 15 new CUHK03 runs; remaining',needs)
    print('[RESULTS] Six-model matched section A fully filled:',status['section_A_complete'])
    print('[RESULTS] Historical section B is separately provided as Market-only; optional mixed-provenance matrix generated.')
    print('[UPLOAD] ',zip_path)
    for x in issues:print('[PENDING]',x)
    if a.require_all and needs:raise SystemExit('Not all 15 required CUHK03 training runs are complete')

if __name__=='__main__':main()
