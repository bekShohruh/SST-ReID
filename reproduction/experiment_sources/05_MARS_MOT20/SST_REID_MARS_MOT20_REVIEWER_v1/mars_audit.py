"""CPU-only official MARS metadata reconciliation; no model, images or training.
Two gallery policies are audited: Torchreid query-exclusive, and inclusive test tracklets.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from protocol_utils import find_mars_root,hashfile,savecsv,savejson,PROJECT

SRC={
 'torchreid':'https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/data/datasets/video/mars.html',
 'query_in_gallery_note':'https://github.com/guxinqian/TKP/blob/master/utils/data_manager.py',
}

def load_mars(root):
    try:from scipy.io import loadmat
    except ImportError as e:raise RuntimeError('Missing scipy. Run: pip install scipy') from e
    info=root/'info'
    names=(info/'test_name.txt').read_text(encoding='utf-8-sig').splitlines()
    names=[t.strip() for t in names if t.strip()]
    a=np.asarray(loadmat(info/'tracks_test_info.mat')['track_test_info'])
    train_file=info/'tracks_train_info.mat'
    tr=np.asarray(loadmat(train_file)['track_train_info']) if train_file.is_file() else None
    qraw=np.asarray(loadmat(info/'query_IDX.mat')['query_IDX']).reshape(-1)
    if a.ndim!=2 or a.shape[1]!=4:raise RuntimeError(f'Unexpected track_test_info shape {a.shape}; expected (N,4): start,end,pid,cam. No approximation will be used.')
    if not np.all(qraw==qraw.astype(int)):raise RuntimeError('Query indices must be integers')
    qidx=qraw.astype(np.int64)-1
    if len(set(qidx.tolist()))!=len(qidx) or (qidx<0).any() or (qidx>=len(a)).any():raise RuntimeError('Invalid or duplicated one-based query_IDX')
    if len(names)==0:raise RuntimeError('Empty test_name.txt')
    if (a[:,0]<1).any() or (a[:,1]>len(names)).any() or (a[:,1]<a[:,0]).any():raise RuntimeError('Tracklet image span outside test_name.txt: metadata not compatible')
    if (a[:,3]<1).any() or (a[:,3]>6).any():raise RuntimeError('Unexpected camera index; expected 1..6')
    return names,a,qidx,tr


def audit_mars(root,out,strict_files=False):
    names,a,qidx,tr=load_mars(root)
    raw_q=set(map(int,qidx.tolist()))
    gallery_excl=[i for i in range(len(a)) if i not in raw_q and int(a[i,2])!=-1]
    gallery_incl=[i for i in range(len(a)) if int(a[i,2])!=-1]
    by_pid_ex=defaultdict(Counter); by_pid_in=defaultdict(Counter)
    for i in gallery_excl:by_pid_ex[int(a[i,2])][int(a[i,3])]+=1
    for i in gallery_incl:by_pid_in[int(a[i,2])][int(a[i,3])]+=1
    checks=[]; missing_images=0
    qrows=[]
    for k,idx in enumerate(qidx):
        idx=int(idx);st,ed,pid,cam=map(int,a[idx,:]);np_=ed-st+1
        pex=sum(count for c,count in by_pid_ex.get(pid,{}).items() if c!=cam)
        pin=sum(count for c,count in by_pid_in.get(pid,{}).items() if c!=cam)
        if pid==-1:reason='junk_pid_minus1'
        elif pex==0:reason='no_cross_camera_positive_query_exclusive'
        else:reason='eligible'
        qrows.append(dict(query_order=k,track_idx_zero_based=idx,pid=pid,cam_one_based=cam,first_frame_name=names[st-1],last_frame_name=names[ed-1],n_frames=np_,positive_gallery_exclusive=pex,positive_gallery_inclusive=pin,valid_exclusive=int(pid!=-1 and pex>0),valid_inclusive=int(pid!=-1 and pin>0),exclusion_reason_exclusive=reason))
    gallery=[]
    for i in gallery_incl:
        st,ed,pid,cam=map(int,a[i,:])
        gallery.append(dict(track_idx_zero_based=i,query_member=int(i in raw_q),exclusive_gallery_member=int(i in gallery_excl),pid=pid,cam_one_based=cam,n_frames=ed-st+1,first_frame_name=names[st-1],last_frame_name=names[ed-1]))
    # Check representative names/cameras as in Torchreid. Full file hashing not needed here.
    errors=[]
    for i in range(len(a)):
        st,ed,pid,cam=map(int,a[i,:]); a_names=names[st-1:ed]
        # MARS prefix: first 4 chars person ID, char 5 (index 5) camera digit
        if len({x[:4] for x in a_names})!=1: errors.append(f'track {i}: inconsistent person code')
        if len({x[5] for x in a_names if len(x)>5})!=1: errors.append(f'track {i}: inconsistent camera code')
        if strict_files:
            for x in a_names:
                if not (root/'bbox_test'/x[:4]/x).is_file():missing_images+=1
        if len(errors)>10:break
    files={n:hashfile(root/'info'/n) for n in ('test_name.txt','tracks_test_info.mat','query_IDX.mat')}
    if (root/'info'/'tracks_train_info.mat').is_file():files['tracks_train_info.mat']=hashfile(root/'info'/'tracks_train_info.mat')
    total_junk=int(np.sum(a[:,2]==-1))
    e_invalid=Counter(r['exclusion_reason_exclusive'] for r in qrows if not r['valid_exclusive'])
    report={
        'dataset':'MARS','root':str(root),'source_metadata_sha256':files,
        'metadata_test_tracklets_raw':int(len(a)),
        'metadata_train_tracklets_raw':int(len(tr)) if tr is not None else None,
        'total_query_indexes_raw':int(len(qidx)),
        'query_with_nonjunk_pid':sum(r['pid']!=-1 for r in qrows),
        'test_junk_tracklets_pid_minus1':total_junk,
        'gallery_exclusive_usable_nonjunk':len(gallery_excl),
        'gallery_inclusive_usable_nonjunk':len(gallery_incl),
        'exclusive_valid_queries':sum(r['valid_exclusive'] for r in qrows),
        'exclusive_invalid_queries':len(qrows)-sum(r['valid_exclusive'] for r in qrows),
        'inclusive_valid_queries':sum(r['valid_inclusive'] for r in qrows),
        'inclusive_invalid_queries':len(qrows)-sum(r['valid_inclusive'] for r in qrows),
        'exclusive_invalid_reasons':dict(e_invalid),'checked_name_errors':errors,
        'missing_frame_files_if_checked':missing_images if strict_files else None,
        'note':'Torchreid builds 9330 non-junk exclusive gallery tracklets; some evaluation traditions use an inclusive gallery. Query admissibility must be determined from positive counts, not hard-coded 140.',
        'references':SRC,
    }
    out.mkdir(parents=True,exist_ok=True)
    savejson(out/'mars_protocol_summary.json',report)
    savecsv(out/'mars_query_audit.csv',qrows)
    savecsv(out/'mars_gallery_manifest.csv',gallery)
    savecsv(out/'mars_invalid_queries.csv',[r for r in qrows if not r['valid_exclusive']],fields=list(qrows[0]))
    md=f'''# MARS protocol reconciliation (metadata only)\n\nSource: {root}.\n\nOfficial test metadata: **{len(a)}** tracklets, query index count **{len(qidx)}**, junk tracklets (PID -1) **{total_junk}**.\n\n- Query-exclusive gallery (non-junk): **{len(gallery_excl)}** tracklets.\n- Query-inclusive gallery (non-junk): **{len(gallery_incl)}** tracklets.\n- Query-exclusive valid queries under different-camera-positive rule: **{report['exclusive_valid_queries']}**; invalid **{report['exclusive_invalid_queries']}**.\n- Query-inclusive valid queries: **{report['inclusive_valid_queries']}**; invalid **{report['inclusive_invalid_queries']}**.\n- Reasons exclusive: {dict(e_invalid)}.\n\nA query is valid only when it has a non-junk identity and at least one gallery tracklet with the same identity captured by a different camera. The query-exclusive protocol has no self-matching query tracklet, and can exclude more queries. Some sources instead include query tracklets in the gallery; see `references` in JSON.\n\n**Reviewer use:** Explain both gallery policies explicitly. The 9,330 and 140 historical figures must be verified from actual MARS metadata and evaluator conventions. This script **does not compute new MARS retrieval accuracy or alter prior trained checkpoints**.\n'''
    (out/'MARS_PROTOCOL_RECONCILIATION.md').write_text(md,encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Saved to',out)
    if errors:raise RuntimeError('MARS metadata name consistency errors: '+str(errors[:3]))
    if strict_files and missing_images:raise RuntimeError(f'Missing {missing_images} frame files; MARS frames not complete.')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--out',default=str(PROJECT/'reviewer_outputs'/'mars'));p.add_argument('--check-all-images',action='store_true');a=p.parse_args()
    audit_mars(find_mars_root(a.root),Path(a.out),a.check_all_images)
if __name__=='__main__':main()
