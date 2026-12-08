"""Market-1501 single-query, cross-camera retrieval without re-ranking.
Preserves PID=0 distractors as negatives and ignores PID=-1 junk.
"""
from __future__ import annotations
import numpy as np

def evaluate(q_emb, q_pid, q_cam, g_emb, g_pid, g_cam):
    q_emb=np.asarray(q_emb,dtype=np.float32)
    g_emb=np.asarray(g_emb,dtype=np.float32)
    q_pid=np.asarray(q_pid)
    g_pid=np.asarray(g_pid)
    q_cam=np.asarray(q_cam)
    g_cam=np.asarray(g_cam)
    assert q_emb.ndim==2 and g_emb.ndim==2 and q_emb.shape[1]==g_emb.shape[1]
    # Inputs are L2-normalized embeddings from the model.
    if not np.allclose(np.linalg.norm(q_emb,axis=1),1,atol=2e-3):
        raise ValueError('query embeddings are not L2 normalized')
    if not np.allclose(np.linalg.norm(g_emb,axis=1),1,atol=2e-3):
        raise ValueError('gallery embeddings are not L2 normalized')
    good_g=g_pid!=-1
    if not np.all(good_g):
        g_emb,g_pid,g_cam=g_emb[good_g],g_pid[good_g],g_cam[good_g]
    aps=[];rank1=[];rank5=[];rank10=[];valid=0
    for i in range(len(q_pid)):
        order=np.argsort(-(g_emb@q_emb[i]),kind='stable')
        keep=~((g_pid[order]==q_pid[i]) & (g_cam[order]==q_cam[i]))
        order=order[keep]
        hits=(g_pid[order]==q_pid[i])
        n=int(hits.sum())
        if n==0:continue
        valid+=1
        prec=np.cumsum(hits,dtype=np.float64)/np.arange(1,len(hits)+1,dtype=np.float64)
        aps.append(float((prec*hits).sum()/n))
        first=int(np.flatnonzero(hits)[0])
        rank1.append(first<1);rank5.append(first<5);rank10.append(first<10)
    if not valid:raise ValueError('No queries have cross-camera gallery positives')
    return {'valid_queries':valid,'rank1':float(np.mean(rank1)*100),
            'rank5':float(np.mean(rank5)*100),'rank10':float(np.mean(rank10)*100),
            'mAP':float(np.mean(aps)*100)}
