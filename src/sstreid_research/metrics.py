"""Strict single-query Re-ID retrieval metrics, based on the public research evaluator.

Match criteria: positive PID and different camera; PID=-1 junk removed;
PID=0 retained as a distractor; same-PID/same-camera comparisons removed.
No pair-level threshold classification is used for retrieval scores.
"""
from __future__ import annotations
import numpy as np

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Expected N×D and M×D descriptor arrays")
    return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)) @ \
        (b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)).T

def evaluate_retrieval(query_embeddings, query_ids, query_cameras,
                       gallery_embeddings, gallery_ids, gallery_cameras,
                       *, max_rank: int = 20):
    q=np.asarray(query_embeddings,dtype=np.float32)
    g=np.asarray(gallery_embeddings,dtype=np.float32)
    qp=np.asarray(query_ids);qc=np.asarray(query_cameras)
    gp=np.asarray(gallery_ids);gc=np.asarray(gallery_cameras)
    if q.ndim!=2 or g.ndim!=2 or q.shape[1]!=g.shape[1]:
        raise ValueError("Invalid embeddings shape")
    if not (len(q)==len(qp)==len(qc) and len(g)==len(gp)==len(gc)):
        raise ValueError("IDs/cameras must match embedding counts")
    if not np.allclose(np.linalg.norm(q,axis=1),1,atol=2e-3) or not np.allclose(np.linalg.norm(g,axis=1),1,atol=2e-3):
        raise ValueError("Embeddings must be L2 normalized")
    keep=gp!=-1
    g,gp,gc=g[keep],gp[keep],gc[keep]
    aps=[]; cmcs=[]; valid=0
    for i in range(len(q)):
        order=np.argsort(-(g@q[i]),kind="stable")
        # Ignore same identity from same camera according to the benchmark protocol.
        order=order[~((gp[order]==qp[i]) & (gc[order]==qc[i]))]
        hits=(gp[order]==qp[i]); n=int(hits.sum())
        if n==0:continue
        valid+=1
        prec=np.cumsum(hits,dtype=np.float64)/np.arange(1,len(hits)+1,dtype=np.float64)
        aps.append(float((prec*hits).sum()/n))
        cmc=np.zeros(max_rank,dtype=np.float64)
        first=int(np.flatnonzero(hits)[0])
        if first<max_rank:cmc[first:]=1.0
        cmcs.append(cmc)
    if not valid:raise ValueError("No valid cross-camera positive queries")
    cmc=np.mean(cmcs,axis=0)*100.0
    def at(k):return float(cmc[k-1]) if k<=max_rank else None
    return {"valid_queries":valid,"rank1":at(1),"rank5":at(5),"rank10":at(10),
            "mAP":float(np.mean(aps)*100),"cmc_rank":list(range(1,max_rank+1)),
            "cmc_percent":cmc.tolist(),"protocol":"single-query cross-camera retrieval; no re-ranking"}
