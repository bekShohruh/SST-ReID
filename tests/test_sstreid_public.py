import csv
from pathlib import Path
import numpy as np
from sstreid_research.metrics import evaluate_retrieval,cosine_similarity
from sstreid_research.compare import image_rows,generate
def test_retrieval_masking():
    q=np.array([[1.,0.]],dtype=np.float32)
    g=np.array([[1.,0.],[1.,0.],[0.6,0.8]],dtype=np.float32)
    z=evaluate_retrieval(q,[1],[0],g,[1,1,2],[0,1,1],max_rank=10)
    assert z['valid_queries']==1
    assert z['rank1']==100 and z['mAP']==100
def test_pid0_is_negative():
    q=np.array([[1.,0.]],dtype=np.float32)
    g=np.array([[1.,0.],[0.8,0.6]],dtype=np.float32)
    z=evaluate_retrieval(q,[1],[0],g,[0,1],[1,1],max_rank=10)
    assert z['rank1']==0 and z['rank5']==100 and abs(z['mAP']-50)<1e-5
def test_provenance_tables_and_output(tmp_path):
    assert len(image_rows())==6
    names=generate(tmp_path,draw=False)
    assert 'table_image_reid_3seed.csv' in names
    with (tmp_path/'table_image_reid_3seed.csv').open(encoding='utf-8') as f:
        rr=list(csv.DictReader(f))
    assert len(rr)==12
    assert any(r['dataset']=='Market-1501' and r['model']=='SST-ReID, no Transformer' and abs(float(r['rank1_mean'])-92.27)<.01 for r in rr)
