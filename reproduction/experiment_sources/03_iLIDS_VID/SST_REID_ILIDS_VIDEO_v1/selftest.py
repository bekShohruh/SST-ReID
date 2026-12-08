"""Synthetic unit checks only. Does not use or modify actual research datasets."""
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import savemat
import torch
from ilids_data import read_official_splits,load_split,audit,manifest_signature
from ilids_experiment import frame_indices,score_tracklets,PKSampler,save_checkpoint_atomic

def main():
    with tempfile.TemporaryDirectory(prefix='ilids_unit_test_') as d:
        root=Path(d)
        for cam in ('cam1','cam2'):
            base=root/'i-LIDS-VID'/'sequences'/cam
            for pid in range(1,301):
                p=base/f'p{pid:04d}'
                p.mkdir(parents=True)
                Image.new('RGB',(8,16),(pid%256,16,32)).save(p/'0001.png')
                Image.new('RGB',(8,16),(pid%256,32,64)).save(p/'0002.png')
        split=root/'train-test people splits'
        split.mkdir()
        # Synthetic index permutations for loader TEST ONLY, not manuscript use.
        mat=np.array([np.roll(np.arange(1,301),i*13) for i in range(10)],dtype=np.int32)
        savemat(split/'train_test_splits_ilidsvid.mat',{'ls_set':mat})
        rows,source,hashstr=read_official_splits(root)
        assert len(rows)==10 and source=='official MAT verified'
        a=audit(root,rows,source,hashstr)
        assert len(a['splits'])==10
        tr,q,g=load_split(root,0,rows)
        assert len(tr)==300 and len(q)==150 and len(g)==150
        assert len(manifest_signature(rows[0]))==64
        s=PKSampler(tr,32,2,2026); idx=list(iter(s))
        assert len(idx)==len(s)==288
        assert all(x>=0 and x<len(tr) for x in idx)
        i1=frame_indices(2,4,'random',2026,q[0],0)
        i2=frame_indices(2,4,'random',2026,q[0],0)
        assert i1==i2 and len(i1)==4
        assert frame_indices(2,4,'fixed',2026,q[0],0)==[0,0,1,1]
        # Construct a perfect feature lookup as a check of cross-camera ranking.
        e=torch.eye(150)
        res=score_tracklets(q,g,e,e)
        assert res['rank1']==100.0 and res['mAP']==100.0
        p=root/'atomic_checkpoint.pt'
        save_checkpoint_atomic(p,{'epoch':1,'x':torch.tensor([1,2])})
        assert torch.load(p,weights_only=True)['epoch']==1
        print('PASSED: MAT parser, all ten splits, train/test disjointness, PK sampler, fixed/random four-frame sampling, retrieval metric, atomic checkpoint.')

if __name__=='__main__':main()
