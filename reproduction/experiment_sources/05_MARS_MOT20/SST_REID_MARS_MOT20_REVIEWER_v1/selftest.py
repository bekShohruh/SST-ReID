"""Offline synthetic tests; no user data or external downloads."""
import tempfile,csv
from pathlib import Path
import numpy as np
from scipy.io import savemat
from PIL import Image
from mars_audit import audit_mars
from mot20_manifest import audit
from mot20_transfer import score

def go():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        mars=root/'mars';info=mars/'info';info.mkdir(parents=True)
        names=['0001C1_0001.jpg','0002C1_0002.jpg','0001C2_0003.jpg','0002C2_0004.jpg','-001C1_0005.jpg']
        (info/'test_name.txt').write_text('\n'.join(names)+'\n')
        savemat(info/'tracks_test_info.mat',{'track_test_info':np.array([[1,1,1,1],[2,2,2,1],[3,3,1,2],[4,4,2,2],[5,5,-1,1]],dtype=int)})
        savemat(info/'tracks_train_info.mat',{'track_train_info':np.zeros((0,4),dtype=int)})
        savemat(info/'query_IDX.mat',{'query_IDX':np.array([[1,2]],dtype=int)})
        mr=audit_mars(mars,root/'mars_results')
        assert mr['gallery_exclusive_usable_nonjunk']==2
        assert mr['gallery_inclusive_usable_nonjunk']==4
        assert mr['exclusive_valid_queries']==2
        p=root/'crop';p.mkdir()
        pics=[]
        for i in range(4):
            f=p/f'{i}.png';Image.new('RGB',(16,32),(i*55,12,24)).save(f);pics.append(f)
        qfile=root/'query.csv';gfile=root/'gallery.csv'
        fields=['path','pid','frame','sequence','source']
        with qfile.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerow(dict(path=str(pics[0]),pid='1',frame=1,sequence='MOT20-01',source='GT'))
            w.writerow(dict(path=str(pics[1]),pid='2',frame=6,sequence='MOT20-01',source='GT'))
        with gfile.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerow(dict(path=str(pics[2]),pid='1',frame=101,sequence='MOT20-01',source='GT'))
            w.writerow(dict(path=str(pics[3]),pid='2',frame=106,sequence='MOT20-01',source='GT'))
        ar=audit(qfile,gfile,None,root/'mot20_results')
        assert ar['protocol_valid_for_retrieval'],ar
        data=__import__('json').loads((root/'mot20_results'/'resolved_locked_manifests.json').read_text())
        q,g=data['query'],data['gallery']
        qm=np.asarray([[1.,0.],[0.,1.]],dtype='float32');gm=np.asarray([[1.,0.],[0.,1.]],dtype='float32')
        metrics,per,ranks,cmc=score(q,g,qm,gm)
        assert metrics['rank1']==100.0 and metrics['mAP']==100.0,metrics
        # Canary: leakage must cause failure, not filtering or falsely perfect accuracy.
        with gfile.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writerow(dict(path=str(pics[0]),pid='1',frame=1,sequence='MOT20-01',source='GT'))
        bad=audit(qfile,gfile,None,root/'bad_results')
        assert not bad['protocol_valid_for_retrieval'] and bad['counts']['identical_byte_overlaps']>0
        print('\nSELFTEST PASS: MARS query-exclusive counts; MOT20 strict audit; cosine R1/mAP; duplicate leakage canary.')
if __name__=='__main__':go()
