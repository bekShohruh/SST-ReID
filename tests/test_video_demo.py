"""Camera-free tests of the example's nonbiometric association mechanics."""
import numpy as np
from sstreid_research.video_demo import SessionAppearanceMatcher, _iou, _nms, self_test


def test_basic_session_matching():
    self_test()


def test_iou_and_nms():
    a=(0,0,10,10); b=(1,1,11,11); c=(30,30,40,40)
    assert .65 < _iou(a,b) < .7
    assert _iou(a,c) == 0
    assert _nms([a,b,c],[.9,.8,.7],.4) == [0,2]


def test_low_similarity_creates_new_id():
    m = SessionAppearanceMatcher(cosine_threshold=.9)
    assert m.update([(0,0,30,60)],np.array([[1,0]],dtype='float32'),0) == [1]
    assert m.update([(0,0,30,60)],np.array([[0,1]],dtype='float32'),1) == [2]


def test_crop_embedding_api():
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    import torch
    from sstreid_research.video_demo import _extract_embeddings

    class FakeEncoder(torch.nn.Module):
        def forward(self, x):
            assert tuple(x.shape[1:]) == (3, 256, 128)
            return {"descriptor": torch.ones((len(x), 1280), device=x.device) / 1280 ** .5}

    synthetic = np.zeros((200, 160, 3), dtype=np.uint8)
    boxes, feats = _extract_embeddings(FakeEncoder(), synthetic, [(0, 0, 160, 200)], "cpu")
    assert boxes == [(0, 0, 160, 200)]
    assert feats.shape == (1, 1280)
    assert np.isclose(np.linalg.norm(feats[0]), 1, atol=1e-5)


def test_live_verification_requires_person_frames(monkeypatch):
    import sys
    from types import SimpleNamespace
    from sstreid_research import video_demo as demo
    import sstreid_research.models as models

    class Capture:
        def __init__(self, *args): self.remaining = 5
        def isOpened(self): return True
        def read(self):
            self.remaining -= 1
            return self.remaining >= 0, np.zeros((80, 40, 3), dtype=np.uint8)
        def release(self): pass

    cv = SimpleNamespace(VideoCapture=Capture, CAP_DSHOW=0, FONT_HERSHEY_SIMPLEX=0,
                         rectangle=lambda *a: None, putText=lambda *a: None)
    monkeypatch.setitem(sys.modules, 'cv2', cv)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setattr(models, 'load_checkpoint', lambda *a, **k: (object(), {'checkpoint_sha256':'mock'}))
    monkeypatch.setattr(demo, '_YoloDetector', lambda *a: SimpleNamespace(detect=lambda f: [(0,0,40,80)]))
    argv=['--source','mock.mp4','--checkpoint','mock.pt','--detector','yolo','--yolo-weights','mock.pt','--device','cpu','--no-display','--verify-live']
    monkeypatch.setattr(demo, '_extract_embeddings', lambda *a: ([], np.zeros((0,1280), np.float32)))
    assert demo.main(argv) == 2
    monkeypatch.setattr(demo, '_extract_embeddings', lambda *a: ([(0,0,40,80)], np.ones((1,1280), np.float32)/np.sqrt(1280)))
    assert demo.main(argv) == 0
