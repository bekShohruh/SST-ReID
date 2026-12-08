from __future__ import annotations
import torch
from market_reviewer_train import batch_hard_cosine_triplet


def test_loss(device):
    dev = torch.device(device)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device=dev)
    for dtype in (torch.float32, torch.float16):
        a = torch.randn(8, 16, device=dev, dtype=dtype, requires_grad=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=True):
            loss = batch_hard_cosine_triplet(a, labels, 0.3)
        print(f"device={device} desc={dtype} loss_dtype={loss.dtype} value={loss.item():.6f}")
        assert loss.dtype == torch.float32, "Triplet loss must compute in FP32"
        assert torch.isfinite(loss), "Triplet loss is not finite"
        loss.backward()
        assert a.grad is not None and torch.isfinite(a.grad).all(), "Gradient failure"


if __name__ == '__main__':
    test_loss('cpu')
    if torch.cuda.is_available():
        test_loss('cuda')
    print('AMP_TRIPLET_UNIT_TEST_PASSED')
