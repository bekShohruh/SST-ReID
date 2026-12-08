"""Public inference API, preserving the canonical H13 model state_dict layout."""
from __future__ import annotations
from pathlib import Path
import hashlib

def build_model(name: str = "sst_full", num_classes: int = 751, *, pretrained_backbone: bool = False):
    """Build an untrained model. Set pretrained_backbone=True only for research training.

    No weights are distributed. Inference needs an actual trained checkpoint.
    """
    from torchvision import models as tvmodels
    from . import head_zoo
    from .reviewer_models import build_reviewer_model
    head_zoo.effb0 = lambda: tvmodels.efficientnet_b0(
        weights=(tvmodels.EfficientNet_B0_Weights.DEFAULT if pretrained_backbone else None)
    ).features
    return build_reviewer_model(name, num_classes)

def load_checkpoint(path: str | Path, model: str = "sst_full", *, device: str = "cpu",
                    expected_sha256: str | None = None):
    """Safely load only a locally trusted torch state dict, strictly matching model parameters."""
    import torch
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError("Checkpoint SHA-256 mismatch")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError("Expected a checkpoint dictionary")
    state = obj.get("model", obj.get("state_dict", obj))
    if not isinstance(state, dict):
        raise ValueError("Missing model state_dict")
    if all(str(k).startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    if all(str(k).startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    if "classifier.weight" not in state:
        raise ValueError("Cannot infer class dimension: classifier.weight missing")
    network = build_model(model, int(state["classifier.weight"].shape[0]))
    network.load_state_dict(state, strict=True)
    network.to(device).eval()
    return network, {"checkpoint_sha256": digest, "epoch": obj.get("epoch"), "seed": obj.get("seed")}

def preprocessing():
    """Exact Market-1501 evaluation transform of the recorded training scripts."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((256, 128), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def embed_image(network, path: str | Path, *, device: str = "cpu"):
    """Return L2-normalized descriptor for an RGB pedestrian crop."""
    from PIL import Image
    import torch
    with Image.open(path) as im:
        x = preprocessing()(im.convert("RGB")).unsqueeze(0).to(device)
    network.eval()
    with torch.inference_mode():
        return network(x)["descriptor"].float().cpu().numpy()[0]
