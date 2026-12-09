"""Load local, checksum-verified SST-ReID weights from a repository checkout."""
import json
from pathlib import Path
from .models import load_checkpoint, embed_image


def load_pretrained(name='market1501', device='auto', model_dir=None):
    import torch
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    root = Path(model_dir) if model_dir else Path(__file__).resolve().parents[2] / 'models' / 'pretrained'
    registry = json.loads((root / 'model_registry.json').read_text(encoding='utf-8'))
    entry = registry[name]
    model, _ = load_checkpoint(root / entry['file'], model=entry['variant'], device=device,
                               expected_sha256=entry['sha256'])
    return model, device
