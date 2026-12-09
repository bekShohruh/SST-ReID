"""Usage: python examples/hello_world.py person.jpg"""
import sys
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import embed_image

model, device = load_pretrained('market1501')
feature = embed_image(model, sys.argv[1], device=device)
print('Shape:', feature.shape, 'First 8 values:', feature[:8])
