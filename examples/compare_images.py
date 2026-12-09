"""Usage: python examples/compare_images.py person1.jpg person2.jpg"""
import sys
import numpy as np
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import embed_image

model, device = load_pretrained('market1501')
a,b = [embed_image(model,p,device=device) for p in sys.argv[1:3]]
print('Cosine similarity:', float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))))
