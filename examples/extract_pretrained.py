"""Extract a descriptor from an already cropped pedestrian image."""
import argparse
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import embed_image

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image')
    p.add_argument('--model',default='market1501')
    args = p.parse_args()
    model, device = load_pretrained(args.model)
    feature = embed_image(model,args.image,device=device)
    print(feature.shape, feature[:8])
