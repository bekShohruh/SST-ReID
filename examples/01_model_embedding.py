"""Change the two arguments to your own locally trained checkpoint and pedestrian crop."""
import argparse
from sstreid_research.models import load_checkpoint,embed_image
p=argparse.ArgumentParser()
p.add_argument("--checkpoint",required=True)
p.add_argument("--image",required=True)
p.add_argument("--model",default="sst_full")
p.add_argument("--device",default="cpu")
a=p.parse_args()
network,info=load_checkpoint(a.checkpoint,a.model,device=a.device)
vec=embed_image(network,a.image,device=a.device)
print("Embedding shape:",vec.shape,"norm:",(vec@vec)**0.5,"checkpoint sha256:",info['checkpoint_sha256'])
