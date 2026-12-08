"""Synthetic descriptor demonstration, not a pretrained model or benchmark result."""
import numpy as np
from sstreid_research.metrics import cosine_similarity,evaluate_retrieval
q=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
g=np.array([[1.,0.],[0.70710677,0.70710677],[0.,1.]],dtype=np.float32)
print("Cosine similarity:\n",cosine_similarity(q,g))
print(evaluate_retrieval(q,[101,202],[0,0],g,[101,999,202],[1,1,1]))
