"""SST-ReID checkpoint-compatible academic research utilities.

The distribution does not bundle trained weights or surveillance datasets.
"""
__version__ = "0.1.0rc1"
from .metrics import evaluate_retrieval, cosine_similarity
__all__ = ["__version__", "evaluate_retrieval", "cosine_similarity"]
