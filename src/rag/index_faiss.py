import faiss
import numpy as np

def build_faiss_index(embeddings):
    """
    Build FAISS index using cosine similarity.
    """
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    return index