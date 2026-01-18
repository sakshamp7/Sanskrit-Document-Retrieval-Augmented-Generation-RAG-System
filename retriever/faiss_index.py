import faiss
import numpy as np
from ingestion.embedder import embed

def build_faiss_index(embeddings):
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def search_index(index, query, chunks, top_k=5):
    q_emb = embed([query]).astype("float32")
    faiss.normalize_L2(q_emb)

    scores, ids = index.search(q_emb, top_k)
    return [chunks[i] for i in ids[0]]
