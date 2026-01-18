import faiss
import numpy as np
from ingestion.loader import load_documents
from ingestion.chunker import chunk_text
from ingestion.embedder import embed

text = load_documents()
chunks = chunk_text(text)
embeddings = embed(chunks)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
faiss.normalize_L2(embeddings)
index.add(embeddings)

def retrieve(query, top_k=8):
    q_emb = embed([query])
    faiss.normalize_L2(q_emb)
    scores, ids = index.search(q_emb, top_k)
    return [chunks[i] for i in ids[0]]
