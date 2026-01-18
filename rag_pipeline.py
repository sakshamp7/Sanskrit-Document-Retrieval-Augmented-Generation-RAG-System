from ingestion.loader import load_text
from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_text
from ingestion.embedder import embed
from retriever.faiss_index import build_faiss_index, search_index
from generator.google_llm import generate_answer


def run_rag(query, file_path):
    # 1. Load document
    if file_path.endswith(".pdf"):
        text = load_pdf(file_path)
    else:
        text = load_text(file_path)

    # 2. Chunking
    chunks = chunk_text(text)

    # 3. Embedding
    embeddings = embed(chunks)

    # 4. Build FAISS index
    index = build_faiss_index(embeddings)

    # 5. Retrieve relevant chunks
    top_chunks = search_index(index, query, chunks, top_k=5)

    # 6. Create context
    context = "\n".join(top_chunks)

    # 7. Generate answer using LLM
    raw_answer = generate_answer(context, query)

    # 8. Safe structured formatting
    try:
        sanskrit = raw_answer.split("Hindi:")[0].replace("Sanskrit:", "").strip()
        hindi = raw_answer.split("Hindi:")[1].split("English:")[0].strip()
        english = raw_answer.split("English:")[1].strip()
    except Exception:
        # Fallback if model format changes
        return raw_answer

    final_answer = f"""
📜 Answer from Sanskrit Document

🔹 Sanskrit:
{sanskrit}

🔹 Hindi:
{hindi}

🔹 English:
{english}
"""

    return final_answer
