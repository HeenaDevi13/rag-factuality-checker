import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    # Load saved index and chunks
    index = faiss.read_index("data/index.faiss")
    chunks = np.load("data/chunks.npy", allow_pickle=True)

    # Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Ask user a question
    query = input("Ask a question: ").strip()

    # Convert question to embedding
    q_emb = model.encode([query]).astype("float32")

    # Search for best matching chunks
    D, I = index.search(q_emb, k=3)

    print("\n✅ Top Evidence Found:\n")
    for rank, idx in enumerate(I[0], start=1):
        print(f"[{rank}] {chunks[idx]}\n")

if __name__ == "__main__":
    main()
