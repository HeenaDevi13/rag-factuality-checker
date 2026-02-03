import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def main():
    with open("data/knowledge.txt", "r", encoding="utf-8") as f:
        text = f.read()

    chunks = text.split("\n\n")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "data/index.faiss")
    np.save("data/chunks.npy", chunks)

    print("Documents indexed successfully!")

if __name__ == "__main__":
    main()
