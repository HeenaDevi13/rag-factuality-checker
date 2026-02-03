import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import re

def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text.strip())

def main():
    # Load index and data
    index = faiss.read_index("data/index.faiss")
    chunks = np.load("data/chunks.npy", allow_pickle=True)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    question = input("Ask a question: ").strip()

    # Retrieve evidence
    q_emb = model.encode([question]).astype("float32")
    D, I = index.search(q_emb, k=3)
    evidence = [chunks[i] for i in I[0]]

    # Generate answer using evidence
    generator = pipeline("text-generation", model="gpt2")

    prompt = (
        "Answer the question using ONLY the information below.\n\n"
        f"{chr(10).join(evidence)}\n\n"
        f"Question: {question}\nAnswer:"
    )

    generated = generator(prompt, max_new_tokens=80)[0]["generated_text"]
    answer = generated.split("Answer:")[-1].strip()

    print("\n🧠 Answer:\n")
    print(answer)

    # Factuality check
    print("\n🔍 Factuality Check:\n")
    ans_sentences = split_sentences(answer)
    ev_emb = model.encode(evidence)

    for sent in ans_sentences:
        s_emb = model.encode([sent])
        score = float(np.max(np.dot(s_emb, ev_emb.T)))
        label = "SUPPORTED" if score > 0.5 else "UNSUPPORTED"
        print(f"[{label}] {sent}")

if __name__ == "__main__":
    main()
