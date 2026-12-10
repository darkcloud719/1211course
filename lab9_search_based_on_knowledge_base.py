import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("knowledge_index.faiss")

with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

questions = [
    "What does RAG do?",
    "What are the differences between IaaS and SaaS?",
    "How does multi-factor authentication improve security?"
]

query_embeddings = model.encode(
    questions,
    normalize_embeddings=True
).astype(np.float32)

if index.ntotal == 0:
    raise ValueError("The FAISS index is empty.")

top_k = min(3, index.ntotal)

scores, indices = index.search(query_embeddings, top_k)

for question_id, question in enumerate(questions):
    print(f"Question: {question}")

    for rank, (score, idx) in enumerate(zip(scores[question_id], indices[question_id]), start=1):

        result = metadata[int(idx)]

        print(f"\nRank: {rank}")
        print(f"Source: {result['source']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Score: {float(score):.4f}")
        print(f"Text: {result['text']}")
