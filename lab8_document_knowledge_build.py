import faiss
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

def split_text(text, chunk_size=300, overlap=50):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")

    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):

        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

        if i + chunk_size >= len(text):
            break

    return chunks

# model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
metadata = []


# Load local files
for file in sorted(Path("documents").glob("*.txt")):

    text = file.read_text(encoding="utf-8").strip()

    chunks = split_text(text)

    for chunk_id, chunk in enumerate(chunks):

        documents.append(chunk)

        metadata.append({
            "source": file.name,
            "chunk_id": chunk_id,
            "text": chunk
        })


if not documents:
    raise ValueError("No documents found in the 'documents' directory.")

# Generate embeddings for each document chunk
embeddings = model.encode(
    documents,
    normalize_embeddings=True
).astype(np.float32)


# Create FAISS index
index = faiss.IndexFlatIP(embeddings.shape[1])

index.add(embeddings)

# Save the FAISS index to a file
faiss.write_index(index, "knowledge_index.faiss")

# Save the metadata to a JSON file
with open("metadata.json", "w", encoding="utf-8") as f:

    json.dump(
        metadata,
        f,
        ensure_ascii=False,
        indent=4
    )

print("Total chunks processed:", len(documents))
print("Total vectors in the FAISS index:", index.ntotal)

