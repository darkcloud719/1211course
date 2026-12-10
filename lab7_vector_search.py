import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Artificial intelligence is a field of computer science.",
    "Machine Learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks.",
    "Taipei is the capital of Taiwan.",
    "Python is a popular programming language.",
    "RAG combines retrieval and generation for question answering."
]

# Generate embeddings
embeddings = model.encode(
    documents,
    normalize_embeddings=True
).astype(np.float32)

print("Embeddings shape:", embeddings.shape)

# Create FAISS index
dimension = embeddings.shape[1] # Number of dimensions of the embeddings

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# User query
question = "What is machine learning?"

query_embedding = model.encode(
    [question],
    normalize_embeddings=True
).astype(np.float32)

# Search in the index
scores, indices = index.search(query_embedding, k=3) # Retrieve top 3 most similar documents

for score, idx in zip(scores[0], indices[0]):
    print("Document:", documents[idx])
    print("Score:", score)
    print("================")