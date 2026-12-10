import chromadb
import numpy as np

from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="knowledge_base",
    embedding_function=None
)

# Document IDs
ids = [
    "ai-001",
    "ai-002",
    "cloud-001",
    "cloud-002",
    "security-001",
    "security-002"
]

# Documents
documents = [
    "RAG combines information retrieval with large language models.",
    "Machine learning enables computers to learn from data.",
    "IaaS provides virtual machines, storage, and networking resources.",
    "SaaS delivers software applications over the internet.",
    "Multi-factor authentication improves security by requiring multiple verification factors.",
    "Firewalls protect networks by controlling incoming and outgoing traffic."
]

# Metadata
metadatas = [
    {
        "source": "ai.txt",
        "category": "ai",
        "chunk_id": 0
    },
    {
        "source": "ai.txt",
        "category": "ai",
        "chunk_id": 1
    },
    {
        "source": "cloud.txt",
        "category": "cloud",
        "chunk_id": 0
    },
    {
        "source": "cloud.txt",
        "category": "cloud",
        "chunk_id": 1
    },
    {
        "source": "security.txt",
        "category": "security",
        "chunk_id": 0
    },
    {
        "source": "security.txt",
        "category": "security",
        "chunk_id": 1
    }
]

# Generate embeddings
embeddings = model.encode(
    documents,
    normalize_embeddings=True
).astype(np.float32)

print("Embedding shape:", embeddings.shape)

# Add data to ChromaDB
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("Document count:", collection.count())

# Retrieve all documents
results = collection.get(
    include=[
        "documents",
        "metadatas",
        "embeddings"
    ]
)

for i, doc_id in enumerate(results["ids"]):

    print("\nID:", doc_id)
    print("Document:", results["documents"][i])
    print("Metadata:", results["metadatas"][i])

    vector = results["embeddings"][i]

    print("Vector dimension:", len(vector))
    print("Vector:", vector[:10], "...")