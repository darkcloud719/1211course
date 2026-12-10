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


# Generate embedding
def get_embedding(text):

    return model.encode(
        [text],
        normalize_embeddings=True
    ).astype(np.float32).tolist()


# ========================================
# 1. CREATE
# ========================================

print("\n===== CREATE =====")

document = "Docker is a containerization platform."

collection.add(
    ids=["docker-001"],
    documents=[document],
    embeddings=get_embedding(document),
    metadatas=[
        {
            "source": "docker.txt",
            "category": "cloud",
            "chunk_id": 0
        }
    ]
)

print("Document count:", collection.count())


# ========================================
# 2. READ
# ========================================

print("\n===== READ =====")

result = collection.get(
    ids=["docker-001"],
    include=[
        "documents",
        "metadatas"
    ]
)

print(result)


# ========================================
# 3. UPDATE
# ========================================

print("\n===== UPDATE =====")

updated_document = (
    "Docker is an open-source platform for "
    "building, packaging, and running containers."
)

collection.update(
    ids=["docker-001"],
    documents=[updated_document],
    embeddings=get_embedding(updated_document),
    metadatas=[
        {
            "source": "docker.txt",
            "category": "devops",
            "chunk_id": 0
        }
    ]
)

result = collection.get(
    ids=["docker-001"]
)

print(result)


# ========================================
# 4. UPSERT
# ========================================

print("\n===== UPSERT =====")

document = (
    "Kubernetes is a platform for managing "
    "containerized applications."
)

collection.upsert(
    ids=["kubernetes-001"],
    documents=[document],
    embeddings=get_embedding(document),
    metadatas=[
        {
            "source": "kubernetes.txt",
            "category": "devops",
            "chunk_id": 0
        }
    ]
)

print("Document count:", collection.count())


# ========================================
# 5. DELETE
# ========================================

print("\n===== DELETE =====")

collection.delete(
    ids=["docker-001"]
)

print("Document count:", collection.count())


# ========================================
# 6. PERSISTENCE
# ========================================

print("\n===== PERSISTENCE =====")

new_client = chromadb.PersistentClient(
    path="./chroma_db"
)

new_collection = new_client.get_collection(
    name="knowledge_base",
    embedding_function=None
)

print("Reloaded collection:", new_collection.name)
print("Document count:", new_collection.count())

results = new_collection.get(
    include=[
        "documents",
        "metadatas"
    ]
)

for doc_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):

    print("\nID:", doc_id)
    print("Document:", document)
    print("Metadata:", metadata)