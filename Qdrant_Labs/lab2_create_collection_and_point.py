import numpy as np

from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding


# ========================================
# Initialize models
# ========================================

# Dense embedding model: 384 dimensions
dense_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Sparse embedding model: BM25
sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)


# ========================================
# Connect to local persistent Qdrant
# ========================================

client = QdrantClient(
    path="./qdrant_db"
)

COLLECTION_NAME = "knowledge_base"


# ========================================
# Documents
# ========================================

documents = [
    "RAG combines information retrieval with large language models.",
    "Machine learning enables computers to learn from data.",
    "IaaS provides virtual machines, storage, and networking resources.",
    "SaaS delivers software applications over the internet.",
    "Multi-factor authentication improves security by requiring multiple verification factors.",
    "Firewalls protect networks by controlling incoming and outgoing traffic.",
    "Docker is a platform for building and running containers.",
    "Kubernetes manages containerized applications."
]


# ========================================
# Metadata
# ========================================

metadatas = [
    {"source": "ai.txt", "category": "ai", "chunk_id": 0},
    {"source": "ai.txt", "category": "ai", "chunk_id": 1},
    {"source": "cloud.txt", "category": "cloud", "chunk_id": 0},
    {"source": "cloud.txt", "category": "cloud", "chunk_id": 1},
    {"source": "security.txt", "category": "security", "chunk_id": 0},
    {"source": "security.txt", "category": "security", "chunk_id": 1},
    {"source": "devops.txt", "category": "devops", "chunk_id": 0},
    {"source": "devops.txt", "category": "devops", "chunk_id": 1}
]

if len(documents) != len(metadatas):
    raise ValueError(
        "The number of documents and metadata entries must match."
    )


# ========================================
# Generate Dense Embeddings
# ========================================

dense_embeddings = np.array(
    list(dense_model.embed(documents)),
    dtype=np.float32
)

print("Dense embedding shape:", dense_embeddings.shape)


# ========================================
# Generate Sparse Embeddings
# ========================================

sparse_embeddings = list(
    sparse_model.embed(documents)
)

print("Sparse embedding count:", len(sparse_embeddings))


# ========================================
# Create collection if it does not exist
# ========================================

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_embeddings.shape[1],
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams()
        }
    )

    print(f"Collection '{COLLECTION_NAME}' created.")
else:
    print(f"Collection '{COLLECTION_NAME}' already exists.")


# ========================================
# Create Qdrant Points
# ========================================

points = []

for i, document in enumerate(documents):
    sparse_embedding = sparse_embeddings[i]

    point = models.PointStruct(
        id=i + 1,
        vector={
            "dense": dense_embeddings[i].tolist(),
            "sparse": models.SparseVector(
                indices=sparse_embedding.indices.tolist(),
                values=sparse_embedding.values.tolist()
            )
        },
        payload={
            "text": document,
            "source": metadatas[i]["source"],
            "category": metadatas[i]["category"],
            "chunk_id": metadatas[i]["chunk_id"]
        }
    )

    points.append(point)


# ========================================
# Insert or update points
# ========================================

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

print("\nPoints inserted or updated successfully.")

count_result = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
)

print("Point count:", count_result.count)


# ========================================
# Retrieve a specific point
# ========================================

results = client.retrieve(
    collection_name=COLLECTION_NAME,
    ids=[1],
    with_payload=True,
    with_vectors=True
)

for point in results:
    print("\n===== Retrieved Point =====")
    print("Point ID:", point.id)
    print("Payload:", point.payload)

    dense_vector = point.vector["dense"]
    sparse_vector = point.vector["sparse"]

    print("First 10 dense values:", dense_vector[:10], "...")
    print("Sparse vector:", sparse_vector)


# ========================================
# Filter points by payload
# ========================================

records, next_offset = client.scroll(
    collection_name=COLLECTION_NAME,
    scroll_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value="cloud")
            )
        ]
    ),
    limit=10,
    with_payload=True,
    with_vectors=False
)

print("\n===== Cloud Documents =====")

for record in records:
    print("\nID:", record.id)
    print("Text:", record.payload["text"])
    print("Source:", record.payload["source"])
    print("Chunk ID:", record.payload["chunk_id"])


client.close()