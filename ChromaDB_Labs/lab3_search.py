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

if collection.count() == 0:
    raise ValueError("The collection is empty.")


# Print search results
def print_results(question, results):

    print("\nQuestion:", question)

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (doc_id, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances),
        start=1
    ):

        similarity = 1 - distance

        print(f"\nRank: {rank}")
        print(f"ID: {doc_id}")
        print(f"Source: {metadata['source']}")
        print(f"Category: {metadata['category']}")
        print(f"Chunk ID: {metadata['chunk_id']}")
        print(f"Distance: {distance:.4f}")
        print(f"Similarity: {similarity:.4f}")
        print(f"Text: {document}")


# Semantic search
def search(question, top_k=3, category=None):

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype(np.float32)

    query_params = {
        "query_embeddings": query_embedding.tolist(),
        "n_results": min(top_k, collection.count()),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    # Optional metadata filtering
    if category is not None:

        query_params["where"] = {
            "category": category
        }

    results = collection.query(
        **query_params
    )

    return results


# Example 1: General semantic search
question = "What does RAG do?"

results = search(
    question,
    top_k=3
)

print("\n===== General Semantic Search =====")

print_results(question, results)


# Example 2: Metadata filtering
question = "What are the differences between IaaS and SaaS?"

results = search(
    question,
    top_k=3,
    category="cloud"
)

print("\n===== Metadata Filtering =====")

print_results(question, results)


# Example 3: Cybersecurity search
question = "How does multi-factor authentication improve security?"

results = search(
    question,
    top_k=2,
    category="security"
)

print("\n===== Cybersecurity Search =====")

print_results(question, results)