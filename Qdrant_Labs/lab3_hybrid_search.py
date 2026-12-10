from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

# ========================================
# Initialize models
# ========================================

dense_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

# ========================================
# Connect to Qdrant
# ========================================

client = QdrantClient(
    path="./qdrant_db"
)

COLLECTION_NAME = "knowledge_base"

# ========================================
# Generate Dense Query Vector
# ========================================

def get_dense_vector(question):

    return dense_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()


# ========================================
# Generate Sparse Query Vector
# ========================================

def get_sparse_vector(question):

    embedding = list(
        sparse_model.query_embed(question)
    )[0]

    return models.SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist()
    )


# ========================================
# Dense Search
# ========================================

def dense_search(question, top_k=3):

    query_vector = get_dense_vector(question)

    results = client.query_points(
        collection_name=COLLECTION_NAME,

        query=query_vector,

        using="dense",

        limit=top_k,

        with_payload=True
    ).points

    return results


# ========================================
# Sparse Search
# ========================================

def sparse_search(question, top_k=3):

    query_vector = get_sparse_vector(question)

    results = client.query_points(
        collection_name=COLLECTION_NAME,

        query=query_vector,

        using="sparse",

        limit=top_k,

        with_payload=True
    ).points

    return results


# ========================================
# Hybrid Search
# ========================================

def hybrid_search(question, top_k=3):

    dense_vector = get_dense_vector(question)

    sparse_vector = get_sparse_vector(question)

    results = client.query_points(

        collection_name=COLLECTION_NAME,

        prefetch=[

            # Dense retrieval
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=10
            ),

            # Sparse retrieval
            models.Prefetch(
                query=sparse_vector,
                using="sparse",
                limit=10
            )
        ],

        # Reciprocal Rank Fusion
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        limit=top_k,

        with_payload=True

    ).points

    return results


# ========================================
# Print Results
# ========================================

def print_results(title, results):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\nRank: {rank}")
        print(f"ID: {result.id}")
        print(f"Score: {result.score:.4f}")

        print(
            f"Source: "
            f"{result.payload['source']}"
        )

        print(
            f"Category: "
            f"{result.payload['category']}"
        )

        print(
            f"Text: "
            f"{result.payload['text']}"
        )


# ========================================
# Test Questions
# ========================================

questions = [
    "What does RAG do?",

    "What are the differences between IaaS and SaaS?",

    "How does multi-factor authentication improve security?",

    "What technology manages containers?"
]

for question in questions:

    print("\n\nQuestion:", question)

    dense_results = dense_search(question)

    sparse_results = sparse_search(question)

    hybrid_results = hybrid_search(question)

    print_results(
        "Dense Search",
        dense_results
    )

    print_results(
        "Sparse Search",
        sparse_results
    )

    print_results(
        "Hybrid Search",
        hybrid_results
    )

client.close()