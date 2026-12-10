# pip install qdrant-client
# pip install sentence-transformers
# pip install fastembed
# pip install numpy
# pip install openai
# pip install python-dotenv
from qdrant_client import QdrantClient, models

# Create local persistent database
client = QdrantClient(
    path="./qdrant_db"
)

COLLECTION_NAME = "knowledge_base"

# Create collection
if not client.collection_exists(COLLECTION_NAME):

    client.create_collection(
        collection_name=COLLECTION_NAME,

        # Dense vector configuration
        vectors_config={
            "dense": models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        },

        # Sparse vector configuration
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )

    print("Collection created successfully.")

else:

    print("Collection already exists.")

# Display collections
collections = client.get_collections()

print("\nCollections:")

for collection in collections.collections:
    print(collection.name)

# Display collection information
info = client.get_collection(
    collection_name=COLLECTION_NAME
)

print("\nCollection Information:")
print(info)

# Count points
count = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count

print("\nPoint count:", count)

client.close()