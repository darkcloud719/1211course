# pip install chromadb numpy sentence-transformers openai python-dotenv
# py 3.11 up

import chromadb

# Create a local persisten database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create a collection
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=None,
    configuration={
        "hnsw":{
            "space": "cosine"
        }
    }
)

# Display collection information
print("Collection name:", collection.name)
print("Document count:", collection.count())

# List all collections
collections = client.list_collections()

for item in collections:
    print("Collection:", item.name)