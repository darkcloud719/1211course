import faiss
import numpy as np

vectors = np.array([
    [1,1],
    [2,2],
    [3,3]
], dtype=np.float32)

ids = np.array([
    101, 102, 103
], dtype=np.int64)

# Create index with custom ID support
index = faiss.IndexIDMap(
    faiss.IndexFlatL2(2)
)

# Add vectors with IDs
index.add_with_ids(vectors, ids)

query = np.array([
    [2,2]
], dtype=np.float32)

distances, indices = index.search(query, k=1)

print("Before deletion:", indices)
print("Total:", index.ntotal)

# Remove vector ID 102
index.remove_ids(np.array([102], dtype=np.int64))

distances, indices = index.search(query, k=1)

print("After deletion:", indices)
print("Total:", index.ntotal)