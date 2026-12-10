import faiss
import numpy as np

vectors = np.array([
    [1,1],
    [2,2],
    [3,3]
], dtype=np.float32)

index = faiss.IndexFlatL2(2)
index.add(vectors)

# Save index
faiss.write_index(index, "knowledge_base.faiss")

# Load index
loaded_index = faiss.read_index("knowledge_base.faiss")

print("Total vectors in loaded index:", loaded_index.ntotal)

query = np.array([
    [2,2]
], dtype=np.float32)

distances, indices = loaded_index.search(query, k=2)

print("Indices of nearest neighbors:", indices)
print("Distances to nearest neighbors:", distances)