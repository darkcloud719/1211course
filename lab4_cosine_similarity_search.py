import faiss
import numpy as np

vectors = np.array([
    [1,1],
    [2,2,],
    [1,0],
    [-1,-1]
], dtype=np.float32)

query = np.array([
    [1,1]
], dtype=np.float32)

# Normalize vectors
faiss.normalize_L2(vectors)
faiss.normalize_L2(query)

# Inner Product Index
index = faiss.IndexFlatIP(2)
index.add(vectors)

scores, indices = index.search(query, k=3)

print("Indices:", indices)
print("Scores:", scores)