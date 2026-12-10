import faiss
import numpy as np

vectors = np.array([
    [1,1],
    [2,2],
    [3,3],
    [8,8],
    [9,9]
], dtype=np.float32)

index = faiss.IndexFlatL2(2)
index.add(vectors)

query = np.array([
    [2,2]
], dtype=np.float32)

k = 3

distances, indices = index.search(query, k)

print("Indices:", indices)
print("Distances:", distances)

for i in indices[0]:
    print("Vector:", vectors[i])


