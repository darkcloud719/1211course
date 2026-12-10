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

queries = np.array([
    [1.1,1.1],
    [3.1,3.1],
    [9.1,9.1]
], dtype=np.float32)

distances, indices = index.search(queries, 2)

for i, query in enumerate(queries):
    print("Query:", query)
    print("Indices:", indices[i])
    print("Distances:", distances[i])
    print("============================")