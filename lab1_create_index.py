import numpy as np
import faiss

vectors = np.array([
    [1.0,2.0,3.0],
    [2.0,3.0,4.0],
    [3.0,4.0,5.0],
    [4.0,5.0,6.0],
    [5.0,6.0,7.0]
], dtype=np.float32)

dimension = 3

# Create FAISS index
index = faiss.IndexFlatL2(dimension)

# Add vectors
index.add(vectors)

print("Dimension of the index:", index.d)
print("Total number of vectors in the index:", index.ntotal)
print("Is trained:", index.is_trained)

