import faiss

index = faiss.read_index("knowledge_index.faiss")

print("vector count:", index.ntotal)
print("dimension:", index.d)

for i in range(index.ntotal):
    # print(f"index {i}, vector: {index.reconstruct(i)}")
    vector = index.reconstruct(i)
    print(f"index {i}, vector: {vector[:10]}...")