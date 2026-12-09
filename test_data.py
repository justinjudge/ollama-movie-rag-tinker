import numpy as np

embeddings = np.load("movie_embeddings.npy")

print("Shape:", embeddings.shape)
print("Data type:", embeddings.dtype)
print("Dimensions:", embeddings.ndim)
print("Total elements:", embeddings.size)

print("\nFirst 5 entries:")
print(embeddings[:5])

assert np.isfinite(embeddings).all(), "Found NaN or Inf values"

norms = np.linalg.norm(embeddings, axis=1)
print("\nZero vectors:", np.sum(norms == 0))
print("Average vector norm:", norms.mean())

unique = np.unique(embeddings, axis=0)
print("Unique embeddings:", len(unique))
print("Duplicate embeddings:", len(embeddings) - len(unique))
