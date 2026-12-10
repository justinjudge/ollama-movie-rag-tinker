import numpy as np
import pandas as pd

embeddings = np.load("movie_embeddings.npy")
df = pd.read_csv("processed_movies.csv")

assert len(df) == len(embeddings), 'Row count mismatch'

query_index = 0

similarities = embeddings @ embeddings[query_index]
similarities[query_index] = -np.inf

top_indices = np.argsort(similarities)[-5:][::-1]

print("Original Movie:")
print(df.iloc[query_index]["movie_text"])

for idx in top_indices:
    print("\n" + "=" * 50)
    print(f"Index: {idx}")
    print(f"Similarity: {similarities[idx]:.4f}")
    print(df.iloc[idx]["movie_text"])
