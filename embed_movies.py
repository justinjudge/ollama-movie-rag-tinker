import ollama
import pandas as pd
import numpy as np

df = pd.read_csv("processed_movies.csv")

texts = df["movie_text"].tolist()

all_embeddings = []

batch_size = 32

for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]

    response = ollama.embed(
        model = "qwen3-embedding:0.6b",
        input = batch
    )

    all_embeddings.extend(response["embeddings"])

    print(f"Embeded {len(all_embeddings)}/{len(texts)} movies")

embeddings = np.array(all_embeddings, dtype=np.float32)

np.save("movie_embeddings.npy", embeddings)

print("Embedding shape:", embeddings.shape)
