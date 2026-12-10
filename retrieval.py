import ollama
import pandas as pd
import numpy as np

df = pd.read_csv("processed_movies.csv")
embeddings = np.load("movie_embeddings.npy")

embeddings = embeddings / np.linalg.norm(
    embeddings, axis=1, keepdims=True
)

def search_movies(query, top_k=10):
    response = ollama.embed(
        model = "qwen3-embedding:0.6b",
        input  = query
    )

    query_embedding = np.array(
        response["embeddings"][0],
        dtype=np.float32
    )

    query_embedding = query_embedding / np.linalg.norm(query_embedding)

    similarities = embeddings @ query_embedding
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = df.iloc[top_indices].copy()
    results["similarity"] = similarities[top_indices]

    return results

if __name__ == "__main__":

    results = search_movies("Dark depressing gangster movies")

    print(results[[
        "title",
        "genres",
        "similarity"
    ]].to_string(index=False))
