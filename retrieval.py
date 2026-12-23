import ollama
import pandas as pd
import numpy as np

df = pd.read_csv("processed_movies.csv")
embeddings = np.load("movie_embeddings.npy")

embeddings = embeddings / np.linalg.norm(
    embeddings, axis=1, keepdims=True
)

TASK = "Given a movie request, retrieve movies that match its themes and emotional tone"

def search_movies(query, top_k=10):
    response = ollama.embed(
        model = "qwen3-embedding:0.6b",
        input = f"Instruct: {TASK}\nQuery:{query}"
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

    print("Prompt tokens:", response["prompt_eval_count"])

    return results

if __name__ == "__main__":

    queries = [
        "Dark depressing gangster movies",
        "Space exploration and alien civilizations",
        "Psychological thrillers with plot twists",
        "Sad romantic movies about heartbreak",
        "Funny lighthearted animated movies",
        "Movies about artificial intelligence and robots"
    ]

    for query in queries:
        print(f"\nQuery: {query}")

        results = search_movies(query, top_k=5)

        print(results[[
            "title",
            "genres",
            "similarity"
        ]].to_string(index=False))
