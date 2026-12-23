import numpy as np, pandas as pd, ollama

df = pd.read_csv("processed_movies.csv")
emb = np.load("movie_embeddings.npy")  # use your filename
assert len(df) == len(emb)
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

relevant = [
    "Random Hearts", "Closer", "2046", "Eternal Sunshine of the Spotless Mind",
    "Brokeback Mountain", "P.S. I Love You", "Revolutionary Road", "Her",
    "A Walk to Remember", "Leaving Las Vegas", "The Bridges of Madison County",
    "The Best of Me", "Two Lovers", "Blue Valentine", "Poetic Justice",
]
query = "Sad romantic movies about heartbreak"
task = "Given a movie request, retrieve movies that match its themes and emotional tone"
variants = {"baseline": query, "instruct": f"Instruct: {task}\nQuery:{query}"}

results = pd.DataFrame({"title": df["title"]})
for name, text in variants.items():
    q = np.array(ollama.embed(model="qwen3-embedding:0.6b", input=text)["embeddings"][0])
    scores = emb @ (q / np.linalg.norm(q))
    results[name] = pd.Series(scores).rank(ascending=False, method="first").astype(int)

found = results[results["title"].isin(relevant)].sort_values("baseline")
print(found.to_string(index=False))
for name in variants:
    print(name, "top 20:", (found[name] <= 20).sum(), "| top 50:", (found[name] <= 50).sum())

queries = [
    "Dark depressing gangster movies",
    "Space exploration and alien civilizations",
    "Psychological thrillers with plot twists",
    query,
]
for text in queries:
    q = np.array(ollama.embed(model="qwen3-embedding:0.6b",
                              input=f"Instruct: {task}\nQuery:{text}")["embeddings"][0])
    top = np.argsort(-(emb @ q))[:10]
    print(f"\n{text}")
    print(df["title"].iloc[top].to_string(index=False))

for title in ["The Bridges of Madison County", "2046", "Leaving Las Vegas"]:
    print("\n=====", title)
    print(df.loc[df["title"] == title, "movie_text"].iloc[0])