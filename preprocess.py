import pandas as pd
import json

df = pd.read_csv("tmdb_5000_movies.csv")

# print(df["keywords"][0])

def extract_names(value):
    if pd.isna(value):
        return ""
    
    items = json.loads(value)

    return ", ".join(item["name"] for item in items)

# print(extract_names(df["keywords"][0]))

df["genres"] = df["genres"].apply(extract_names)
df["keywords"] = df["keywords"].apply(extract_names)

# print(df["keywords"][:10])

df["overview"] = df["overview"].fillna("")
df["tagline"] = df["tagline"].fillna("")

def create_movie_text(row):
    return (
        f"Title: {row['title']}\n"
        f"Genres: {row['genres']}\n"
        f"Keywords: {row['keywords']}\n"
        f"Overview: {row['overview']}\n"
        f"Tagline: {row['tagline']}"
    )

df["movie_text"] = df.apply(create_movie_text, axis=1)

df.to_csv("processed_movies.csv", index=False)

print(df["movie_text"].iloc[0])
