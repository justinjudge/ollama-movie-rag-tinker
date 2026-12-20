import pandas as pd

df = pd.read_csv("processed_movies.csv")

print("DATASET OVERVIEW")
print("=" * 60)

print(f"Number of movies: {len(df)}")
print(f"Number of columns: {len(df.columns)}")
print(f"Unique movie IDs: {df['id'].nunique()}")
print(f"Unique movie titles: {df['title'].nunique()}")
print(f"Duplicate movie IDs: {df['id'].duplicated().sum()}")

print("\nColumn data types:")
print(df.dtypes)

print("\nMissing values:")
missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": df.isna().mean() * 100
})

print(missing.round(2))

print("\nGENRE DISTRIBUTION")
print("=" * 50)

def split_tags(value):
    if pd.isna(value):
        return []

    return [
        tag.strip()
        for tag in str(value).split(",")
        if tag.strip()
    ]

genre_counts = (
    df["genres"]
    .apply(split_tags)
    .explode()
    .dropna()
    .value_counts()
)

print(genre_counts)
