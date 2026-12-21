import pandas as pd

def main():
    df = pd.read_csv("processed_movies.csv")
    titleLine = 60

    # First, General Porfile of Data
    print("=" * titleLine)
    print("DATASET INFORMATION: general profile of data")
    print("=" * titleLine)

    print("General Size")
    print("-" * titleLine)
    print(f"Number of movies: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")
    print(f"Unique movie IDs: {df['id'].nunique()}")
    print(f"Unique movie titles: {df['title'].nunique()}")
    print(f"Duplicate movie IDs: {df['id'].duplicated().sum()}")

    print("\nColunms and their data types")
    print("-" * titleLine)
    print(f"Number of colunms: {len(df.dtypes)}")
    print(df.dtypes)

    print("\nMissing values")
    print("-" * titleLine)
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100
    })
    print(missing.round(2))

    # Second, Genre Analysis, What types of movies are in our dataset?
    print("=" * titleLine)
    print("GENRE DISTRIBUTION: what type of movies do we have")
    print("=" * titleLine)

    genre_lists = df["genres"].fillna("").apply(
        lambda x: sorted(set(g.strip() for g in x.split(",") if g.strip()))
    )

    all_genres = genre_lists.explode().dropna()

    print("Unique Genres")
    print("-" * titleLine)
    print(f"Number of unique genres: {all_genres.nunique()}")
    print(", ".join(sorted(all_genres.unique())))

    print("\nGenre Distribution")
    print("-" * titleLine)
    genre_counts = all_genres.value_counts()

    genre_distribution = pd.DataFrame({
        "movie_count": genre_counts,
        "percentage": (genre_counts / len(df) * 100).round(2)
    })

    print(genre_distribution)

    print("\nMost Common Genre Combinations")
    print("-" * titleLine)
    genre_combinations = genre_lists.apply(", ".join)
    genre_combinations = genre_combinations[genre_combinations != ""]

    print(genre_combinations.value_counts().head(15))

    print("\nNumber of Genres per Movie")
    print("-" * titleLine)
    genres_per_movie = genre_lists.str.len()

    print(genres_per_movie.value_counts().sort_index())

    print(f"\nAverage genres per movie: {genres_per_movie.mean():.2f}")
    print(f"Maximum genres per movie: {genres_per_movie.max()}")
    print(f"Movies without genres: {(genres_per_movie == 0).sum()}")

    # Third, See if we can find any sad romantic movies

    # Fourth, Does anything tell us that they are sad romantic 

if __name__ == "__main__":
    main()
