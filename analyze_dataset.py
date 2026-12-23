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
    print("=" * titleLine)
    print("ROMANCE GENRE SELECTION: what romance movies do we have")
    print("=" * titleLine)

    romance_mask = genre_lists.apply(lambda genres: "Romance" in genres)
    romance_df = df[romance_mask].copy()
    romance_genres = genre_lists[romance_mask]

    print("\nGeneral Information")
    print("-" * titleLine)

    print(f"Number of romance movies: {len(romance_df)}")
    print(f"Percentage of all movies: {len(romance_df) / len(df) * 100:.2f}%")

    print("\nAll Romance Genre Combinations")
    print("-" * titleLine)

    romance_combinations = romance_genres.apply(", ".join)
    combination_counts = romance_combinations.value_counts()

    print(f"Unique combinations: {len(combination_counts)}")
    print(combination_counts.to_string())

    print("\nGenres Associated with Romance")
    print("-" * titleLine)

    associated_genres = romance_genres.explode()
    associated_genres = associated_genres[associated_genres != "Romance"]

    associated_counts = associated_genres.value_counts()

    print(associated_counts)

    print("\nRomance Keyword Analysis")
    print("-" * titleLine)

    # Convert keywords into lists
    keyword_lists = df["keywords"].fillna("").apply(
        lambda x: sorted(set(
            k.strip().lower() for k in x.split(",") if k.strip()
        ))
    )

    romance_keywords = keyword_lists[romance_mask]
    all_romance_keywords = romance_keywords.explode().dropna()

    print(f"Unique keywords: {all_romance_keywords.nunique()}")
    print(f"Movies without keywords: {(romance_keywords.str.len() == 0).sum()}")

    print("\nMost Common Romance Movie Keywords")
    print("-" * titleLine)

    keyword_counts = all_romance_keywords.value_counts()

    keyword_distribution = pd.DataFrame({
        "movie_count": keyword_counts,
        "percentage": (keyword_counts / len(romance_df) * 100).round(2)
    })

    print(keyword_distribution.head(30))

    print("\nRomance vs. Non-Romance Keywords")
    print("-" * titleLine)

    non_romance_keywords = keyword_lists[~romance_mask]
    non_romance_counts = non_romance_keywords.explode().dropna().value_counts()

    keyword_comparison = pd.DataFrame({
        "romance_count": keyword_counts,
        "non_romance_count": non_romance_counts
    }).fillna(0).astype(int)

    keyword_comparison["romance_pct"] = (
        keyword_comparison["romance_count"] / len(romance_df) * 100
    )

    keyword_comparison["non_romance_pct"] = (
        keyword_comparison["non_romance_count"] / (~romance_mask).sum() * 100
    )

    keyword_comparison["difference"] = (
        keyword_comparison["romance_pct"]
        - keyword_comparison["non_romance_pct"]
    )

    keyword_comparison = keyword_comparison.sort_values(
        "difference", ascending=False
    )

    print(keyword_comparison.head(30).round(2))

    print("\nRomance Keyword Outside Romance Genre")
    print("-" * titleLine)

    romance_keyword_mask = keyword_lists.apply(
        lambda keywords: "romance" in keywords
    )

    keyword_only_romance = df[romance_keyword_mask & ~romance_mask]

    print(f"Movies with Romance genre: {romance_mask.sum()}")
    print(f"Movies with romance keyword: {romance_keyword_mask.sum()}")
    print(f"Movies with both: {(romance_mask & romance_keyword_mask).sum()}")
    print(f"Movies with romance keyword but no Romance genre: {len(keyword_only_romance)}")

    print(keyword_only_romance[["title", "genres"]].head(20).to_string(index=False))

    print("\nEmotionally Relevant Romance Keywords")
    print("-" * titleLine)

    emotional_terms = {
        "Loss and Grief": [
            "death", "loss", "grief", "mourning", "widow"
        ],
        "Romantic Conflict": [
            "infidelity", "adultery", "jealousy", "betrayal"
        ],
        "Romantic Separation": [
            "breakup", "break up", "divorce", "separation",
            "heartbreak"
        ],
        "Unfulfilled Love": [
            "unrequited", "forbidden love", "lovesickness",
            "lost love", "secret love"
        ],
        "Tragedy": [
            "tragic", "tragedy", "terminal illness",
            "dying", "cancer"
        ],
        "Emotional Struggle": [
            "loneliness", "depression", "regret",
            "despair", "sorrow"
        ]
    }

    for category, terms in emotional_terms.items():
        print(f"\n{category}")
        print("-" * titleLine)

        matching_keywords = keyword_counts[
            keyword_counts.index.map(
                lambda keyword: any(
                    term in keyword for term in terms
                )
            )
        ]

        if matching_keywords.empty:
            print("No matching keywords found.")
        else:
            print(matching_keywords.to_string())

    print("\nRomantic Drama vs. Romantic Comedy")
    print("-" * titleLine)

    drama_mask = genre_lists.apply(
        lambda genres: "Drama" in genres
    )

    comedy_mask = genre_lists.apply(
        lambda genres: "Comedy" in genres
    )

    romantic_drama_mask = romance_mask & drama_mask & ~comedy_mask
    romantic_comedy_mask = romance_mask & comedy_mask & ~drama_mask

    drama_keywords = keyword_lists[romantic_drama_mask]
    comedy_keywords = keyword_lists[romantic_comedy_mask]

    print(f"Romantic dramas: {romantic_drama_mask.sum()}")
    print(f"Romantic comedies: {romantic_comedy_mask.sum()}")

    print("\nMost Common Romantic Drama Keywords")
    print("-" * titleLine)
    print(drama_keywords.explode().dropna().value_counts().head(30))

    print("\nMost Common Romantic Comedy Keywords")
    print("-" * titleLine)
    print(comedy_keywords.explode().dropna().value_counts().head(30))

    print("\n" + "=" * titleLine)
    print("SAD ROMANTIC MOVIE ANALYSIS")
    print("=" * titleLine)

    sadness_weights = {
        # Strong indicators
        "tragic love": 3,
        "loss of lover": 3,
        "death of lover": 3,
        "loss of husband": 3,
        "loss of wife": 3,
        "death of husband": 3,
        "death of wife": 3,
        "heartbreak": 3,
        "unrequited love": 3,

        # Moderate indicators
        "forbidden love": 2,
        "lovesickness": 2,
        "terminal illness": 2,
        "grief": 2,
        "widow": 2,
        "widower": 2,
        "tragic death": 2,
        "dying and death": 2,
        "depression": 2,

        # Weak indicators
        "divorce": 1,
        "infidelity": 1,
        "adultery": 1,
        "marital infidelity": 1,
        "jealousy": 1,
        "loneliness": 1,
        "regret": 1,
        "secret love": 1,
        "marriage crisis": 1,
        "extramarital affair": 1,
        "cancer": 1
    }

    sad_romance_df = df[romance_mask].copy()

    sad_romance_df["sad_keywords"] = keyword_lists[romance_mask].apply(
        lambda keywords: [
            k for k in keywords if k in sadness_weights
        ]
    )

    sad_romance_df["sadness_score"] = sad_romance_df["sad_keywords"].apply(
        lambda keywords: sum(sadness_weights[k] for k in keywords)
    )

    sad_romance_df["sad_keyword_count"] = (
        sad_romance_df["sad_keywords"].str.len()
    )

    print("\nSadness Score Distribution")
    print("-" * titleLine)

    score_counts = sad_romance_df["sadness_score"].value_counts().sort_index()

    score_distribution = pd.DataFrame({
        "movie_count": score_counts,
        "percentage": (score_counts / len(sad_romance_df) * 100).round(2)
    })

    print(score_distribution)

    print(f"\nAverage score: {sad_romance_df['sadness_score'].mean():.2f}")
    print(f"Maximum score: {sad_romance_df['sadness_score'].max()}")
    print(f"Movies with score > 0: {(sad_romance_df['sadness_score'] > 0).sum()}")
    print(f"Movies with score >= 3: {(sad_romance_df['sadness_score'] >= 3).sum()}")

    print("\nTop Potential Sad Romantic Movies")
    print("-" * titleLine)

    candidates = sad_romance_df[
        sad_romance_df["sadness_score"] >= 3
    ].sort_values(
        by=["sadness_score", "sad_keyword_count"],
        ascending=False
    )

    print(f"Total candidates: {len(candidates)}")

    columns = [
        "title",
        "genres",
        "sadness_score",
        "sad_keyword_count",
        "sad_keywords"
    ]

    print(candidates[columns].head(30).to_string(index=False))

    # Fourth, Does anything tell us that they are sad romantic 

if __name__ == "__main__":
    main()
