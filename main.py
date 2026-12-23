import ollama
from retrieval import search_movies

def recommend_movies(query):
    movies = search_movies(query, top_k=15)

    context = ""

    for _, movie in movies.iterrows():
        context += (
            f"{movie['movie_text']}\n"
            f"Release Date: {movie['release_date']}\n"
            f"Rating: {movie['vote_average']}\n"
            f"Runtime: {movie['runtime']}\n"
            f"---\n"
        )
    
    prompt = f"""
        User request:
        {query}

        Available movies:
        {context}

        Recommend up to 5 movies from the available movies that best match the user's request.

        For each movie include:
        - Title and release year
        - Genres
        - Rating
        - A short explanation of why it matches the request

        Rank movies by relevance.
        Do not recommend movies outside the provided list.
        Do not invent movie details.
        If there are not enough good matches, recommend fewer.
        Avoid major spoilers.
        """
    
    response = ollama.chat(
        model = "qwen3:8b",
        messages = [
            {
                "role": "system",
                "content": "You are an expert movie recommender."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("Prompt tokens:", response["prompt_eval_count"])

    return response["message"]["content"]


while True:
    query = input("\nWhat kind of movie are you looking for?")

    if query.lower() == "exit":
        break
    
    print(recommend_movies(query))