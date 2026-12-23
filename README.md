# ollama movie rag tinker

# Prerequisites

Donwload movie dataset `tmdb_5000_movies.csv`

https://huggingface.co/datasets/adeel10/tmdb-movies/tree/main

Install Ollama:

https://docs.ollama.com/quickstart#run-a-model-locally

Download models:
```
ollanm pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

Install python library:
```
pip install ollama
pip install pandas
pip install numpy
```

TODO: Create requirements.txt for ease

# Run

Handle Preprocessing
```
python preprocess.py
```

Create Embeddings
```
python embed_movies.py
```

Test Retrieval based on Semantic Similarity
```
python retrieval.py
```

Run program
```
python main.py
```

To end program enter `exit`

# Test Scripts

Inspect embeddings from numpy file
```
python test_data.py
```

Most similar movies based on embeddings
```
python test_similarity.py
```

# Initial Version Analysis

Testing retrieval using `retrieval.py` with multiple different types of queries.

### Example 1:
```
Query: Movies about artificial intelligence and robots
                       title                            genres  similarity
                    Automata         Thriller, Science Fiction    0.543019
                    I, Robot           Action, Science Fiction    0.527421
                  Ex Machina            Drama, Science Fiction    0.524914
                     Chappie    Crime, Action, Science Fiction    0.518721
A.I. Artificial Intelligence Drama, Science Fiction, Adventure    0.509478
```
All five of these movies are fitting for the query, as in movies about AI and robots.

### Example 2:
```
Query: Space exploration and alien civilizations
                       title                                    genres  similarity
Independence Day: Resurgence        Action, Adventure, Science Fiction    0.527692
               Earth to Echo        Family, Adventure, Science Fiction    0.523135
  Stargate: The Ark of Truth                Adventure, Science Fiction    0.519303
               Lost in Space        Adventure, Family, Science Fiction    0.502320
                      Aliens Horror, Action, Thriller, Science Fiction    0.500023
```
The retrieved movies are fitting here as well. All of these moveis revolve around space explorations and aliens.

### Example 3:
```
Query: Sad romantic movies about heartbreak
                title                 genres  similarity
America's Sweethearts        Comedy, Romance    0.520867
    Not Easily Broken         Drama, Romance    0.497318
        Trust the Man Comedy, Drama, Romance    0.493282
        Lovely, Still         Drama, Romance    0.491843
                  Yes         Drama, Romance    0.488929
```
This is where the retrieval falters, they are romance movies in terms of genre but they are not emotionally sad or heartbreaking.

I have not watched all of these movies, so I am going based on what I read about them online:
- *America's Sweethearts* is romantic, yes, but it is a light and funny romantic comedy with no real heartbreak.
- *Not Easily Broken* seems to be relatively light and not heartbreaking.
- *Trust the Man* is a Comedy-Drama, with nothing particularly sad about it.
- *Lovely, Still* is somewhat fitting, it allegedly has a bittersweet and heartbreaking ending.
- *Yes* is also somewhat fitting, though sad and bittersweet rather than heartbreaking.

## Observations and Potential Improvements

Retrieval works well with concrete concepts but struggles with more abstract concepts.

The problem likely stems from our dataset. We do include plot synopses and genres but these don't necessarily communicate the emotional atmosphere, feelings or tone of a movie. Incorporating reviews may help address this.

I have a relatively small movie set right now, potentially lacking in variety.

Consider Instruction-Aware Retrieval or having an LLM generate a statement to use for semantic search, rather than directly using the entire user's query.

# Dataset Analysis

Because there are issues with the relevance of the retrieval of movies from the dataset, I want to invesigate where the issue lies. Essentially two questions:

Do we not have enough variety of movies? (As in did we simply not have sad romantic movies in the dataset?)

And/Or

Does the information the movies in the dataset not adequately describe the tone, feelings, atmosphere, etc. of the movies?

## Checking Completeness of Dataset

To run the script: `python analyze_dataset.py`

Of the 4803 movies, the missing count for relevenat fields are:  
Title: 0 (0.0%)  
Genres: 28 (0.5%)  
Keywords: 412 (8.6%)  
Overview: 3 (0.0%)  
Tagline: 844 (17.6%)  

Overall, we have information for most movies.

## Genre Distribution

Unique Genres:

Drama  
Comedy  
Thriller 
Action  
Romance  
Adventure  
Crime  
Science Fiction  
Horror  
Family  
Fantasy  
Mystery  
Animation  
History  
Music  
War  
Documentary  
Western  
Foreign  
TV Movie  

We have a fairly wide selection of general genres. The only Notable misssing genres I would maybe say are:  
Sport  
Musical  
Biography  

I don't think the selection of Genres is a particular problem at least not yet, and most movies have multiple genres listed.

## Do any sad romantic movies exist in our dataset?

TODO: