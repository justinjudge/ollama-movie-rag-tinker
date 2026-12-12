# ollama tinker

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

Inspect numpy data
```
python test_data.py
```

Most similar movies based on embeddings
```
python test_similarity.py
```

# To Improve

Improve Retrieval, works well with concrete concepts but struggles with abstract concepts.

Need to test main program more. Consider using Instruction Aware Retrieval or have LLM generate statement to use for semantic search retrieval instead of taking entire user statement.
