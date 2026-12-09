# ollama tinker

# Prerequisites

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

Inspect numpy data
```
python test_data.py
```
