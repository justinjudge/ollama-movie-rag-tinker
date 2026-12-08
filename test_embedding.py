import ollama

response = ollama.embed(
    model = "qwen3-embedding:0.6b",
    input  = "A dark and depressing gangster movie"
)

embedding = response["embeddings"][0]

print(len(embedding))
print(embedding[:10])