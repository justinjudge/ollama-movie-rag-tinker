import ollama

response = ollama.chat(
    model = "qwen3:8b",
    messages = [
        {
            "role": "user",
            "content": "Explain how RAG works."
        }
    ]
)

print(response["message"]["content"])
