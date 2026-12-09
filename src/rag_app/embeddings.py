import ollama
from rag_app.config import (
    EMBED_MODEL,
    OLLAMA_BASE_URL
)
ollama_client = ollama.Client(
    host=OLLAMA_BASE_URL
)


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = ollama_client.embed(
        model=EMBED_MODEL,
        input=texts
    )
    return response["embeddings"]

def generate_query_embedding(
    question: str
) -> list[float]:
    embeddings = generate_embeddings([question])
    return embeddings[0]
