from rag_app.config import TOP_K
from rag_app.database import get_collection
from rag_app.embeddings import (
    generate_query_embedding
)

def retrieve_documents(
    question: str,
    top_k: int = TOP_K
) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    query_embedding = generate_query_embedding(
        question
    )
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )
    retrieved_chunks = []
    if not results["documents"]:
        return retrieved_chunks
    for index, document in enumerate(
        results["documents"][0]
    ):
        metadata = results["metadatas"][0][index]
        retrieved_chunks.append({
            "text": document,
            "source": metadata["source"],
            "page": metadata["page"],
            "chunk": metadata["chunk"],
            "distance": results["distances"][0][index]
        })
    return retrieved_chunks