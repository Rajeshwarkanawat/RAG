import ollama
import math

documents = [
    "Python is a programming language used for AI, automation, and web development.",
    "RAG stands for Retrieval-Augmented Generation.",
    "RAG retrieves relevant documents and provides them as context to an LLM.",
    "Embeddings represent text as numerical vectors.",
    "A vector database stores embeddings and supports similarity search.",
    "Chunking splits large documents into smaller text sections.",
]

def get_embedding(text):
    result = ollama.embed(model="nomic-embed-text",input=text)
    print(result)
    return result["embeddings"][0]

document_vectors = [get_embedding(doc) for doc in documents]

def cosine_similarity(a,b):
    dot = sum(x * y for x,y in zip(a,b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def retrieve(question , top_k = 3):
    question_vector = get_embedding(question)
    scores = [
        cosine_similarity(question_vector,vector)for vector in document_vectors
    ]
    ranked_indices = sorted(
        range(len(scores)),
        key = lambda i:scores[i],
        reverse = True
    )

    return [(scores[i], documents[i]) for i in ranked_indices[:top_k]]

if __name__ == "__main__":
    question = input("Enter you question: ")
    result = retrieve(question,top_k=3)
    print("\n Retrieved documents: \n ")
    for score, doc in result:
        print(f"Similarity : {score:.4f}")
        print(f"Document: {doc}\n")