import uuid
from pypdf import PdfReader
from rag_app.config import (
    DOCUMENT_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    BATCH_SIZE
)
from rag_app.database import get_collection
from rag_app.embeddings import generate_embeddings


# -------------------------------
# Load documents
# -------------------------------
def load_documents():
    documents = []
    DOCUMENT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )
    for file_path in DOCUMENT_PATH.rglob("*"):
        if not file_path.is_file():
            continue
        extension = file_path.suffix.lower()
        if extension == ".pdf":
            reader = PdfReader(str(file_path))
            for page_number, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append({
                        "text": text,
                        "source": str(file_path),
                        "page": page_number + 1
                    })
        elif extension in [".txt", ".md"]:
            text = file_path.read_text(
                encoding="utf-8"
            )
            if text.strip():
                documents.append({
                    "text": text,
                    "source": str(file_path),
                    "page": 1
                })
    return documents


# -------------------------------
# Text chunking
# -------------------------------
def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks

# -------------------------------
# Ingest documents
# -------------------------------
def ingest_documents():
    collection = get_collection()
    documents = load_documents()
    if not documents:
        print("No documents found.")
        return
    all_chunks = []
    all_metadata = []
    all_ids = []
    for document in documents:
        chunks = chunk_text(document["text"])
        for index, chunk in enumerate(chunks):
            chunk_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                (
                    f'{document["source"]}:'
                    f'{document["page"]}:'
                    f'{index}'
                )
            ))
            all_chunks.append(chunk)
            all_metadata.append({
                "source": document["source"],
                "page": document["page"],
                "chunk": index
            })
            all_ids.append(chunk_id)
    print(f"Total chunks: {len(all_chunks)}")
    # Process in batches
    for start in range(0, len(all_chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch_chunks = all_chunks[start:end]
        batch_metadata = all_metadata[start:end]
        batch_ids = all_ids[start:end]
        embeddings = generate_embeddings(
            batch_chunks
        )
        collection.upsert(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=embeddings,
            metadatas=batch_metadata
        )
        print(
            f"Processed {min(end, len(all_chunks))}"
            f"/{len(all_chunks)} chunks"
        )
    print("Document ingestion completed!")
