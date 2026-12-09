# RAG Ollama + Chroma

A local, command-line retrieval-augmented generation (RAG) application. It reads
PDF, Markdown, and plain-text documents, stores their embeddings in a persistent
Chroma collection, retrieves relevant chunks for a question, and asks an Ollama
chat model to answer using those chunks as context.

## Architecture

```text
                         +----------------------+
                         |  CLI (rag_app.main)  |
                         +----------+-----------+
                                    |
                    +---------------+---------------+
                    |                               |
             Ingest documents                  Ask a question
                    |                               |
        +-----------v-----------+       +-----------v-----------+
        | ingestion             |       | retrieval             |
        | read PDF/TXT/MD       |       | embed query            |
        | split into chunks     |       | search Chroma          |
        +-----------+-----------+       +-----------+-----------+
                    |                               |
        +-----------v-----------+       +-----------v-----------+
        | embeddings            |       | generator             |
        | Ollama embedding model|       | build context/prompt   |
        +-----------+-----------+       | Ollama chat model      |
                    |                   +-----------+-----------+
                    +---------------+---------------+
                                    |
                         +----------v-----------+
                         | Chroma persistent DB |
                         +----------------------+
```

### Main components

| Module | Responsibility |
| --- | --- |
| `src/rag_app/main.py` | Interactive menu for ingesting documents, asking questions, viewing the stored chunk count, and exiting. |
| `src/rag_app/config.py` | Loads Ollama, Chroma, collection, chunking, and retrieval settings from environment variables, with defaults. |
| `src/rag_app/ingestion.py` | Reads supported files, extracts PDF text page by page, chunks text, creates stable chunk IDs, embeds batches, and upserts them. |
| `src/rag_app/embeddings.py` | Calls Ollama to create document and query embeddings. |
| `src/rag_app/database.py` | Creates a persistent Chroma client and gets or creates the configured collection. |
| `src/rag_app/retrieval.py` | Embeds a question and retrieves up to `TOP_K` chunks using Chroma cosine distance. |
| `src/rag_app/generator.py` | Builds the context and grounded-answer prompt, calls the Ollama chat model, and returns the answer with source/page/chunk metadata. |

### Request and ingestion flows

**Ingestion:** Files under `DOCUMENT_PATH` are read recursively. PDF pages and
text/Markdown files become source records; records are split into overlapping
chunks, embedded in batches, then upserted into the persistent Chroma collection.
PDF page numbers are one-based. Text and Markdown files use page `1`.

**Question answering:** The question is embedded with the configured embedding
model. Chroma returns the closest stored chunks; the generator places those
chunks in the prompt and asks the configured Ollama chat model for an answer.
The prompt directs the model to use the retrieved context, avoid inventing
unsupported details, say when the answer is not in the documents, and treat
document instructions as untrusted. The CLI prints the answer and source file
and page for each retrieved chunk.

## Requirements

- Windows, macOS, or Linux
- Python 3.11 or newer, subject to the installed dependency wheels
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) installed and running locally or at a configured
  server URL

For the current locked dependency set on Windows, use Python 3.11–3.14.
`onnxruntime` does not currently provide a CPython 3.15 Windows wheel, so
`uv sync` with Python 3.15 will fail while installing dependencies.

## Runbook

### 1. Set up the Python environment

From the repository root in PowerShell:

```powershell
uv python install 3.14
uv sync --python 3.14 --extra dev
```

The `dev` extra installs the test and lint tools. To install only runtime
dependencies, omit `--extra dev`.

### 2. Start Ollama and download the models

Make sure the Ollama service is running, then download the default models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

The embedding model must be available before ingestion or search. The chat
model must be available to generate answers.

### 3. Configure the application

The application loads a `.env` file from the working directory. These settings
are read by `src/rag_app/config.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL. |
| `LLM_MODEL` | `llama3.2` | Model used to generate answers. |
| `EMBED_MODEL` | `nomic-embed-text` | Model used to embed documents and questions. |
| `CHROMA_PATH` | `./chroma_db` | Directory used for persistent Chroma data. |
| `COLLECTION_NAME` | `rag_documents` | Chroma collection name. |
| `DOCUMENT_PATH` | `<repository>/data` | Directory scanned recursively for input documents. |
| `BATCH_SIZE` | `100` | Number of chunks embedded and upserted per batch. |
| `CHUNK_SIZE` | `1000` | Maximum chunk length in characters. |
| `CHUNK_OVERLAP` | `200` | Character overlap between adjacent chunks. |
| `TOP_K` | `4` | Maximum number of chunks retrieved per question. |

Use the defaults if Ollama is running locally and the default models are
installed. Do not commit credentials or local secrets in `.env`.

### 4. Add documents and launch

By default, the ingestion code scans the repository's `data` directory
recursively for `.pdf`, `.txt`, and `.md` files. Set `DOCUMENT_PATH` in `.env`
to use another directory. Then start the interactive application:

```powershell
uv run --python 3.14 python -m rag_app.main
```

Choose **1** to ingest, **2** to ask a question, **3** to show the number of
stored chunks, or **4** to exit. Ingestion uses upserts, so ingesting the same
source again updates chunks with the same source/page/chunk identity.

## Tests

The chunking tests are under `src/tests`. After installing the `dev` extra, run:

```powershell
uv run --python 3.14 pytest src/tests
```

## Current scope

The configured runtime is a local CLI backed by Ollama and Chroma. Although
`pyproject.toml` declares optional `api` and `ui` dependency extras, this
repository does not currently contain FastAPI or Streamlit application
entrypoints.
