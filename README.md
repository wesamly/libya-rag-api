# Libya RAG Knowledge Base - Python Microservice

This Python microservice powers the AI capabilities of the Libya Knowledge Base application. It handles the **Retrieval-Augmented Generation (RAG)** pipeline, including data ingestion, vector embeddings, and the inference API for the chatbot.

## Architecture

This service operates as the "brain" of the system, working alongside the Laravel/Vue frontend.

1.  **Ingestion Pipeline (`ingest.py`):**
    * Connects to the primary **MySQL** database (managed by Laravel).
    * Fetches articles flagged with `needs_sync = 1`.
    * Cleans HTML content into plain text.
    * Chunks text into overlapping segments.
    * Generates vector embeddings using `sentence-transformers`.
    * Stores vectors in **ChromaDB** (local vector database).
    * Updates MySQL to mark articles as synced.

2.  **Inference API (`main.py`):**
    * A **FastAPI** server that listens for chat requests from the Laravel app.
    * Receives a user question.
    * Embeds the question into a vector.
    * Queries **ChromaDB** for the top 5 most relevant text chunks.
    * Constructs a prompt with these chunks as context.
    * Sends the prompt to a local **Ollama** LLM (e.g., `gemma3:12b`) to generate the final answer.

---

## Prerequisites

* **Python 3.11** (Critical: Do not use Python 3.12+ or 3.14 yet due to dependency compatibility).
* **Ollama** installed and running locally.
* **MySQL** database (from the Laravel project).
* **ChromaDB** (Installed via pip, no separate server needed for embedded mode).

---

## Installation

### 1. Set up Python 3.11 Environment
To avoid dependency conflicts with libraries like `onnxruntime`, explicitly use Python 3.11.

```bash
# Install Python 3.11 via Homebrew (macOS)
brew install python@3.11

# Create a virtual environment using Python 3.11
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv venv

# Activate the environment
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy the `.env.example` file to `.env` and update it with your MySQL credentials.

-----

## Usage

### 1. Start Ollama (The LLM)

Ensure Ollama is running in the background and you have pulled the model used in `rag_utils.py` (default: `gemma3:12b-it-qat`).

```bash
ollama run gemma3:12b-it-qat
```

### 2. Run the Ingestion Pipeline (Sync Data)

Run this script whenever you add or edit articles in the Laravel admin panel. It will process only the new/updated content.

```bash
# Standard sync (incremental)
python ingest.py

# Full reset (wipes vector DB and re-syncs everything)
python ingest.py --reset
```

### 3. Start the API Server

This starts the FastAPI server that the Laravel Chatbot connects to.

```bash
uvicorn main:app --reload --port 8000
```

  * **API Endpoint:** `http://127.0.0.1:8000/ask`
  * **Stats Endpoint:** `http://127.0.0.1:8000/stats`
  * **Docs:** Visit `http://127.0.0.1:8000/docs` for the Swagger UI.

-----

## Project Structure

```
/libya_rag_api
├── chroma_db/            # Auto-generated folder storing your vector data
├── venv/                 # Python virtual environment
├── .env                  # Database credentials
├── clean_db.py           # Utility script to strip bad HTML from MySQL
├── ingest.py             # The ETL script (MySQL -> ChromaDB)
├── main.py               # The FastAPI web server
├── rag_utils.py          # Shared logic (Embedding, DB connections, Cleaning)
└── requirements.txt      # Python dependencies
```

## Key Libraries

  * **`chromadb`**: The local vector database.
  * **`sentence-transformers`**: Generates embeddings locally (HuggingFace models).
  * **`fastapi`**: High-performance web API framework.
  * **`beautifulsoup4`**: Parses and cleans HTML content.
  * **`mysql-connector-python`**: Connects to the main application database.
