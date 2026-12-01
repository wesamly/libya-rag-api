import os
import re
import mysql.connector
import chromadb
from chromadb.config import Settings
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import requests
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

NO_INFORMATION_ANSWER = "I'm sorry, I don't have information on that topic."
GENERATION_ERROR_ANSWER = "Sorry, I had trouble generating a response."

# --- 1. AI & MODEL LOADING -------------------------------

def load_embedding_model():
    """Loads the sentence-transformer model once."""
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')
    return model

def clean_html_for_rag(html_content: str) -> str:
    """
    Strips HTML tags and noise to get clean text for AI.
    """
    if not html_content:
        return ""
    soup = BeautifulSoup(html_content, 'html.parser')
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
        tag.decompose()
    text = soup.get_text(separator=' ', strip=True)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Splits text into overlapping chunks."""
    if not text: return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - chunk_overlap)
    return chunks

def get_llm_answer(context: str, question: str):
    """Sends the context and question to the local Ollama LLM."""
    model_name = "gemma3:12b-it-qat" 
    ollama_url = "http://localhost:11434/api/chat"

    system_prompt = f"""
    You are a helpful assistant for a knowledge base about Libya.
    Answer the user's question based *only* on the following context.
    If the answer is not in the context, reply with exactly: {NO_INFORMATION_ANSWER}
    Be concise and helpful.

    Context:
    {context}
    """
    
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        "stream": False
    }

    try:
        response = requests.post(ollama_url, json=payload)
        response.raise_for_status()
        return response.json()['message']['content']
    except Exception as e:
        print(f"Error calling Ollama: {e}")
        return GENERATION_ERROR_ANSWER

# --- 2. DATABASE CONNECTIONS -----------------------------

def get_mysql_connection():
    """Establishes connection to MySQL."""
    try:
        conn = mysql.connector.connect(
            host=os.getenv("MYSQL_HOST"),
            database=os.getenv("MYSQL_DB"),
            user=os.getenv("MYSQL_USER"),
            password=os.getenv("MYSQL_PASS")
        )
        return conn
    except mysql.connector.Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None

def get_chroma_collection():
    """
    Initializes and returns the ChromaDB collection.
    It creates a local 'chroma_db' folder in your project directory.
    """
    db_path = "./chroma_db"
    
    # Create a persistent client that saves to disk
    client = chromadb.PersistentClient(path=db_path)
    
    # Get or create the collection
    # We use cosine distance ("cosine") for similarity search
    collection = client.get_or_create_collection(
        name="libya_articles",
        metadata={"hnsw:space": "cosine"} 
    )
    return collection