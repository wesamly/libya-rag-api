from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import rag_utils

app = FastAPI(title="Libya Knowledge Base RAG API")

embed_model = rag_utils.load_embedding_model()
# Get the collection reference
chroma_collection = rag_utils.get_chroma_collection()

origins = ["http://localhost", "http://127.0.0.1", "https://rag-kb.test"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None

class ChatResponse(BaseModel):
    answer: str
    has_answer: bool
    retrieved_chunks: list[str]
    retrieved_article_ids: list[int]

@app.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    print(f"Received question: {request.question}")
    
    try:
        # 1. Embed Question
        question_vector = embed_model.encode(request.question).tolist()
        
        # 2. Query Chroma
        results = chroma_collection.query(
            query_embeddings=[question_vector],
            n_results=5
        )
        
        # Chroma returns lists of lists (because it supports batch queries)
        # We just want the first (and only) query's results
        if not results['documents'][0]:
            return ChatResponse(
                answer=rag_utils.NO_INFORMATION_ANSWER,
                has_answer=False,
                retrieved_chunks=[],
                retrieved_article_ids=[]
            )

        context_chunks = results['documents'][0]
        
        # Extract mysql_ids from metadata
        article_ids = set()
        for meta in results['metadatas'][0]:
            article_ids.add(meta['mysql_id'])

        # 3. Generate Answer
        full_context = "\n---\n".join(context_chunks)
        print("Generating LLM answer...")
        answer = rag_utils.get_llm_answer(full_context, request.question)
        normalized_answer = answer.strip().replace("’", "'").lstrip('"*_ ').casefold()
        no_answer_prefixes = (
            rag_utils.NO_INFORMATION_ANSWER.rstrip(".").casefold(),
            rag_utils.GENERATION_ERROR_ANSWER.rstrip(".").casefold(),
        )
        has_answer = bool(normalized_answer) and not normalized_answer.startswith(no_answer_prefixes)
        
        return ChatResponse(
            answer=answer,
            has_answer=has_answer,
            retrieved_chunks=context_chunks, 
            retrieved_article_ids=list(article_ids)
        )

    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.get("/")
def read_root():
    return {"status": "Libya RAG API (ChromaDB) is running."}

@app.get("/stats")
def get_stats():
    count = chroma_collection.count()
    return {"total_chunks": count}
