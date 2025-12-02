import rag_utils
import sys
import argparse
import chromadb

# --- Setup Argument Parser ---
parser = argparse.ArgumentParser(description="Ingest articles into ChromaDB.")
parser.add_argument("--reset", action="store_true", help="Reset the collection.")
args = parser.parse_args()

print("Starting ChromaDB ingestion pipeline...")

# 1. Load Model
print("Loading embedding model...")
model = rag_utils.load_embedding_model()

# 2. Connect to MySQL & Chroma
mysql_conn = rag_utils.get_mysql_connection()
if not mysql_conn:
    sys.exit(1)
mysql_cursor = mysql_conn.cursor(dictionary=True)

collection = rag_utils.get_chroma_collection()

# 3. Handle Reset
if args.reset:
    print("WARNING: --reset flag detected. Clearing ChromaDB...")
    # There isn't a direct "truncate" in the simple API, so we delete and recreate
    
    # Read the same path variable
    db_path = "./chroma_db"
    
    client = chromadb.PersistentClient(path=db_path)
    client.delete_collection("libya_articles")
    collection = client.get_or_create_collection(name="libya_articles", metadata={"hnsw:space": "cosine"})
    
    mysql_query = "SELECT id, content FROM articles WHERE status = 'published'"
    print("Reset complete. Resyncing ALL articles.")
else:
    mysql_query = "SELECT id, content FROM articles WHERE needs_sync = 1 AND status = 'published'"
    print("Checking for new/updated articles...")

# 4. Fetch Articles
mysql_cursor.execute(mysql_query)
articles_to_sync = mysql_cursor.fetchall()

if not articles_to_sync:
    print("No articles to sync.")
    sys.exit(0)

print(f"Found {len(articles_to_sync)} articles to process.")

all_article_ids_to_update = []

for article in articles_to_sync:
    article_id = article['id']
    print(f"\nProcessing Article ID: {article_id}...")
    
    # Clean HTML
    clean_content = rag_utils.clean_html_for_rag(article['content'])
    if not clean_content: continue
        
    # Chunk Text
    chunks = rag_utils.chunk_text(clean_content)
    if not chunks: continue
    
    # Embed
    vectors = model.encode(chunks)
    
    # Prepare Data for Chroma
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    for i, chunk in enumerate(chunks):
        # Create a unique ID for this chunk
        chunk_id = f"art_{article_id}_chk_{i}"
        
        ids.append(chunk_id)
        documents.append(chunk)
        # Store the mysql_id in metadata so we can link back later
        metadatas.append({"mysql_id": article_id})
        embeddings.append(vectors[i].tolist())

    # Delete old chunks for this article (to handle updates)
    # Chroma allows deleting by "where" metadata
    if not args.reset:
        collection.delete(where={"mysql_id": article_id})

    # Add new chunks
    print(f"Adding {len(chunks)} chunks to Chroma...")
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    all_article_ids_to_update.append(article_id)

# 5. Update MySQL Flags
if all_article_ids_to_update:
    format_strings = ','.join(['%s'] * len(all_article_ids_to_update))
    mysql_cursor.execute(f"""
        UPDATE articles 
        SET needs_sync = 0, last_synced_at = NOW()
        WHERE id IN ({format_strings})
    """, tuple(all_article_ids_to_update))
    mysql_conn.commit()
    print(f"\nSynced {len(all_article_ids_to_update)} articles.")

mysql_cursor.close()
mysql_conn.close()