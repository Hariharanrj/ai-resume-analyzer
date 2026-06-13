import chromadb
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib

CHROMA_PATH = "./chroma_db"

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _client.get_or_create_collection(
            name="resumes",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def chunk_and_embed(resume_text: str, api_key: str = None) -> str:
    """
    Splits resume into chunks, embeds locally with SentenceTransformers (free),
    stores in ChromaDB. Returns doc_id.
    """
    doc_id = hashlib.md5(resume_text.encode()).hexdigest()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=60,
        separators=["\n\n", "\n", " "],
    )
    chunks = splitter.split_text(resume_text)

    # Free local embeddings — no API key needed
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectors = embedder.embed_documents(chunks)

    collection = _get_collection()
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=chunks,
        metadatas=[{"doc_id": doc_id, "chunk": i} for i in range(len(chunks))],
    )
    return doc_id


def retrieve_relevant_chunks(query: str, doc_id: str, api_key: str = None, n: int = 6) -> str:
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    query_vector = embedder.embed_query(query)

    collection = _get_collection()
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(n, max(1, collection.count())),
        where={"doc_id": doc_id},
    )
    chunks = results.get("documents", [[]])[0]
    return "\n\n---\n\n".join(chunks)
