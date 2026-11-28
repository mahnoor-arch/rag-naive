import sys
import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION = "space_docs"
TOP_K = 4

_model = SentenceTransformer("all-MiniLM-L6-v2")
_collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)


def retrieve(question, k=TOP_K):
    """Find the k chunks whose meaning is closest to the question."""
    query_embedding = _model.encode([question]).tolist()
    result = _collection.query(query_embeddings=query_embedding, n_results=k)
    hits = []
    for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append({
            "text": text,
            "source": meta["source"],
            "chunk": meta["chunk"],
            "score": 1 - distance,   # cosine distance -> similarity
        })
    return hits


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Why did the Challenger disaster happen?"
    print(f"Question: {question}\n")
    for rank, hit in enumerate(retrieve(question), start=1):
        print(f"#{rank}  score={hit['score']:.3f}  source={hit['source']} (chunk {hit['chunk']})")
        print(hit["text"][:300].replace("\n", " ") + "...\n")