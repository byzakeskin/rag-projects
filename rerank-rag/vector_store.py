from pathlib import Path

import chromadb

from chunker import chunk_documents
from embedder import embed_texts
from loader import load_documents

DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "company_docs"
TOP_K = 2


# Open the database, or create it on the first run
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


# Save chunks together with their vectors
def save_chunks(chunks):
    collection = get_collection()

    # Remove old records so that re-running leaves no stale chunks
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)

    texts = [chunk["text"] for chunk in chunks]
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=texts,
        metadatas=[{"source": chunk["source"]} for chunk in chunks],
        embeddings=embed_texts(texts),
    )
    return collection.count()


# Find the chunks closest in meaning to the question
def search(question, top_k=TOP_K):
    result = get_collection().query(
        query_embeddings=embed_texts([question]),
        n_results=top_k,
    )

    matches = []
    for text, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        matches.append(
            {"text": text, "source": metadata["source"], "score": 1 - distance}
        )
    return matches


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(f"Saved chunks: {save_chunks(chunks)}")

    question = "Can I move unused vacation days to next year?"
    print(f"\nQuestion: {question}")
    for match in search(question):
        print(f"\n[{match['score']:.2f}] {match['source']}")
        print(match["text"])