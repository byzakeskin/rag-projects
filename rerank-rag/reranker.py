from sentence_transformers import CrossEncoder

from vector_store import search

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
CANDIDATES = 10
TOP_K = 3

model = CrossEncoder(MODEL_NAME)


# Read the question with each chunk and sort the chunks by relevance
def rerank(question, matches, top_k=TOP_K):
    if not matches:
        return []

    pairs = [(question, match["text"]) for match in matches]
    scores = model.predict(pairs)

    reranked = []
    for match, score in zip(matches, scores):
        reranked.append({**match, "rerank_score": float(score)})

    reranked.sort(key=lambda match: match["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    question = "How long do I have to submit a receipt?"
    matches = search(question, top_k=CANDIDATES)

    print(f"Question: {question}")
    print("\nBefore reranking:")
    for match in matches[:TOP_K]:
        print(f"  [{match['score']:.2f}] {match['source']}")

    print("\nAfter reranking:")
    for match in rerank(question, matches):
        print(f"  [{match['rerank_score']:.2f}] {match['source']}")

    print("\nBest chunk:")
    print(rerank(question, matches)[0]["text"])