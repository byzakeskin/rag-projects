import anthropic

from generator import generate_answer
from reranker import CANDIDATES, rerank
from vector_store import search


# Run the full RAG flow for one question
def ask(question):
    candidates = search(question, top_k=CANDIDATES)
    if not candidates:
        print("The database is empty. Run vector_store.py first.")
        return

    matches = rerank(question, candidates)
    print(f"\nAnswer: {generate_answer(question, matches)}")
    print("\nChunks sent to Claude:")
    for match in matches:
        print(f"  [{match['rerank_score']:.2f}] {match['source']}")


if __name__ == "__main__":
    print("Ask a question about the documents. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        try:
            ask(question)
        except (anthropic.AuthenticationError, TypeError):
            print("Sign-in failed. Check the API key in the .env file.")
        except anthropic.APIStatusError as error:
            print(f"API error {error.status_code}: {error.message}")
        except anthropic.APIConnectionError:
            print("Could not connect. Check your internet connection.")