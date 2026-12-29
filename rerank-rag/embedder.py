from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    #Turn a list of texts into a list of vectors.
    return model.encode(texts, normalize_embeddings=True).tolist()


def similarity(vector_a, vector_b):
    #Return how close two vectors are. Higher means more similar.
    return sum(a * b for a, b in zip(vector_a, vector_b))


if __name__ == "__main__":
    question = "How many vacation days do I get?"
    sentences = [
        "New employees receive 17 working days of annual leave.",
        "Employees get a half day off on their birthday.",
        "Passwords must be at least 14 characters long.",
    ]

    question_vector = embed_texts([question])[0]
    print(f"Vector length: {len(question_vector)}")
    print(f"First 5 numbers: {question_vector[:5]}")

    print(f"\nQuestion: {question}")
    for sentence, vector in zip(sentences, embed_texts(sentences)):
        print(f"{similarity(question_vector, vector):.2f}  {sentence}")