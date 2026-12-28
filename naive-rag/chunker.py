from loader import load_documents

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    # Split text into fixed-size chunks that overlap.
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        # Step back a little so neighboring chunks share some text
        start = end - overlap
    return chunks


def chunk_documents(documents):
    # Split every document and keep track of its source.
    chunks = []
    for doc in documents:
        for text in split_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": text})
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(f"{len(chunks)} chunks created")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {i} ({len(chunk['text'])} characters) ---")
        print(chunk["text"])