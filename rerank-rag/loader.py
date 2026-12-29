from pathlib import Path

# Find the data folder relative to this file
DATA_DIR = Path(__file__).parent / "data"


def load_documents():
    # Read every Markdown file in the data folder.
    documents = [] 
    for path in sorted(DATA_DIR.glob("*.md")): 
        text = path.read_text(encoding="utf-8")
        # Keep the file name so we can cite the source later
        documents.append({"source": path.name, "text": text})
    return documents


if __name__ == "__main__":
    # Load the documents and print their lengths and contents
    for doc in load_documents():
        print(f"{doc['source']}: {len(doc['text'])} characters")
        print(doc["text"])