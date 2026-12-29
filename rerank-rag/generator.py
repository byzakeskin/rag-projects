from pathlib import Path

import anthropic
from dotenv import load_dotenv

# Read the secret key from .env, if the file exists
load_dotenv(Path(__file__).parent / ".env")

MODEL_NAME = "claude-opus-5-6"
SYSTEM_PROMPT = """You are an assistant that answers questions about company documents.
Use only the information inside the <context> tags.
If the answer is not there, say that you could not find it in the documents.
Keep the answer short and name the source file."""


# Combine the retrieved chunks and the question into one prompt
def build_prompt(question, matches):
    parts = []
    for match in matches:
        parts.append(f"Source: {match['source']}\n{match['text']}")
    context = "\n\n---\n\n".join(parts)
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


# Send the prompt to Claude and return the answer text
def generate_answer(question, matches):
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL_NAME,
        max_tokens=16000,
        output_config={"effort": "medium"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, matches)}],
        # If the model declines a request, let another model try
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        return "The model declined to answer this question."
    return "".join(block.text for block in response.content if block.type == "text")


if __name__ == "__main__":
    # Print the prompt only, no API call
    sample = [{"source": "sample.md", "text": "The office opens at 9 am."}]
    print(build_prompt("When does the office open?", sample))