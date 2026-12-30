from reranker import CANDIDATES, TOP_K, rerank
from vector_store import search

# Each question comes with a phrase that only the right chunk contains
TEST_CASES = [
    ("How many days of leave do I get?", "17 working days"),
    ("Can I move unused vacation days to next year?", "carried over to the next year"),
    ("How early must I request vacation?", "10 days in advance"),
    ("How many days can I work from home?", "3 days per week"),
    ("When do I need a doctor's note?", "longer than 2 days"),
    ("How long do I have to submit a receipt?", "within 15 days"),
    ("How often do I have to change my password?", "every 180 days"),
    ("My laptop was stolen, what should I do?", "within 1 hour"),
]


# Return the position of the right chunk, or None if it is missing
def find_rank(matches, phrase):
    for rank, match in enumerate(matches, start=1):
        if phrase in match["text"]:
            return rank
    return None


# Count the questions whose right chunk is in the first k results
def count_hits(ranks, k):
    return sum(1 for rank in ranks if rank is not None and rank <= k)


if __name__ == "__main__":
    before = []
    after = []

    print(f"{'Question':<48}{'Before':>8}{'After':>8}")
    for question, phrase in TEST_CASES:
        matches = search(question, top_k=CANDIDATES)
        reranked = rerank(question, matches, top_k=CANDIDATES)

        before.append(find_rank(matches, phrase))
        after.append(find_rank(reranked, phrase))
        print(f"{question:<48}{str(before[-1]):>8}{str(after[-1]):>8}")

    total = len(TEST_CASES)
    print()
    for k in (1, TOP_K):
        print(
            f"Right chunk in top {k}: "
            f"{count_hits(before, k)}/{total} -> {count_hits(after, k)}/{total}"
        )