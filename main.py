# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

documents = [
    "Python is a programming language.",
    "Cats love sleeping.",
    "Jupiter is the largest planet in our solar system.",
    "React is a frontend JavaScript library."
]

document_embeddings = model.encode(documents)

query = input("Ask a question: ")

query_embedding = model.encode(query)

scores = util.cos_sim(
    query_embedding,
    document_embeddings
)

best_match_index = scores.argmax()

print("\nBest Match:")
print(documents[best_match_index])