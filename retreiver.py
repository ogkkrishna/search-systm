import os
import glob
import anthropic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_FOLDER = "docs"
CHUNK_SIZE = 120
TOP_K = 3

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def load_documents(folder):
    texts = []
    for path in glob.glob(os.path.join(folder, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            texts.append((os.path.basename(path), f.read()))
    return texts


def split_into_chunks(documents, size):
    chunks = []
    for name, text in documents:
        words = text.split()
        for i in range(0, len(words), size):
            piece = " ".join(words[i:i + size])
            if piece.strip():
                chunks.append({"source": name, "text": piece})
    return chunks


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, question, k=TOP_K):
        query_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        best = scores.argsort()[::-1][:k]
        return [self.chunks[i] for i in best if scores[i] > 0]


def answer(question, retriever):
    hits = retriever.search(question)
    if not hits:
        return "I couldn't find anything relevant in the documents.", []

    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    prompt = (
        "Answer the question using only the context below. "
        "If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text, sorted({h["source"] for h in hits})


def main():
    if not os.path.isdir(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        print(f"Created '{DOCS_FOLDER}' folder. Put some .txt files in it and run again.")
        return

    documents = load_documents(DOCS_FOLDER)
    if not documents:
        print(f"No .txt files found in '{DOCS_FOLDER}'.")
        return

    chunks = split_into_chunks(documents, CHUNK_SIZE)
    retriever = Retriever(chunks)
    print(f"Loaded {len(documents)} documents ({len(chunks)} chunks). Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        reply, sources = answer(question, retriever)
        print(f"\nBot: {reply}")
        if sources:
            print(f"Sources: {', '.join(sources)}")
        print()


if __name__ == "__main__":
    main()
