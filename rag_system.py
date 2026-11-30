import json
import os
import pickle
from dotenv import load_dotenv
from google import genai
import numpy as np

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash"

def load_and_chunk_documents(docs_dir="docs", chunk_size=300, overlap=50):
    chunks = []
    doc_tree = {}
    chunk_counter = 1

    for filename in sorted(os.listdir(docs_dir)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(docs_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read().strip()

        doc_tree[filename] = []
        start = 0
        local_idx = 1

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            chunk_id = f"chunk_{chunk_counter:02d}"

            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "source": filename
            })
            doc_tree[filename].append(f"Chunk {local_idx} ({chunk_id})")

            chunk_counter += 1
            local_idx += 1
            start += chunk_size - overlap

    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 2: СТРУКТУРА ДОКУМЕНТІВ ТА CHUNKS")
    print("=" * 60)
    for doc_name, ch_list in doc_tree.items():
        print(doc_name)
        for i, ch_label in enumerate(ch_list):
            prefix = "└──" if i == len(ch_list) - 1 else "├──"
            print(f"{prefix} {ch_list}")
    
    print("\nКарта джерел фрагментів:")
    for item in chunks:
        print(f" {item['id']} -> {item['source']}")

    return chunks

def get_embeddings(texts):
    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
    vectors = np.array([emb.values for emb in response.embeddings], dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms

class VectorStore:
    def __init__(self, dimension):
        self.dimension = dimension
        self.records = []
        if HAS_FAISS:
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.martix = None
    
    def add_items(self, chunks, embeddings):
        for chunk, emb in zip(chunks, embeddings):
            self.records.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "source": chunk["source"],
                "embedding": emb
            })

        if HAS_FAISS:
            self.index.add(embeddings)
        else:
            self.matrix = embeddings
    
    def save(self, folder="vector_store"):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "metadata.pkl"), "wb") as f:
            pickle.dump(self.records, f)
        if HAS_FAISS:
            faiss.write_index(self.index, os.path.join(folder, "faiss.index"))

    def search(self, query_embedding, top_k=2):
        q = query_embedding.reshape(1, -1).astype("float32")
        if HAS_FAISS:
            scores, indices = self.index.search(q, top_k)
            results = []

            for score, idx in zip(scores[0], indices[0]):
                if idx != -1:
                    rec = self.records[idx].copy()
                    rec["score"] = float(score)
                    results.append(rec)

            return results
        else:
            scores = np.dot(self.matrix, q.T).flatten()
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = []
            for idx in top_indices:
                rec = self.records[idx].copy()
                rec["score"] = float(scores[idx])
                results.append(rec)
            return results

def rag_answer(question, store, top_k=2, min_score=0.45):
    """Повний ланцюжок: Запит -> Embedding -> Retrieval -> Context -> LLM -> Відповідь."""

    q_emb = get_embeddings([question])[0]

    retrieved = store.search(q_emb, top_k=top_k)

    relevant_chunks = [r for r in retrieved if r["score"] >= min_score]
    
    if not relevant_chunks:
        retrieved_context = "Релевантного контексту в базі документів не знайдено."
    else:
        retrieved_context = "\n\n".join(
            [f"[Джерело: {r['source']}]\n{r['text']}" for r in relevant_chunks]
        )
    
    prompt = (
        "Використовуючи виключно наведений контекст, дай точну та стислу відповідь "
        "на запитання користувача.\n\n"
        f"Контекст:\n{retrieved_context}\n\n"
        f"Запитання:\n{question}\n\n"
        "Якщо відповіді на запитання немає в контексті, прямо повідом про це і не вигадуй факти."
    )

    response = client.models.generate_content(model=LLM_MODEL, contents=prompt)

    return {
        "question": question,
        "retrieved": retrieved,
        "answer": response.text.strip()
    }

def main():
    chunks = load_and_chunk_documents("docs", chunk_size=320, overlap=50)

    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 3: СТВОРЕННЯ EMBEDDINGS")
    print("=" * 60)
    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings(texts)

    sample_vec = [round(float(x), 4) for x in embeddings[0][:6]]
    print(f"Текст фрагмента ({chunks[0]['id']}):\n «{chunks[0]['text'][:90]}...»")
    print("  ↓\nEmbedding (перші 6 координат із {}):".format(embeddings.shape[1]))
    print(f"  {sample_vec[:-1]} ...]")

    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 4: ВЕКТОРНЕ СХОВИЩЕ")
    print("=" * 60)
    engine_name = "FAISS (IndexFlatIP)" if HAS_FAISS else "NumPy Cosine VectorStore"
    store = VectorStore(dimension=embeddings.shape[1])
    store.add_items(chunks, embeddings)
    store.save("vector_store")
    print(f"Сховище створено ({engine_name}). Збережено векторів: {len(store.records)}")

    test_questions = [
        "Яку задачу не може розв'язати одношаровий перцептрон і як це вирішили?",
        "Яка ємність пам'яті мережі Хопфілда та з якими векторами вона працює?",
        "Яку функцію виконує другий шар MaxNet у мережі Хемінга?",
        "Чому архітектура Transformer відмовилася від рекурентних зв'язків?",
        "Для чого в трансформерах використовується позиційне кодування?",
    ]

    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 5-7: ПЕРЕВІРКА ПОШУКУ ТА РОБОТИ RAG-СИСТЕМИ")
    print("=" * 60)

    results_table = []
    for idx, q in enumerate(test_questions, start=1):
        res = rag_answer(q, store, top_k=2, min_score=0.45)
        top_chunk = res["retrieved"][0]
        short_chunk = top_chunk["text"].replace("\n", " ")[:110] + "..."
        sources = ", ".join(sorted(set(r["source"] for r in res["retrieved"])))

        print(f"\n[{idx}] Запит: {q}")
        print(f"    Найкращий фрагмент (score={top_chunk['score']:.3f}): {short_chunk}")
        print(f"    Джерело: {sources}")
        print(f"    Відповідь LLM: {res['answer']}")

        results_table.append({
            "num": idx,
            "question": q,
            "chunk": short_chunk,
            "source": sources,
            "answer": res["answer"].replace("\n", " ")
        })

    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 8: ДОСЛІДЖЕННЯ ОБМЕЖЕНЬ RAG (Питання поза базою)")
    print("=" * 60)
    out_of_domain_q = "Яка максимальна швидкість електромобіля Tesla Model S Plaid?"
    ood_res = rag_answer(out_of_domain_q, store, top_k=2, min_score=0.55)
    best_ood = ood_res["retrieved"][0]

    print(f"Запит поза базою: {out_of_domain_q}")
    print(
        f"Найближчий знайдений фрагмент (score={best_ood['score']:.3f}, джерело={best_ood['source']}): "
        f"«{best_ood['text'][:100]}...»"
    )
    print(f"Відповідь LLM: {ood_res['answer']}")

    with open("rag_report.md", "w", encoding="utf-8") as report:
        report.write("# Результати тестування RAG-системи (Завдання 7)\n\n")
        report.write("| № | Запит | Знайдений фрагмент | Джерело | Відповідь LLM |\n")
        report.write("| :---: | :--- | :--- | :--- | :--- |\n")
        for row in results_table:
            report.write(
                f"| {row['num']} | {row['question']} | {row['chunk']} | "
                f"`{row['source']}` | {row['answer']} |\n"
            )
        
        report.write("\n## Дослідження обмежень RAG (Завдання 8)\n\n")
        report.write(f"- **Запит поза базою знань:** {out_of_domain_q}\n")
        report.write(
            f"- **Максимальна косинусна подібність (score):** `{best_ood['score']:.3f}` "
            f"(нижче встановленого порогу `0.55`)\n"
        )
        report.write(f"- **Відповідь моделі:** {ood_res['answer']}")

    print("\nГотово! Таблицю результатів збережено у файл 'rag_report.md'.")

if __name__ == "__main__":
    main()