import os
import csv
import time
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import gradio as gr

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    api_key = input("Введіть ваш GROQ_API_KEY: ").strip()

groq_client = Groq(api_key=api_key)

print("Завантаження моделі ембедінгів...")
embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
GEN_MODEL = "openai/gpt-oss-120b"

RAG_STATE = {
    "chunks": [],
    "matrix": None
}


def load_and_chunk_files(file_paths, chunk_size: int = 800, overlap: int = 150):
    chunks = []
    for path_str in file_paths:
        p = Path(path_str)
        if p.suffix.lower() == ".pdf":
            reader = PdfReader(str(p))
            for page_idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                for start in range(0, len(text), chunk_size - overlap):
                    piece = text[start:start + chunk_size].strip()
                    if len(piece) > 80:
                        chunks.append({"source": p.name, "page": page_idx, "text": piece})
        elif p.suffix.lower() == ".txt":
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
            for start in range(0, len(text), chunk_size - overlap):
                piece = text[start:start + chunk_size].strip()
                if len(piece) > 80:
                    chunks.append({"source": p.name, "page": 1, "text": piece})
    return chunks


def get_embeddings(texts: list[str]) -> np.ndarray:
    arr = embed_model.encode(texts, normalize_embeddings=True)
    return np.array(arr, dtype=np.float32)


def index_documents(files):
    if not files:
        return "Помилка: спочатку завантажте хоча б один файл (.pdf або .txt)."
    file_paths = [f.name if hasattr(f, "name") else f for f in files]
    chunks = load_and_chunk_files(file_paths)
    if not chunks:
        return "Помилка: не вдалося витягнути текст (можливо, PDF є сканом без текстового шару)."

    RAG_STATE["chunks"] = chunks
    RAG_STATE["matrix"] = get_embeddings([c["text"] for c in chunks])
    unique_files = sorted(set(c["source"] for c in chunks))
    return f"Проіндексовано файлів: {len(unique_files)} ({', '.join(unique_files)})\nФрагментів у базі: {len(chunks)}"


def log_run(topic: str, mode: str, elapsed: float, sources: str):
    log_file = Path("evidence/run_log.csv")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    exists = log_file.exists()
    with log_file.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "topic", "mode", "elapsed_sec", "sources"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), topic, mode, f"{elapsed:.2f}", sources])


def ask_assistant(topic: str, mode_label: str):
    if not topic or not topic.strip():
        return "Помилка: введіть тему або питання.", ""
    if RAG_STATE["matrix"] is None or not RAG_STATE["chunks"]:
        return "Помилка: спочатку завантажте та проіндексуйте навчальні матеріали.", ""

    mode_map = {
        "Усе разом": "all",
        "Коротке пояснення": "explain",
        "Питання для самоперевірки": "quiz",
        "Флешкартки": "cards"
    }
    mode = mode_map.get(mode_label, "all")

    start = time.perf_counter()
    q_vec = get_embeddings([topic])[0]
    scores = RAG_STATE["matrix"] @ q_vec
    top_indices = np.argsort(scores)[::-1][:4]

    context_parts = []
    used_sources = set()
    for idx, i in enumerate(top_indices, start=1):
        chunk = RAG_STATE["chunks"][i]
        score = float(scores[i])
        used_sources.add(f"{chunk['source']} (с.{chunk['page']})")
        context_parts.append(
            f"[Фрагмент {idx} | {chunk['source']}, с.{chunk['page']} | score={score:.2f}]\n{chunk['text']}"
        )

    instructions = {
        "explain": "Дай коротке, зрозуміле пояснення теми (5–7 речень) та ключові тези.",
        "quiz": "Склади 5 питань для самоперевірки з короткими відповідями (у кінці списку).",
        "cards": "Створи 5 флешкарток у форматі таблиці Markdown: | Питання / Термін | Коротка відповідь |.",
        "all": (
            "Сформуй навчальний конспект у 3 блоках:\n"
            "1. **Коротке пояснення** (простими словами, 5–7 речень).\n"
            "2. **5 питань для самоперевірки** (з відповідями нижче).\n"
            "3. **5 флешкарток** у форматі таблиці | Питання / Термін | Відповідь |."
        )
    }

    prompt = f"""Ти — уважний навчальний AI-помічник.
Відповідай українською мовою.
Використовуй ВИКЛЮЧНО наведені нижче фрагменти з навчальних матеріалів студента.
Якщо відповіді в тексті немає — чесно напиши: "У завантажених матеріалах цієї інформації не знайдено."
Завжди вказуй джерело (назву файлу і сторінку) біля основних фактів.

Завдання: {instructions[mode]}
Тема / запит студента: {topic}

Фрагменти матеріалів:
{chr(10).join(context_parts)}
"""

    try:
        chat_completion = groq_client.chat.completions.create(
            model=GEN_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        answer_text = chat_completion.choices[0].message.content
    except Exception as e:
        return f"**Помилка Groq API:**\n`{e}`", ""

    elapsed = time.perf_counter() - start
    sources_str = "; ".join(sorted(used_sources))
    log_run(topic, mode, elapsed, sources_str)

    meta = f"**Знайдені джерела:** {sources_str} | **Час:** {elapsed:.2f} с"
    return answer_text, meta


with gr.Blocks(title="AI-помічник для підготовки до занять") as demo:
    gr.Markdown("# AI-помічник для підготовки до занять (RAG)")
    gr.Markdown("Завантажте свої PDF або TXT-матеріали, проіндексуйте їх і отримуйте пояснення, питання для самоперевірки та флешкартки з посиланнями на сторінки.")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="1. Завантажте навчальні файли (.pdf, .txt)",
                file_count="multiple",
                file_types=[".pdf", ".txt"]
            )
            index_btn = gr.Button("Індексувати матеріали", variant="primary")
            index_status = gr.Textbox(label="Статус індексації", interactive=False, lines=2)

            topic_input = gr.Textbox(
                label="2. Тема або питання",
                placeholder="Наприклад: Що таке цифрова економіка?",
                lines=2
            )
            mode_radio = gr.Radio(
                choices=["Усе разом", "Коротке пояснення", "Питання для самоперевірки", "Флешкартки"],
                value="Усе разом",
                label="3. Формат відповіді"
            )
            ask_btn = gr.Button("Згенерувати матеріал", variant="primary")

        with gr.Column(scale=2):
            output_md = gr.Markdown(label="Результат")
            meta_md = gr.Markdown()

    index_btn.click(fn=index_documents, inputs=[file_input], outputs=[index_status])
    ask_btn.click(fn=ask_assistant, inputs=[topic_input, mode_radio], outputs=[output_md, meta_md])

if __name__ == "__main__":
    demo.launch(share=True, inbrowser=True)