from flask import Flask, render_template, request
from pypdf import PdfReader
import numpy as np
import faiss
import os

from langchain_google_genai import ChatGoogleGenerativeAI

# =========================
# CONFIG
# =========================
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

API_KEY = "AIzaSyB9zXGGrCDB7_8epCAIRKaYwpqKyjSOEBU"

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
    temperature=0.7
)

# =========================
# PDF FUNCTIONS
# =========================
def read_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()

    return text


def split_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]


def embed(text):
    return np.array([hash(text) % 1000], dtype="float32")


def create_db(chunks):
    dim = 1
    index = faiss.IndexFlatL2(dim)

    vectors = np.array([embed(c) for c in chunks])
    index.add(vectors)

    return index


def ask_pdf(index, chunks, query):
    q_vec = np.array([embed(query)])

    D, I = index.search(q_vec, k=3)

    context = " ".join([chunks[i] for i in I[0]])
    prompt = f"""
You are a helpful assistant.

Use the context below to answer.

Context:
{context}

Question:
{query}

Give answer in this format:

• Summary:
(short explanation)

• Key Points:
- point 1
- point 2
- point 3

• Conclusion:
(final takeaway)
"""

    response = llm.invoke(prompt)
    return response.content


# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    answer = ""

    if request.method == "POST":
        file = request.files["pdf"]
        query = request.form["query"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            text = read_pdf(filepath)
            chunks = split_text(text)
            index_db = create_db(chunks)

            answer = ask_pdf(index_db, chunks, query)

    return render_template("index.html", answer=answer)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)