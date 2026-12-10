"""DSU CampusMind AI - Flask + SQLite + FAISS RAG + Ollama.
Run: python app.py
Ollama: ollama serve (if not already running as a service)
Model: ollama pull llama3.1
"""
import os
import re
import uuid
import secrets
import logging
from datetime import datetime
from functools import wraps

import fitz
import numpy as np
import faiss
import requests
from flask import Flask, request, session, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# Keep llama3.1 as the default because it is already installed in this project.
# On an 8 GB laptop, llama3.2:1b is a much lighter alternative if downloaded.
MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "600"))
MAX_UPLOAD_MB = 20
for folder in ("database", "documents"):
    os.makedirs(os.path.join(BASE, folder), exist_ok=True)

key_file = os.path.join(BASE, "database", "secret.key")
if not os.path.exists(key_file):
    with open(key_file, "w", encoding="utf-8") as f:
        f.write(secrets.token_hex(32))

with open(key_file, encoding="utf-8") as f:
    SECRET_KEY = f.read().strip()

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET_KEY,
    MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
    SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(BASE, "database", "campusmind.db"),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)
db = SQLAlchemy(app)

# ---------- database ----------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default="student")
    school = db.Column(db.String(120))
    programme = db.Column(db.String(120))
    created = db.Column(db.DateTime, default=datetime.utcnow)


class Document(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    filename = db.Column(db.String(200))
    category = db.Column(db.String(60), default="General")
    scope = db.Column(db.String(10), default="personal")
    owner_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    created = db.Column(db.DateTime, default=datetime.utcnow)
    chunks = db.relationship("Chunk", backref="doc", cascade="all, delete-orphan")


class Chunk(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    doc_id = db.Column(db.Integer, db.ForeignKey("document.id"), nullable=False)
    page = db.Column(db.Integer)
    text = db.Column(db.Text)
    emb = db.Column(db.LargeBinary)


class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    question = db.Column(db.Text)
    answer = db.Column(db.Text)
    created = db.Column(db.DateTime, default=datetime.utcnow)


class Announcement(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200))
    body = db.Column(db.Text)
    created = db.Column(db.DateTime, default=datetime.utcnow)


# ---------- embeddings and retrieval ----------
_embedding_model = None
_faiss_index = None
_faiss_chunk_ids = []


def embed(texts):
    """Create normalized vectors using the same model for indexing and querying."""
    global _embedding_model
    if _embedding_model is None:
        app.logger.info("Loading sentence-transformers embedding model...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
    ).astype("float32")


def rebuild():
    """Rebuild the official-document FAISS index."""
    global _faiss_index, _faiss_chunk_ids
    rows = (Chunk.query.join(Document)
            .filter(Document.scope == "official")
            .order_by(Chunk.id).all())
    _faiss_chunk_ids = [row.id for row in rows]
    _faiss_index = None
    if rows:
        vectors = np.vstack([
            np.frombuffer(row.emb, dtype="float32") for row in rows
        ])
        _faiss_index = faiss.IndexFlatIP(vectors.shape[1])
        _faiss_index.add(vectors)
    app.logger.info("Official RAG index ready: %s chunks", len(rows))


def search(q, k=6, threshold=0.25):
    if _faiss_index is None or not _faiss_chunk_ids:
        return []
    vector = embed([q])
    scores, indices = _faiss_index.search(vector, min(k, len(_faiss_chunk_ids)))
    found = []
    for score, index in zip(scores[0], indices[0]):
        if index >= 0 and float(score) >= threshold:
            chunk = db.session.get(Chunk, _faiss_chunk_ids[index])
            if chunk is not None:
                found.append((chunk, float(score)))
    return found


def document_chunks(doc):
    return Chunk.query.filter_by(doc_id=doc.id).order_by(Chunk.id).all()


def retrieve_document(doc, question, k=4, threshold=0.25):
    chunks = document_chunks(doc)
    if not chunks:
        return []
    q_vector = embed([question])[0]
    vectors = np.vstack([
        np.frombuffer(chunk.emb, dtype="float32") for chunk in chunks
    ])
    scores = vectors @ q_vector
    selected = [
        (chunks[i], float(scores[i]))
        for i in np.argsort(-scores)[:min(k, len(chunks))]
        if float(scores[i]) >= threshold
    ]
    return selected


def ingest(doc, path):
    """Extract PDF text and create overlapping 200-word chunks per page."""
    pdf = fitz.open(path)
    items = []
    try:
        for page_number, page in enumerate(pdf, 1):
            words = page.get_text().split()
            for start in range(0, len(words), 180):  # 20-word overlap
                text = " ".join(words[start:start + 200])
                if len(text) > 40:
                    items.append((page_number, text))
    finally:
        pdf.close()

    if not items:
        return 0

    vectors = embed([text for _, text in items])
    for (page_number, text), vector in zip(items, vectors):
        db.session.add(Chunk(
            doc_id=doc.id,
            page=page_number,
            text=text,
            emb=vector.tobytes(),
        ))
    db.session.commit()
    return len(items)


# ---------- Ollama ----------
SYSTEM_PROMPT = """You are DSU CampusMind AI, a helpful university student assistant.
Explain concepts clearly and in student-friendly language.
Never invent DSU rules, dates, fees, contact details, or official policies.
Clearly distinguish information found in uploaded documents from general AI knowledge.
If official university information is not present in the supplied documents, say that it could not be verified.
Your answers are guidance and are not official university decisions."""


def llm(prompt, system=None, timeout=None, max_tokens=512):
    """Call Ollama with conservative settings for an 8 GB RAM computer."""
    request_timeout = timeout if timeout is not None else OLLAMA_TIMEOUT
    response = None

    try:
        response = requests.post(
            f"{OLLAMA}/api/chat",
            json={
                "model": MODEL,
                "stream": False,
                "keep_alive": "15m",
                "messages": [
                    {"role": "system", "content": system or SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "options": {
                    "temperature": 0.3,
                    "num_predict": max_tokens,
                    "num_ctx": OLLAMA_NUM_CTX,
                    "num_batch": 64,
                },
            },
            timeout=(10, request_timeout),
        )
        response.raise_for_status()
        data = response.json()
        answer = (data.get("message") or {}).get("content", "").strip()
        if not answer:
            app.logger.error("Ollama returned an empty response: %s", data)
            return None
        return answer

    except requests.exceptions.ConnectionError:
        app.logger.exception("Cannot connect to Ollama at %s", OLLAMA)
    except requests.exceptions.Timeout:
        app.logger.exception(
            "Ollama timed out after %s seconds. Reduce model/context or use a smaller model.",
            request_timeout,
        )
    except requests.exceptions.HTTPError:
        app.logger.exception(
            "Ollama HTTP error: %s",
            response.text if response is not None else "No response",
        )
    except requests.exceptions.RequestException:
        app.logger.exception("Ollama request failed")
    except Exception:
        app.logger.exception("Unexpected Ollama error")
    return None


NO_LLM_MESSAGE = (
    f"The local AI model ({MODEL}) did not return a response. "
    f"Check that Ollama is running at {OLLAMA}, that the model is installed "
    "(ollama list), and check the VS Code terminal for timeout or memory errors. "
    "On an 8 GB laptop, consider using llama3.2:1b."
)


@app.get("/api/health")
def health():
    """Lightweight status endpoint for the UI."""
    try:
        response = requests.get(f"{OLLAMA}/api/tags", timeout=4)
        response.raise_for_status()
        models = [m.get("name", "") for m in response.json().get("models", [])]
        installed = any(name == MODEL or name.startswith(MODEL + ":") for name in models)
        return jsonify(
            ollama="online",
            model=MODEL,
            model_installed=installed,
            message=("AI model ready" if installed else f"Run: ollama pull {MODEL}"),
        )
    except Exception:
        return jsonify(
            ollama="offline",
            model=MODEL,
            model_installed=False,
            message="Ollama is not responding. Start Ollama and try again.",
        ), 503


# ---------- auth helpers ----------
def need(*roles):
    def decorator(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            user = db.session.get(User, session["uid"]) if "uid" in session else None
            if not user:
                return jsonify(error="Please log in"), 401
            if roles and user.role not in roles:
                return jsonify(error="Not allowed"), 403
            return func(user, *args, **kwargs)
        return wrapped
    return decorator


def udict(user):
    return dict(
        id=user.id, name=user.name, email=user.email, role=user.role,
        school=user.school, programme=user.programme,
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.post("/api/register")
def register():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    name = (data.get("name") or "").strip()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return jsonify(error="Invalid email"), 400
    if len(password) < 8:
        return jsonify(error="Password needs 8+ characters"), 400
    if not name:
        return jsonify(error="Name required"), 400
    if User.query.filter_by(email=email).first():
        return jsonify(error="Email already registered"), 409
    role = data.get("role") if data.get("role") in ("student", "faculty") else "student"
    user = User(
        name=name, email=email, password=generate_password_hash(password),
        role=role, school=data.get("school"), programme=data.get("programme"),
    )
    db.session.add(user)
    db.session.commit()
    session["uid"] = user.id
    return jsonify(user=udict(user)), 201


@app.post("/api/login")
def login():
    data = request.get_json(silent=True) or {}
    user = User.query.filter_by(email=(data.get("email") or "").strip().lower()).first()
    if not user or not check_password_hash(user.password, data.get("password") or ""):
        return jsonify(error="Wrong email or password"), 401
    session.clear()
    session["uid"] = user.id
    return jsonify(user=udict(user))


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@app.get("/api/profile")
@need()
def profile(user):
    return jsonify(user=udict(user))


# ---------- main assistant: official context + general AI ----------
@app.post("/api/chat")
@need()
def chat(user):
    question = ((request.get_json(silent=True) or {}).get("message") or "").strip()
    if not question:
        return jsonify(error="Empty message"), 400

    hits = search(question, k=6)
    if hits:
        official_context = "\n\n".join(
            f"[Official DSU document: {chunk.doc.title}, page {chunk.page}]\n{chunk.text}"
            for chunk, _score in hits
        )
        prompt = f"""Answer the student's question in BOTH layers where appropriate.

OFFICIAL DSU DOCUMENT EVIDENCE:
{official_context}

STUDENT QUESTION:
{question}

Instructions:
1. First explain what the supplied official DSU documents say, if they address the question.
2. Then add a clearly labelled 'Additional explanation' using general knowledge when useful.
3. Never turn general knowledge into an official DSU rule or policy.
4. Do not invent dates, fees, deadlines, contact details or university procedures.
5. If the official documents do not answer the DSU-specific part, explicitly say it was not verified in the available documents.
6. Use simple language and examples where useful."""
        sources = sorted({f"{chunk.doc.title} - page {chunk.page}" for chunk, _ in hits})
    else:
        prompt = f"""Answer this student question using general AI knowledge.

QUESTION: {question}

Instructions:
1. Explain clearly in simple student-friendly language.
2. Give examples where useful.
3. Do not claim that your answer is official DSU information.
4. If the question asks about a DSU-specific rule, fee, date or policy that is not in the supplied information, say it cannot be verified from the available official documents."""
        sources = []

    # Include a short recent conversation window to support follow-up questions.
    previous = (Message.query.filter_by(user_id=user.id)
                .order_by(Message.id.desc()).limit(6).all())
    previous.reverse()
    history_text = "\n".join(
        f"Student: {item.question}\nAssistant: {item.answer}"
        for item in previous
    )
    if history_text:
        prompt = f"RECENT CONVERSATION (for follow-up context only):\n{history_text}\n\n{prompt}"

    answer = llm(prompt)
    if answer is None:
        return jsonify(error=NO_LLM_MESSAGE), 503

    db.session.add(Message(user_id=user.id, question=question, answer=answer))
    db.session.commit()
    return jsonify(answer=answer, sources=sources, mode="both")


@app.get("/api/conversations")
@need()
def history(user):
    messages = (Message.query.filter_by(user_id=user.id)
                .order_by(Message.id.desc()).limit(30).all())
    return jsonify(items=[
        dict(q=m.question, a=m.answer, at=m.created.isoformat())
        for m in messages
    ])


# ---------- documents ----------
def save_pdf(user, scope):
    doc = None
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename or not uploaded.filename.lower().endswith(".pdf"):
        return None, ("Choose a PDF file", 400)

    filename = uuid.uuid4().hex + ".pdf"
    path = os.path.join(BASE, "documents", filename)
    uploaded.save(path)
    try:
        with open(path, "rb") as file_obj:
            valid_pdf = file_obj.read(5) == b"%PDF-"
        if not valid_pdf:
            os.remove(path)
            return None, ("File is not a valid PDF", 400)

        doc = Document(
            title=(request.form.get("title") or uploaded.filename)[:200],
            filename=filename,
            scope=scope,
            owner_id=user.id,
            category=request.form.get("category") or "General",
        )
        db.session.add(doc)
        db.session.commit()
        count = ingest(doc, path)
        if count == 0:
            db.session.delete(doc)
            db.session.commit()
            os.remove(path)
            return None, (
                "No selectable text was found. This may be a scanned PDF; OCR is not enabled yet.",
                422,
            )
        return doc, None
    except Exception:
        app.logger.exception("PDF upload/indexing failed")
        db.session.rollback()
        if doc is not None:
            persisted_doc = db.session.get(Document, doc.id)
            if persisted_doc is not None:
                db.session.delete(persisted_doc)
                db.session.commit()
        if os.path.isfile(path):
            os.remove(path)
        return None, ("PDF processing failed. Check the VS Code terminal for details.", 500)


@app.post("/api/upload")
@need()
def upload(user):
    doc, error = save_pdf(user, "personal")
    if error:
        return jsonify(error=error[0]), error[1]
    return jsonify(id=doc.id, title=doc.title, chunks=len(doc.chunks)), 201


@app.get("/api/documents")
@need()
def documents(user):
    query = (Document.query.filter(
        (Document.scope == "official") | (Document.owner_id == user.id)
    ).order_by(Document.id.desc()))
    items = []
    for doc in query:
        chunks = document_chunks(doc)
        pages = sorted({chunk.page for chunk in chunks if chunk.page})
        items.append(dict(
            id=doc.id, title=doc.title, scope=doc.scope,
            category=doc.category, at=doc.created.strftime("%d %b %Y"),
            chunks=len(chunks), pages=len(pages),
        ))
    return jsonify(items=items)


def get_doc(user):
    doc_id = (request.get_json(silent=True) or {}).get("doc_id") or 0
    doc = db.session.get(Document, doc_id)
    if not doc or not (doc.scope == "official" or doc.owner_id == user.id):
        return None
    return doc


@app.post("/api/pdf/ask")
@need()
def pdf_ask(user):
    data = request.get_json(silent=True) or {}
    doc = get_doc(user)
    question = (data.get("question") or "").strip()
    mode = data.get("mode", "both")
    if mode not in ("document", "general", "both"):
        mode = "both"
    if not doc or not question:
        return jsonify(error="Select a document and enter a question"), 400

    hits = [] if mode == "general" else retrieve_document(doc, question, k=4, threshold=0.25)
    if mode == "document" and not hits:
        return jsonify(
            answer="I could not find a sufficiently relevant passage for this question in the selected PDF. Try using different keywords or choose Both mode for an additional general explanation.",
            sources=[], mode=mode,
        )

    context = "\n\n".join(
        f"[Textbook page {chunk.page}]\n{chunk.text}"
        for chunk, _score in hits
    )
    if mode == "document":
        prompt = f"""Answer using ONLY the supplied PDF passages.
PDF: {doc.title}
PASSAGES:
{context}
QUESTION: {question}
Explain clearly. Do not add unsupported information. If the passages are insufficient, say so. Cite page numbers from the passages."""
    elif mode == "general":
        prompt = f"""Answer using general AI knowledge only.
QUESTION: {question}
Explain clearly in student-friendly language and include examples where useful. Do not claim that this answer came from the selected PDF."""
    else:
        prompt = f"""Answer in BOTH modes for the student's question.

SELECTED PDF: {doc.title}
RELEVANT PDF PASSAGES:
{context if context else 'No sufficiently relevant passage was retrieved from the PDF.'}

QUESTION: {question}

Instructions:
1. Add a section titled 'According to the textbook' and use only the supplied passages. If no relevant passage was found, state that clearly.
2. Add a section titled 'Additional AI explanation' with a helpful general explanation, examples and simple wording.
3. Do not invent quotations or page references.
4. Do not present general AI knowledge as textbook content.
5. Keep the two sections clearly separate."""

    answer = llm(prompt)
    if answer is None:
        return jsonify(error=NO_LLM_MESSAGE), 503
    source_pages = sorted({chunk.page for chunk, _score in hits if chunk.page})
    sources = [f"{doc.title} - page {page}" for page in source_pages]
    return jsonify(answer=answer, sources=sources, mode=mode)


TASKS = {
    "summary": "Create a thorough but easy-to-study summary of these textbook passages. Use headings and bullet points. Preserve definitions, key ideas and examples.",
    "mcq": "Create exam-oriented multiple-choice questions from these textbook passages. Each question must have four options (A-D), the correct answer and a short explanation. Avoid questions whose answer is not in the passages.",
    "important": "Identify important exam questions that can be answered from these textbook passages. Include a mix of short-answer and long-answer questions where suitable.",
    "notes": "Create clear study notes from these textbook passages using headings, subheadings, definitions, bullet points and examples. Preserve the textbook's terminology.",
}



def study(user, kind):
    """Fast textbook study generation for low-memory computers."""

    doc = get_doc(user)

    if not doc:
        return jsonify(error="Select a document first"), 404

    chunks = document_chunks(doc)

    if not chunks:
        return jsonify(error="No indexed text found in this PDF"), 422

    try:
        # Select representative chunks from across the entire textbook.
        # This avoids processing hundreds of chunks individually.
        max_chunks = 16

        if len(chunks) > max_chunks:
            indices = np.linspace(
                0, len(chunks) - 1,
                num=max_chunks,
                dtype=int
            )
            selected_chunks = [chunks[i] for i in indices]
        else:
            selected_chunks = chunks

        app.logger.info(
            "Study generation: %s, document: %s, selected: %s/%s chunks",
            kind, doc.title, len(selected_chunks), len(chunks)
        )

        partial_outputs = []
        source_pages = set()

        # Four small batches instead of 226 LLM requests.
        batch_size = 4

        for start in range(0, len(selected_chunks), batch_size):

            batch = selected_chunks[start:start + batch_size]

            batch_text = "\n\n".join(
                f"[Page {chunk.page}]\n{chunk.text}"
                for chunk in batch
            )

            for chunk in batch:
                if chunk.page:
                    source_pages.add(chunk.page)

            prompt = f"""
You are DSU CampusMind AI, an academic study assistant.

Task:
{TASKS[kind]}

Selected textbook: {doc.title}

Create useful academic study material using ONLY
the following textbook content.

Preserve definitions, concepts and terminology.
Do not invent textbook information.

TEXTBOOK CONTENT:

{batch_text}

Create concise, well-organized results.
"""

            app.logger.info(
                "Processing study batch %s",
                start // batch_size + 1
            )

            result = llm(
                prompt,
                timeout=OLLAMA_TIMEOUT,
                max_tokens=250
            )

            if not result:
                return jsonify(
                    error=(
                        "Ollama could not complete the study request. "
                        "Check the VS Code terminal and Ollama status."
                    )
                ), 503

            partial_outputs.append(result)

        # Combine the small number of intermediate results.
        combined = "\n\n".join(partial_outputs)

        final_prompt = f"""
You are DSU CampusMind AI.

Prepare the final {kind} output for a student.

Textbook: {doc.title}

Use the following textbook-based results.

{combined}

Instructions:

1. Remove repeated information.
2. Use simple student-friendly language.
3. Preserve important technical terms.
4. Organize the answer with headings and numbering.
5. Do not invent textbook facts.

For IMPORTANT QUESTIONS:
Generate exactly 10 important exam questions.
Include a mixture of short-answer and long-answer
questions where suitable.

For MCQs:
Generate up to 10 questions with four options,
correct answers and short explanations.

For SUMMARY and NOTES:
Use clear headings and bullet points.
"""

        final_answer = llm(
            final_prompt,
            timeout=OLLAMA_TIMEOUT,
            max_tokens=700
        )

        if not final_answer:
            return jsonify(
                error="Final answer generation failed. Please try again."
            ), 503

        app.logger.info(
            "Study generation completed successfully: %s",
            kind
        )

        return jsonify(
            answer=final_answer,
            sources=[
                f"{doc.title} - sampled pages: "
                + ", ".join(map(str, sorted(source_pages)))
            ],
            batches=len(partial_outputs),
            sampled_chunks=len(selected_chunks),
            total_chunks=len(chunks)
        )

    except Exception:
        app.logger.exception("Study generation failed")

        return jsonify(
            error=(
                "Study generation failed. "
                "Check the VS Code terminal for details."
            )
        ), 500


@app.post("/api/pdf/summarize")
@need()
def pdf_sum(user):
    return study(user, "summary")


@app.post("/api/pdf/generate-questions")
@need()
def pdf_questions(user):
    kind = (request.get_json(silent=True) or {}).get("kind", "mcq")
    return study(user, kind if kind in TASKS else "mcq")


# ---------- announcements and admin ----------
@app.get("/api/announcements")
@need()
def announcements(user):
    rows = Announcement.query.order_by(Announcement.id.desc()).limit(10)
    return jsonify(items=[
        dict(title=row.title, body=row.body, at=row.created.strftime("%d %b %Y"))
        for row in rows
    ])


@app.post("/api/admin/announcements")
@need("admin")
def add_announcement(user):
    data = request.get_json(silent=True) or {}
    if not data.get("title"):
        return jsonify(error="Title required"), 400
    db.session.add(Announcement(
        title=data["title"][:200], body=data.get("body", "")
    ))
    db.session.commit()
    return jsonify(ok=True), 201


@app.post("/api/admin/documents")
@need("admin")
def admin_upload(user):
    doc, error = save_pdf(user, "official")
    if error:
        return jsonify(error=error[0]), error[1]
    rebuild()
    return jsonify(id=doc.id, title=doc.title, chunks=len(doc.chunks)), 201


@app.delete("/api/admin/documents/<int:document_id>")
@need("admin")
def admin_delete(user, document_id):
    doc = db.session.get(Document, document_id)
    if not doc:
        return jsonify(error="Not found"), 404
    path = os.path.join(BASE, "documents", doc.filename or "")
    if os.path.isfile(path):
        os.remove(path)
    db.session.delete(doc)
    db.session.commit()
    rebuild()
    return jsonify(ok=True)


@app.get("/api/admin/users")
@need("admin")
def admin_users(user):
    return jsonify(items=[udict(item) for item in User.query.all()])


@app.get("/api/admin/dashboard")
@need("admin")
def admin_dashboard(user):
    return jsonify(
        users=User.query.count(),
        documents=Document.query.filter_by(scope="official").count(),
        queries=Message.query.count(),
    )


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error=f"PDF is too large. Maximum upload size is {MAX_UPLOAD_MB} MB."), 413


with app.app_context():
    db.create_all()
    if not User.query.filter_by(role="admin").first():
        db.session.add(User(
            name="Administrator",
            email="admin@dsu.local",
            password=generate_password_hash("Admin@12345"),
            role="admin",
        ))
        db.session.commit()
    rebuild()


if __name__ == "__main__":
    # Do not enable Flask debug mode for a project containing user accounts.
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
