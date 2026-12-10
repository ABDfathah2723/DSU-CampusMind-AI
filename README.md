# DSU CampusMind AI

University assistant using RAG: PyMuPDF -> chunks -> Sentence Transformers -> FAISS -> Ollama (Llama 3.1).

## Setup (Windows 11, VS Code)
1. Install Python 3.10-3.12 (tick "Add to PATH") from python.org.
2. Install Ollama from ollama.com, then in a terminal: `ollama pull llama3.1`
3. Open this folder in VS Code, open a terminal, run: `run.bat`
   (first run downloads libraries and a small embedding model, so it takes a few minutes)
4. Open http://localhost:5000

## First use
- Admin login: admin@dsu.local / Admin@12345 (change it: see below).
- Admin tab -> upload official DSU PDFs (brochure, rules, etc.). Only these power the Assistant tab.
- Register a student account, ask questions in Assistant, upload personal PDFs in PDF Assistant.

## Test questions
- "What programmes does DSU offer?" (after uploading the brochure)
- "What is the capital of Mars?" -> must say verified information not found
- PDF Assistant: Summarize, MCQs, Important Qs, Notes
- Student account must get "Not allowed" on /api/admin/users.

## Change admin password
Edit the default in app.py (bottom), delete database/campusmind.db, run again.

## How it works
- Upload -> text per page -> 200-word chunks -> embeddings stored in SQLite -> FAISS index (rebuilt on every official upload/delete).
- Question -> embedding -> top 4 chunks -> prompt to Ollama -> answer + document name + page.
- No match found -> no AI call, says information not available.

## Troubleshooting
- "AI model not reachable": start Ollama, check `ollama list`.
- Slow answers: use a smaller model: `set OLLAMA_MODEL=llama3.2` before running.
