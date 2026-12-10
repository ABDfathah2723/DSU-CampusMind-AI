DSU CampusMind AI - Updated files

Files in this package:
- app.py
- templates/index.html

How to apply:
1. Make a backup copy of your existing project folder.
2. Replace your existing app.py with this app.py.
3. Replace your existing templates/index.html with this templates/index.html.
4. Keep your existing database/, documents/, and venv/ folders. Do not delete them.
5. Keep your existing requirements.txt unless you need to reinstall dependencies.

Run:
  ollama list
  ollama pull llama3.1
  python app.py

Open:
  http://127.0.0.1:5000

If Ollama is not running automatically, open another terminal and run:
  ollama serve

Important:
- The updated code keeps the existing SQLite table structure and should work with your current campusmind.db.
- The first run may take longer because SentenceTransformer may need to load/download its embedding model.
- PDF upload extracts selectable text only. Scanned PDFs need OCR, which is not included in this version.
- Study tools process indexed chunks in batches. Very large books can take several minutes and use substantial RAM/model context.
- The default admin login in a brand-new database is admin@dsu.local / Admin@12345. Change it before sharing or deploying. Your existing database keeps its existing admin account and password.
- Keep database/secret.key private. Do not publish the database or secret key.
