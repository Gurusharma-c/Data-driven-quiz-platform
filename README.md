
  DATA DRIVEN QUIZ PLATFORM 

## Stacks used 
 - Python 
 - Flask 
 - SQLite  
 - HTML/CSS/JavaScript

## Features
- Real-time quiz hosting
- Leaderboard
- Topic-wise analytics
- Automated SMTP email reporting


Installation :

```bash
pip install -r requirements.txt
```

Set `SECRET_KEY` to a random value of at least 32 characters before starting the application.
Set `FLASK_DEBUG=true` only for local development. Debug mode disables secure-only session cookies.
Set `QUIZ_TIMER_GRACE_SECONDS` from 0 to 30 to configure timing grace; default is 5 seconds.

```bash
python app.py
```

Quiz attempts start on the server when a student opens a quiz. Overall limits use that timestamp.
Overall submissions after the configured limit plus grace are recorded with zero score and flagged late.
Per-question answers are saved with server timestamps and rejected after their question limit plus grace.
Refreshing a quiz resumes its active attempt and does not reset its timers. A completed attempt cannot be submitted twice.
The host report still uses its separate 120-minute timer, can send earlier after all students submit,
and retains its existing overall-expiry check from quiz publication time. It does not use student attempt start times.

Quiz hosts can upload one PDF or UTF-8 TXT source document per quiz from the quiz editor.
Uploads are stored outside `static/`; default maximum file size is 10 MiB.
Configure `RAG_MAX_UPLOAD_BYTES`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, and `RAG_STORAGE_DIR` in `.env`.
Set `GEMINI_API_KEY`, optionally `RAG_EMBEDDING_MODEL` (`gemini-embedding-001` by default),
and `RAG_GENERATION_MODEL` (`gemini-2.5-flash` by default).
Index and retrieval services use ChromaDB persisted under `RAG_STORAGE_DIR/chroma`.
SQLite stores chunk metadata; extracted text remains in the private source file and ChromaDB.
Indexing re-extracts text from that file, so keep chunk size and overlap unchanged between upload and indexing.
Teacher indexing, generation, and review validation run synchronously with UI loading states.
No background-job system or status endpoint is used; indexing locks coordinate threads only within one process.

## Usage
1. Start the application
2. Create or join a quiz
3. View leaderboard and analytics
4. Receive automated email reports


## Screenshots

### Welcome Page
![Welcome Page](Screenshot/Welcomepage.png)

### Classroom Page
![Classroom Page](Screenshot/Classroompage.png)

### Create Quiz Page
![Create Quiz Page](Screenshot/createquizpage.png)

### Dashboard
![Dashboard](Screenshot/Dashboard.png)

### Mail Summary
![Mail Summary](Screenshot/Mailnotification.png)

### Report Mail
![Report Mail](Screenshot/reportmail.png)

### Report Mail Example
![Report Mail Example](Screenshot/reportmail1.png)

## Author
Gurusharma