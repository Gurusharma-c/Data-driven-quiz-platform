
# Data Driven Quiz Platform

## Stacks used
- Python 3.11+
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

For development and tests:

```bash
pip install -r requirements-dev.txt
pytest
```

Set `SECRET_KEY` to a random value of at least 32 characters before starting the application.
Set `FLASK_DEBUG=true` only for local development. Debug mode disables secure-only session cookies.
Set `QUIZ_TIMER_GRACE_SECONDS` from 0 to 30 to configure timing grace; default is 5 seconds.
Set `PUBLIC_BASE_URL` to the trusted application URL for password reset links.
Enable SMTP with `MAIL_ENABLED=true` to deliver reset emails. Use HTTPS outside development.
Reset requests are limited to 3 per email per hour.
Reset tokens expire after 30 minutes and are stored only as hashes.

```bash
python app.py
```

Quiz attempts start on the server when a student opens a quiz. Overall limits use that timestamp.
Overall submissions after the configured limit plus grace are recorded with zero score and flagged late.
Per-question answers are saved with server timestamps and rejected after their question limit plus grace.
Refreshing a quiz resumes its active attempt and does not reset its timers. A completed attempt cannot be submitted twice.
The host report still uses its separate 120-minute timer, can send earlier after all students submit,
and retains its existing overall-expiry check from quiz publication time. It does not use student attempt start times.

`GEMINI_API_KEY` is required for RAG indexing, question generation, and grounding validation.
Quiz hosts can follow this workflow from the quiz editor:

1. Upload one PDF or UTF-8 TXT source document to the quiz. Uploads stay outside `static/`;
   the default maximum file size is 10 MiB.
2. Select **Index document** to create embeddings and store vectors in persistent ChromaDB.
3. Enter a topic, choose easy, medium, or hard difficulty, select 10, 20, or 30 questions, and generate.
   The service retrieves source chunks and validates generated questions against their content.
4. Review and edit drafts, select the questions to keep, then save them. Drafts remain private
   and do not become part of the student quiz until saved.
5. Publish the quiz manually using its existing **Publish** action.

Configure `RAG_MAX_UPLOAD_BYTES`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, and `RAG_STORAGE_DIR` in `.env`.
Optionally set `RAG_EMBEDDING_MODEL` (`gemini-embedding-001` by default) and
`RAG_GENERATION_MODEL` (`gemini-2.5-flash` by default).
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
![Welcome Page](Screeenshot/Welcomepage.png)

### Classroom Page
![Classroom Page](Screeenshot/Classroompage.png)

### Create Quiz Page
![Create Quiz Page](Screeenshot/createquizpage.png)

### Dashboard
![Dashboard](Screeenshot/Dashboard.png)

### Mail Summary
![Mail Summary](Screeenshot/Mailnotification.png)

### Report Mail
![Report Mail](Screeenshot/reportmail.png)

### Report Mail Example
![Report Mail Example](Screeenshot/reportmail1.png)

## Author
Gurusharma