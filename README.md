# Data-Driven Quiz Platform

A web-based classroom and quiz management platform built with **Python Flask**, featuring timed quizzes, classroom management, performance analytics, and AI-powered question generation using **Retrieval-Augmented Generation (RAG)**.

**Live Demo:** https://data-driven-quiz-platform.onrender.com  
**GitHub Repository:** https://github.com/Gurusharma-c/Data-driven-quiz-platform

---

## Technology Stack

| Category | Technologies |
|---|---|
| Backend | Python 3.11+, Flask |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Relational Database | SQLite |
| Vector Database | ChromaDB |
| AI Integration | Google Gemini API (`google-genai`) |
| Embeddings | `gemini-embedding-001` |
| Question Generation | `gemini-2.5-flash` |
| Document Processing | pypdf |
| Production Server | Gunicorn |
| Testing | pytest |
| Deployment | Render |
| Version Control | Git and GitHub |

## Features

### 1. User and Classroom Management
- User registration and login.
- Create and join classrooms using unique join codes.
- Manage multiple quizzes within a classroom.
- Track classroom participation.

### 2. Quiz Management
- Create, edit, and publish quizzes.
- Support multiple-choice questions.
- Randomized question ordering.
- Overall quiz timers and per-question timers.
- Automatic saving of quiz progress.
- Resume active attempts without resetting timers.

### 3. Results and Analytics
- Quiz history and answer review.
- Correct and incorrect answer tracking.
- Leaderboard and performance insights.
- Topic-wise performance analysis.
- Classroom participation information.

### 4. Automated Email Reporting
- SMTP-based email functionality.
- Host reports include top performers, lowest scores, and topic-level performance insights.
- Forgot-password email functionality.
- Email can be enabled or disabled through environment configuration.

**Deployment note:** Email is disabled on the current Render Free deployment (`MAIL_ENABLED=False`) because common SMTP ports are blocked on that tier. Email functionality is part of the application, but hosted email delivery is not currently active.

### 5. AI-Powered Question Generation Using RAG

The platform includes a Retrieval-Augmented Generation (RAG) workflow that generates quiz questions from uploaded learning material.

**Supported documents:**
- PDF
- UTF-8 TXT

**RAG workflow:**

1. Upload a PDF or TXT document through the quiz editor.
2. Extract text using pypdf for PDF files.
3. Split the extracted text into smaller chunks.
4. Generate vector embeddings using Google's Gemini embedding model.
5. Store vectors in persistent ChromaDB.
6. Retrieve relevant document chunks based on the requested topic.
7. Generate quiz questions using Gemini.
8. Validate generated questions against the retrieved source content.
9. Review and edit generated drafts.
10. Select and save questions before manually publishing the quiz.

**RAG technologies:**
- Google Gemini API
- `google-genai`
- `gemini-embedding-001`
- `gemini-2.5-flash`
- ChromaDB
- pypdf

Generated drafts remain private until saved. Questions do not become part of the student quiz automatically; the host must save them and publish the quiz manually.

### 6. Security and Validation
- Secret key configured through environment variables.
- Password reset tokens are stored as hashes.
- Password reset tokens expire after 30 minutes.
- Password reset requests are rate-limited to 3 per email per hour.
- Uploaded documents are stored outside the public `static/` directory.
- RAG upload size is configurable.
- Production deployment uses HTTPS.
- Debug mode is disabled in production.

---

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gurusharma-c/Data-driven-quiz-platform.git
cd Data-driven-quiz-platform
```

### 2. Create a virtual environment

Python 3.11 or later is required.

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Configure the required values:

```env
SECRET_KEY=YOUR_RANDOM_SECRET_KEY
FLASK_DEBUG=True

GEMINI_API_KEY=YOUR_GEMINI_API_KEY

PUBLIC_BASE_URL=http://127.0.0.1:5000

MAIL_ENABLED=False

RAG_EMBEDDING_MODEL=gemini-embedding-001
RAG_GENERATION_MODEL=gemini-2.5-flash

RAG_MAX_UPLOAD_BYTES=10485760
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200
RAG_STORAGE_DIR=instance/rag_documents
```

Generate a secure secret key using:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Replace the placeholder values with your own configuration.

**Important:**
- A secret key of at least 32 characters is required.
- `GEMINI_API_KEY` is required for RAG indexing, question generation, and grounding validation.
- Set `FLASK_DEBUG=False` in production.
- Use HTTPS for `PUBLIC_BASE_URL` outside local development.
- Never commit `.env` or expose API keys and passwords on GitHub.

### 5. Run the application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## Testing

The project includes automated tests using pytest.

Run the test suite:

```bash
pytest
```

For detailed test output:

```bash
pytest -v
```

Test coverage includes project functionality and RAG-related workflows.

---

## Important Application Behaviour

### Quiz Timing
- Quiz attempts start on the server when a student opens a quiz.
- Overall time limits use the attempt start timestamp.
- Overall submissions after the configured limit plus grace are recorded with zero score and flagged late.
- Per-question answers are saved with server timestamps.
- Answers submitted after the question limit plus grace are rejected.
- Refreshing a quiz resumes the active attempt without resetting its timers.
- A completed attempt cannot be submitted twice.
- `QUIZ_TIMER_GRACE_SECONDS` can be configured from 0 to 30 seconds. Default: 5 seconds.

The host report uses its separate 120-minute timer. It can be sent earlier after all students submit and retains its existing overall-expiry check from quiz publication time.

### RAG Configuration

The following environment variables control document processing:

| Variable | Purpose |
|---|---|
| `RAG_MAX_UPLOAD_BYTES` | Maximum document upload size |
| `RAG_CHUNK_SIZE` | Text chunk size |
| `RAG_CHUNK_OVERLAP` | Overlap between chunks |
| `RAG_STORAGE_DIR` | RAG storage directory |
| `RAG_EMBEDDING_MODEL` | Embedding model |
| `RAG_GENERATION_MODEL` | Question-generation model |

Default models:
- Embedding: `gemini-embedding-001`
- Generation: `gemini-2.5-flash`

ChromaDB is persisted under:

```text
RAG_STORAGE_DIR/chroma
```

SQLite stores chunk metadata. Extracted text remains in the private source file and ChromaDB.

Indexing re-extracts text from the source file. Keep chunk size and overlap unchanged between upload and indexing.

Teacher indexing, generation, and review validation run synchronously with UI loading states. The application does not use a separate background-job system or status endpoint. Indexing locks coordinate threads within one process only.

---

## Deployment

The application is deployed on **Render** using Gunicorn.

**Live URL:** https://data-driven-quiz-platform.onrender.com

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
gunicorn wsgi:app --bind 0.0.0.0:$PORT
```

The `wsgi.py` entry point imports the Flask application and initializes the database during startup.

### Deployment Environment Variables

Configure the required secrets and settings through the Render dashboard, not in source code.

Important variables:
- `SECRET_KEY`
- `GEMINI_API_KEY`
- `FLASK_DEBUG=False`
- `MAIL_ENABLED=False`
- `PUBLIC_BASE_URL=https://data-driven-quiz-platform.onrender.com`

### Deployment Limitations

The current application runs on Render's Free tier.

- The free service may spin down after inactivity, causing a delay on the first request.
- The filesystem is ephemeral without a persistent disk.
- SQLite data, ChromaDB storage, and uploaded documents may be lost after restarts, replacements, or redeployments.
- Email delivery is disabled in the current deployment.
- Free-tier CPU and memory limits may affect large document processing and AI operations.

The hosted application is intended as a portfolio demonstration. Its data should not be considered permanently stored.

## Project Structure

```text
Data-driven-quiz-platform/
│
├── app.py
├── config.py
├── db.py
├── wsgi.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
│
├── templates/
├── static/
├── tests/
│   ├── test_rag_schema.py
│   └── test_rag_teacher_workflow.py
│
└── instance/
    └── rag_documents/
```

*This is a simplified overview of important project files and directories.*

---

## Future Improvements

- Migrate SQLite to managed PostgreSQL for durable relational storage.
- Use persistent object storage for uploaded documents.
- Use managed or persistent vector storage for RAG.
- Integrate a supported email delivery provider.
- Add monitoring and structured logging.
- Expand automated integration and end-to-end testing.
- Improve evaluation of AI-generated question quality.

---

Developed as a full-stack Python and AI project, combining classroom-based quiz management with document-grounded AI question generation.

**Live Demo:** https://data-driven-quiz-platform.onrender.com

**Repository:** https://github.com/Gurusharma-c/Data-driven-quiz-platform

## Screenshots

### Welcome Page
![Welcome Page](Screeenshot/Welcomepage.png)

### Classroom Page
![Classroom Page](Screeenshot/Classroompage.png)

### Create Quiz Page
![Create Quiz Page](Screeenshot/createquizpage.png)

### Dashboard
![Dashboard](Screeenshot/Dashboard.png)

### rag
![rag](Screeenshot/RAG.png)

### AI generation
![AI generation](Screeenshot/AIgeneration.png)

### Mail Summary
![Mail Summary](Screeenshot/Mailnotification.png)

### Report Mail
![Report Mail](Screeenshot/reportmail.png)

### Report Mail Example
![Report Mail Example](Screeenshot/reportmail1.png)

## Author
Gurusharma
