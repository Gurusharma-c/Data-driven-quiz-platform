# config.py - Application configuration
# Suitable for college project and local development
import os
from urllib.parse import urlsplit
from dotenv import load_dotenv
load_dotenv()

# Base directory of the application
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# SQLite database path (persistent file for data storage)
DATABASE = os.path.join(BASE_DIR, 'quiz_classroom.db')

# Secret key must be supplied by the deployment environment.
SECRET_KEY = os.environ.get('SECRET_KEY')
if not SECRET_KEY or len(SECRET_KEY) < 32:
    raise RuntimeError('SECRET_KEY must be set to at least 32 characters.')

# Session configuration
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = 'Lax'
FLASK_DEBUG = os.environ.get('FLASK_DEBUG', 'false').strip().lower() in {
    '1', 'true', 'yes', 'on',
}
SESSION_COOKIE_SECURE = not FLASK_DEBUG
QUIZ_TIMER_GRACE_SECONDS = int(os.environ.get('QUIZ_TIMER_GRACE_SECONDS', '5'))
if not 0 <= QUIZ_TIMER_GRACE_SECONDS <= 30:
    raise RuntimeError('QUIZ_TIMER_GRACE_SECONDS must be between 0 and 30.')
RAG_MAX_UPLOAD_BYTES = int(os.environ.get('RAG_MAX_UPLOAD_BYTES', str(10 * 1024 * 1024)))
RAG_CHUNK_SIZE = int(os.environ.get('RAG_CHUNK_SIZE', '1000'))
RAG_CHUNK_OVERLAP = int(os.environ.get('RAG_CHUNK_OVERLAP', '200'))
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '').strip()
RAG_GENERATION_MODEL = os.environ.get(
    'RAG_GENERATION_MODEL', 'gemini-2.5-flash'
).strip()
RAG_EMBEDDING_MODEL = os.environ.get(
    'RAG_EMBEDDING_MODEL', 'gemini-embedding-001'
).strip()
RAG_STORAGE_DIR = os.path.abspath(os.path.join(
    BASE_DIR,
    os.environ.get('RAG_STORAGE_DIR', os.path.join('instance', 'rag_documents')),
))
if RAG_MAX_UPLOAD_BYTES < 1:
    raise RuntimeError('RAG_MAX_UPLOAD_BYTES must be positive.')
if RAG_CHUNK_SIZE < 1 or not 0 <= RAG_CHUNK_OVERLAP < RAG_CHUNK_SIZE:
    raise RuntimeError('RAG_CHUNK_SIZE must be positive and overlap must be smaller than chunk size.')
if not RAG_EMBEDDING_MODEL:
    raise RuntimeError('RAG_EMBEDDING_MODEL must not be empty.')
if not RAG_GENERATION_MODEL:
    raise RuntimeError('RAG_GENERATION_MODEL must not be empty.')

# SMTP email reporting (see .env.example)

MAIL_ENABLED = os.environ.get('MAIL_ENABLED', 'False').lower() == 'true'
MAIL_SERVER = os.environ.get('MAIL_SERVER', 'smtp.gmail.com')
MAIL_PORT = int(os.environ.get('MAIL_PORT', '587'))
MAIL_USE_TLS = os.environ.get('MAIL_USE_TLS', 'True').lower() == 'true'
MAIL_USE_SSL = os.environ.get('MAIL_USE_SSL', 'False').lower() == 'true'
MAIL_USERNAME = os.environ.get('MAIL_USERNAME', '')
MAIL_PASSWORD = os.environ.get('MAIL_PASSWORD', '')
MAIL_DEFAULT_SENDER = os.environ.get('MAIL_DEFAULT_SENDER', 'noreply@quizclassroom.local')
APP_NAME = os.environ.get('APP_NAME', 'Quiz Classroom')
PUBLIC_BASE_URL = os.environ.get('PUBLIC_BASE_URL', '').strip().rstrip('/')
if PUBLIC_BASE_URL:
    public_url = urlsplit(PUBLIC_BASE_URL)
    if (
        public_url.scheme not in {'http', 'https'}
        or (public_url.scheme != 'https' and not FLASK_DEBUG)
        or not public_url.netloc
        or public_url.username
        or public_url.password
        or public_url.query
        or public_url.fragment
    ):
        raise RuntimeError('PUBLIC_BASE_URL must be trusted and use HTTPS outside development.')

