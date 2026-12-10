# db.py - Database initialization and helper functions
# Uses SQLite for portability and zero-config setup (ideal for college projects)

import sqlite3
import os
from contextlib import contextmanager
from config import DATABASE

def get_connection():
    """Return a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row  # Return rows as dict-like objects
    conn.execute('PRAGMA foreign_keys = ON')
    return conn

@contextmanager
def get_db():
    """Context manager for database connections (auto-commit/rollback)."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _column_exists(cur, table, column):
    cur.execute(f'PRAGMA table_info({table})')
    return any(row[1] == column for row in cur.fetchall())

def _table_exists(cur, table):
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    )
    return cur.fetchone() is not None

def run_migrations(conn):
    """Apply incremental schema migrations for existing databases."""
    cur = conn.cursor()

    if _table_exists(cur, 'quiz_attempts') and not _column_exists(cur, 'quiz_attempts', 'is_late'):
        cur.execute('ALTER TABLE quiz_attempts ADD COLUMN is_late INTEGER NOT NULL DEFAULT 0')

    if _table_exists(cur, 'quiz_attempts'):
        if not _column_exists(cur, 'quiz_attempts', 'question_order_json'):
            cur.execute('ALTER TABLE quiz_attempts ADD COLUMN question_order_json TEXT')
        cur.execute('''
            CREATE UNIQUE INDEX IF NOT EXISTS idx_quiz_attempts_one_active
            ON quiz_attempts(user_id, quiz_id)
            WHERE submitted_at IS NULL
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS quiz_attempt_question_state (
                attempt_id INTEGER NOT NULL,
                question_id INTEGER NOT NULL,
                started_at TIMESTAMP NOT NULL,
                selected_option_id INTEGER,
                answered_at TIMESTAMP,
                PRIMARY KEY (attempt_id, question_id),
                FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE CASCADE
            )
        ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS rag_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quiz_id INTEGER NOT NULL UNIQUE,
            uploaded_by_user_id INTEGER NOT NULL,
            original_filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            file_type TEXT NOT NULL CHECK(file_type IN ('pdf', 'txt')),
            file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes >= 0),
            checksum_sha256 TEXT NOT NULL CHECK(length(checksum_sha256) = 64),
            processing_status TEXT NOT NULL DEFAULT 'pending'
                CHECK(processing_status IN ('pending', 'processing', 'completed', 'failed')),
            error_message TEXT,
            chunk_count INTEGER NOT NULL DEFAULT 0 CHECK(chunk_count >= 0),
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
            FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id)
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS rag_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL CHECK(chunk_index >= 0),
            source_page_number INTEGER CHECK(source_page_number IS NULL OR source_page_number > 0),
            chroma_vector_id TEXT UNIQUE,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (document_id, chunk_index),
            FOREIGN KEY (document_id) REFERENCES rag_documents(id) ON DELETE CASCADE
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS rag_question_drafts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quiz_id INTEGER NOT NULL,
            created_by_user_id INTEGER NOT NULL,
            topic TEXT NOT NULL,
            draft_json TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
            FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            expires_at TIMESTAMP NOT NULL,
            used_at TIMESTAMP,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS password_reset_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_key TEXT NOT NULL,
            requested_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    if not _column_exists(cur, 'questions', 'topic'):
        cur.execute("ALTER TABLE questions ADD COLUMN topic TEXT NOT NULL DEFAULT 'General'")

    if not _table_exists(cur, 'quiz_attendance'):
        cur.execute("""
            CREATE TABLE quiz_attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'present' CHECK(status IN ('present', 'absent')),
                started_at TIMESTAMP,
                submitted_at TIMESTAMP,
                attempt_id INTEGER,
                UNIQUE(quiz_id, user_id),
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE SET NULL
            )
        """)

    if not _table_exists(cur, 'quiz_summary_reports'):
        cur.execute("""
            CREATE TABLE quiz_summary_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL UNIQUE,
                classroom_id INTEGER NOT NULL,
                total_students INTEGER NOT NULL DEFAULT 0,
                total_participants INTEGER NOT NULL DEFAULT 0,
                present_count INTEGER NOT NULL DEFAULT 0,
                absent_count INTEGER NOT NULL DEFAULT 0,
                attendance_percentage REAL NOT NULL DEFAULT 0,
                average_score REAL,
                highest_score INTEGER,
                lowest_score INTEGER,
                top_performers_json TEXT NOT NULL DEFAULT '[]',
                topic_breakdown_json TEXT NOT NULL DEFAULT '[]',
                report_data_json TEXT,
                generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE
            )
        """)

    if not _table_exists(cur, 'quiz_attempt_allowances'):
        cur.execute("""
            CREATE TABLE quiz_attempt_allowances (
                quiz_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                extra_attempts INTEGER NOT NULL DEFAULT 0,
                granted_by INTEGER,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (quiz_id, user_id),
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (granted_by) REFERENCES users(id)
            )
        """)

    if not _table_exists(cur, 'quiz_email_deliveries'):
        cur.execute("""
            CREATE TABLE quiz_email_deliveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL UNIQUE,
                classroom_id INTEGER NOT NULL,
                report_id INTEGER,
                trigger_reason TEXT NOT NULL,
                recipient_email TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'sent', 'failed')),
                error_message TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                sent_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE,
                FOREIGN KEY (report_id) REFERENCES quiz_summary_reports(id) ON DELETE SET NULL
            )
        """)

    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_attendance_quiz ON quiz_attendance(quiz_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_attendance_user ON quiz_attendance(user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_attendance_quiz_user ON quiz_attendance(quiz_id, user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_reports_classroom ON quiz_summary_reports(classroom_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_reports_generated ON quiz_summary_reports(generated_at)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_attempts_quiz_user ON quiz_attempts(quiz_id, user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_attempts_user_submitted ON quiz_attempts(user_id, submitted_at)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_questions_quiz_topic ON questions(quiz_id, topic)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quizzes_classroom_published ON quizzes(classroom_id, is_published)')

    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_email_deliveries_status ON quiz_email_deliveries(status)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_quiz_email_deliveries_quiz ON quiz_email_deliveries(quiz_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_rag_documents_uploaded_by ON rag_documents(uploaded_by_user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_rag_documents_status_created ON rag_documents(processing_status, created_at)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_page ON rag_chunks(document_id, source_page_number)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_rag_question_drafts_quiz_owner ON rag_question_drafts(quiz_id, created_by_user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_user ON password_reset_tokens(user_id)')
    cur.execute('CREATE INDEX IF NOT EXISTS idx_password_reset_requests_key_time ON password_reset_requests(email_key, requested_at)')

def init_db():
    """Create all tables if they do not exist."""
    with get_db() as conn:
        cur = conn.cursor()

        # Users table - stores registered users (single role system)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Classrooms - each has a host and a unique join code
        cur.execute("""
            CREATE TABLE IF NOT EXISTS classrooms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                code TEXT UNIQUE NOT NULL,
                host_id INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (host_id) REFERENCES users(id)
            )
        """)

        # Classroom members - users who joined via code
        cur.execute("""
            CREATE TABLE IF NOT EXISTS classroom_members (
                classroom_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (classroom_id, user_id),
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        # Quizzes - belong to a classroom; timing_mode: 'overall' | 'per_question'
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quizzes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                classroom_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                timing_mode TEXT NOT NULL CHECK(timing_mode IN ('overall', 'per_question')),
                overall_time_seconds INTEGER,
                is_published INTEGER NOT NULL DEFAULT 0,
                published_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id)
            )
        """)

        # Questions - each belongs to a quiz; optional per-question time limit + topic
        cur.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT 'General',
                time_limit_seconds INTEGER,
                order_index INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
            )
        """)

        # Options - multiple choice options; one correct per question
        cur.execute("""
            CREATE TABLE IF NOT EXISTS options (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id INTEGER NOT NULL,
                option_text TEXT NOT NULL,
                is_correct INTEGER NOT NULL DEFAULT 0,
                order_index INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (question_id) REFERENCES questions(id)
            )
        """)

        # Quiz attempts - one record per user per quiz attempt
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                quiz_id INTEGER NOT NULL,
                started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                submitted_at TIMESTAMP,
                score INTEGER NOT NULL DEFAULT 0,
                total_questions INTEGER NOT NULL DEFAULT 0,
                time_taken_seconds INTEGER,
                answers_json TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
            )
        """)

        # Quiz attendance - present when student starts or submits
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quiz_attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'present' CHECK(status IN ('present', 'absent')),
                started_at TIMESTAMP,
                submitted_at TIMESTAMP,
                attempt_id INTEGER,
                UNIQUE(quiz_id, user_id),
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE SET NULL
            )
        """)

        # Quiz summary reports - generated after submissions
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quiz_summary_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL UNIQUE,
                classroom_id INTEGER NOT NULL,
                total_students INTEGER NOT NULL DEFAULT 0,
                total_participants INTEGER NOT NULL DEFAULT 0,
                present_count INTEGER NOT NULL DEFAULT 0,
                absent_count INTEGER NOT NULL DEFAULT 0,
                attendance_percentage REAL NOT NULL DEFAULT 0,
                average_score REAL,
                highest_score INTEGER,
                lowest_score INTEGER,
                top_performers_json TEXT NOT NULL DEFAULT '[]',
                topic_breakdown_json TEXT NOT NULL DEFAULT '[]',
                report_data_json TEXT,
                generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE
            )
        """)

        # Extra attempts granted by host (default is 1 attempt per quiz per user)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quiz_attempt_allowances (
                quiz_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                extra_attempts INTEGER NOT NULL DEFAULT 0,
                granted_by INTEGER,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (quiz_id, user_id),
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (granted_by) REFERENCES users(id)
            )
        """)

        # Email delivery log — one report email per quiz session
        cur.execute("""
            CREATE TABLE IF NOT EXISTS quiz_email_deliveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id INTEGER NOT NULL UNIQUE,
                classroom_id INTEGER NOT NULL,
                report_id INTEGER,
                trigger_reason TEXT NOT NULL,
                recipient_email TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'sent', 'failed')),
                error_message TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                sent_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
                FOREIGN KEY (classroom_id) REFERENCES classrooms(id) ON DELETE CASCADE,
                FOREIGN KEY (report_id) REFERENCES quiz_summary_reports(id) ON DELETE SET NULL
            )
        """)

        run_migrations(conn)
        conn.commit()
