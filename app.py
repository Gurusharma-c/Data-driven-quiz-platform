# app.py - Main Flask application for Quiz Classroom
# Routes: welcome, auth, dashboard, classroom, quiz create/take/results, history

import json
import random
import string
import sqlite3
from functools import wraps

from flask import (
    Flask,
    request,
    redirect,
    url_for,
    render_template,
    session,
    flash,
    jsonify,
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import generate_password_hash, check_password_hash

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from config import (
    FLASK_DEBUG,
    QUIZ_TIMER_GRACE_SECONDS,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_MAX_UPLOAD_BYTES,
    RAG_STORAGE_DIR,
    SECRET_KEY,
    SESSION_COOKIE_HTTPONLY,
    SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE,
)
from db import get_db, init_db
from rag_ingestion_service import (
    DocumentIngestionError,
    process_document,
    store_document,
)
from email_report_service import on_quiz_published, on_quiz_submitted, recover_pending_quiz_emails, send_test_email
from analytics import (
    TOPIC_SUGGESTIONS,
    classification_css,
    compute_topic_stats_for_attempt,
    compute_user_topic_stats,
    record_quiz_start,
    record_quiz_submit,
    get_quiz_attendance_detail,
    get_quiz_attendance_summary,
    generate_or_update_quiz_report,
    get_quiz_report,
    get_host_classroom_analytics,
    get_attendance_history,
    get_attempt_status,
    grant_extra_attempt,
)

import logging

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=SESSION_COOKIE_HTTPONLY,
    SESSION_COOKIE_SAMESITE=SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
    MAX_CONTENT_LENGTH=RAG_MAX_UPLOAD_BYTES + 64 * 1024,
)
csrf = CSRFProtect(app)
app.jinja_env.globals['classification_css'] = classification_css


@app.errorhandler(RequestEntityTooLarge)
def request_entity_too_large(_error):
    return 'Upload exceeds the configured request size limit.', 413


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def host_required(classroom_id_param='classroom_id'):
    """Decorator: require user to be the host of the classroom."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            classroom_id = kwargs.get(classroom_id_param)
            if classroom_id is None:
                flash('Invalid classroom.', 'error')
                return redirect(url_for('dashboard'))
            user = get_current_user()
            if not user:
                return redirect(url_for('welcome'))
            with get_db() as conn:
                cur = conn.cursor()
                cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
                row = cur.fetchone()
            if not row or row['host_id'] != user['id']:
                flash('Not allowed.', 'error')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return wrapped
    return decorator


def login_required(f):
    """Decorator: require user to be logged in."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to continue.', 'info')
            return redirect(url_for('welcome'))
        return f(*args, **kwargs)
    return wrapped


def get_current_user():
    """Return current user dict or None."""
    if 'user_id' not in session:
        return None
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, username, email FROM users WHERE id = ?', (session['user_id'],))
        row = cur.fetchone()
        return dict(row) if row else None


def generate_classroom_code():
    """Generate a unique 6-character alphanumeric classroom code."""
    with get_db() as conn:
        cur = conn.cursor()
        for _ in range(50):
            code = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
            cur.execute('SELECT id FROM classrooms WHERE code = ?', (code,))
            if cur.fetchone() is None:
                return code
        return ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))


def _elapsed_seconds(cur, started_at):
    cur.execute(
        "SELECT (julianday('now') - julianday(?)) * 86400 AS elapsed_seconds",
        (started_at,),
    )
    row = cur.fetchone()
    return max(0.0, float(row['elapsed_seconds'] or 0))


# ---------------------------------------------------------------------------
# Welcome & Auth
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    """Redirect root to welcome or dashboard."""
    if session.get('user_id'):
        return redirect(url_for('dashboard'))
    return redirect(url_for('welcome'))


@app.route('/welcome')
def welcome():
    """Welcome page with Login and Signup options."""
    if session.get('user_id'):
        return redirect(url_for('dashboard'))
    return render_template('welcome.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handle user login."""
    if request.method == 'GET':
        if session.get('user_id'):
            return redirect(url_for('dashboard'))
        return render_template('login.html')
    email = (request.form.get('email') or '').strip()
    password = request.form.get('password') or ''
    if not email or not password:
        flash('Email and password are required.', 'error')
        return redirect(url_for('login'))
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, username, password_hash FROM users WHERE email = ?', (email,))
        row = cur.fetchone()
    if not row or not check_password_hash(row['password_hash'], password):
        flash('Invalid email or password.', 'error')
        return redirect(url_for('login'))
    session['user_id'] = row['id']
    session['username'] = row['username']
    flash('Welcome back!', 'success')
    return redirect(url_for('dashboard'))


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Handle user registration."""
    if request.method == 'GET':
        if session.get('user_id'):
            return redirect(url_for('dashboard'))
        return render_template('signup.html')
    username = (request.form.get('username') or '').strip()
    email = (request.form.get('email') or '').strip()
    password = request.form.get('password') or ''
    if not username or not email or not password:
        flash('Username, email, and password are required.', 'error')
        return redirect(url_for('signup'))
    if len(password) < 6:
        flash('Password must be at least 6 characters.', 'error')
        return redirect(url_for('signup'))
    password_hash = generate_password_hash(password)
    with get_db() as conn:
        cur = conn.cursor()
        try:
            cur.execute(
                'INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                (username, email, password_hash)
            )
        except sqlite3.IntegrityError:
            flash('Username or email already registered.', 'error')
            return redirect(url_for('signup'))
        cur.execute('SELECT id FROM users WHERE email = ?', (email,))
        row = cur.fetchone()
    if row:
        session['user_id'] = row['id']
        session['username'] = username
    flash('Account created successfully!', 'success')
    return redirect(url_for('dashboard'))


@app.route('/logout')
def logout():
    """Clear session and redirect to welcome."""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('welcome'))


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard: create classroom, join classroom, quiz history."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'SELECT id, name, code, created_at FROM classrooms WHERE host_id = ? ORDER BY created_at DESC',
            (user['id'],)
        )
        hosted = [dict(r) for r in cur.fetchall()]
        cur.execute('''
            SELECT c.id, c.name, c.code, c.created_at
            FROM classrooms c
            JOIN classroom_members m ON c.id = m.classroom_id
            WHERE m.user_id = ?
            ORDER BY m.joined_at DESC
        ''', (user['id'],))
        joined = [dict(r) for r in cur.fetchall()]
    return render_template('dashboard.html', user=user, hosted=hosted, joined=joined)


@app.route('/classroom/create', methods=['POST'])
@login_required
def classroom_create():
    """Create a new classroom; user becomes host."""
    name = (request.form.get('name') or '').strip()
    if not name:
        flash('Classroom name is required.', 'error')
        return redirect(url_for('dashboard'))
    code = generate_classroom_code()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO classrooms (name, code, host_id) VALUES (?, ?, ?)',
            (name, code, session['user_id'])
        )
        classroom_id = cur.lastrowid
    flash(f'Classroom "{name}" created. Share code: {code}', 'success')
    return redirect(url_for('classroom_view', classroom_id=classroom_id))


@app.route('/classroom/join', methods=['POST'])
@login_required
def classroom_join():
    """Join an existing classroom using unique code."""
    code = (request.form.get('code') or '').strip().upper()
    if not code:
        flash('Please enter a classroom code.', 'error')
        return redirect(url_for('dashboard'))
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, host_id FROM classrooms WHERE code = ?', (code,))
        row = cur.fetchone()
        if not row:
            flash('Invalid classroom code.', 'error')
            return redirect(url_for('dashboard'))
        classroom_id = row['id']
        if row['host_id'] == session['user_id']:
            flash('You are already the host of this classroom.', 'info')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        cur.execute(
            'INSERT OR IGNORE INTO classroom_members (classroom_id, user_id) VALUES (?, ?)',
            (classroom_id, session['user_id'])
        )
        if cur.rowcount == 0:
            flash('You have already joined this classroom.', 'info')
        else:
            flash(f'You joined the classroom.', 'success')
    return redirect(url_for('classroom_view', classroom_id=classroom_id))


@app.route('/classroom/<int:classroom_id>')
@login_required
def classroom_view(classroom_id):
    """View a classroom: list quizzes, create (host), or attempt (member)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, code, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room:
            flash('Classroom not found.', 'error')
            return redirect(url_for('dashboard'))
        room = dict(room)
        is_host = room['host_id'] == user['id']
        if not is_host:
            cur.execute(
                'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
                (classroom_id, user['id'])
            )
            if not cur.fetchone():
                flash('You are not in this classroom.', 'error')
                return redirect(url_for('dashboard'))
        if is_host:
            cur.execute(
                'SELECT id, title, timing_mode, overall_time_seconds, is_published, published_at, created_at FROM quizzes WHERE classroom_id = ? ORDER BY created_at DESC',
                (classroom_id,)
            )
        else:
            cur.execute(
                'SELECT id, title, timing_mode, overall_time_seconds, is_published, published_at, created_at FROM quizzes WHERE classroom_id = ? AND is_published = 1 ORDER BY created_at DESC',
                (classroom_id,)
            )
        quizzes = [dict(r) for r in cur.fetchall()]
        if not is_host:
            for q in quizzes:
                q.update(get_attempt_status(cur, q['id'], user['id']))
        members = []
        if is_host:
            cur.execute('''
                SELECT u.id, u.username, u.email, m.joined_at
                FROM classroom_members m
                JOIN users u ON u.id = m.user_id
                WHERE m.classroom_id = ?
                ORDER BY m.joined_at ASC
            ''', (classroom_id,))
            for member in [dict(r) for r in cur.fetchall()]:
                member['quiz_attempts'] = {
                    q['id']: get_attempt_status(cur, q['id'], member['id'])
                    for q in quizzes
                }
                members.append(member)
    return render_template('classroom.html', classroom=room, quizzes=quizzes,
                           is_host=is_host, user=user, members=members)


# ---------------------------------------------------------------------------
# Quiz creation & editing (host) — editing allowed even after publishing
# ---------------------------------------------------------------------------

@app.route('/classroom/<int:classroom_id>/quiz/new', methods=['GET', 'POST'])
@login_required
def quiz_new(classroom_id):
    """Create a new quiz: title and timing mode."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] != user['id']:
            flash('Not allowed.', 'error')
            return redirect(url_for('dashboard'))
        room = dict(room)
    if request.method == 'GET':
        return render_template('quiz_new.html', classroom_id=classroom_id, classroom=room)
    title = (request.form.get('title') or '').strip()
    timing_mode = request.form.get('timing_mode') or 'overall'
    overall_time = request.form.get('overall_time')
    if not title:
        flash('Quiz title is required.', 'error')
        return redirect(url_for('quiz_new', classroom_id=classroom_id))
    overall_seconds = None
    if timing_mode == 'overall' and overall_time:
        try:
            overall_seconds = int(overall_time)
            if overall_seconds < 1:
                overall_seconds = 60
        except ValueError:
            overall_seconds = 60
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO quizzes (classroom_id, title, timing_mode, overall_time_seconds) VALUES (?, ?, ?, ?)',
            (classroom_id, title, timing_mode, overall_seconds)
        )
        quiz_id = cur.lastrowid
    return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/edit', methods=['GET', 'POST'])
@login_required
def quiz_edit(classroom_id, quiz_id):
    """Add/edit questions for a quiz (host only). Allowed even after publishing."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] != user['id']:
            flash('Not allowed.', 'error')
            return redirect(url_for('dashboard'))
        cur.execute(
            'SELECT id, title, timing_mode, overall_time_seconds, is_published FROM quizzes WHERE id = ? AND classroom_id = ?',
            (quiz_id, classroom_id)
        )
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        quiz = dict(quiz)
        cur.execute(
            'SELECT id, question_text, topic, time_limit_seconds, order_index FROM questions WHERE quiz_id = ? ORDER BY order_index, id',
            (quiz_id,)
        )
        questions = []
        for q in cur.fetchall():
            q = dict(q)
            cur.execute(
                'SELECT id, option_text, is_correct, order_index FROM options WHERE question_id = ? ORDER BY order_index, id',
                (q['id'],)
            )
            q['options'] = [dict(o) for o in cur.fetchall()]
            questions.append(q)
    if request.method == 'GET':
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute(
                '''
                SELECT id, original_filename, file_type, file_size_bytes,
                       processing_status, error_message, chunk_count, created_at
                FROM rag_documents WHERE quiz_id = ?
                ''',
                (quiz_id,),
            )
            rag_document = cur.fetchone()
            rag_document = dict(rag_document) if rag_document else None
        return render_template(
            'quiz_edit.html',
            classroom_id=classroom_id,
            quiz=quiz,
            questions=questions,
            topic_suggestions=TOPIC_SUGGESTIONS,
            rag_document=rag_document,
        )
    # POST: add question
    data = request.get_json() or request.form
    question_text = (data.get('question_text') or '').strip()
    topic = (data.get('topic') or 'General').strip() or 'General'
    time_limit = data.get('time_limit_seconds')
    options_data = data.get('options') or []
    if not question_text:
        return jsonify({'ok': False, 'error': 'Question text required'}), 400
    try:
        time_limit = int(time_limit) if time_limit else None
    except (TypeError, ValueError):
        time_limit = None
    if not options_data and request.is_json:
        return jsonify({'ok': False, 'error': 'At least two options required'}), 400
    if not request.is_json:
        opts = []
        for i in range(1, 7):
            t = (data.get(f'option_{i}') or '').strip()
            if t:
                opts.append({'option_text': t, 'is_correct': 0})
        correct_idx = data.get('correct_option')
        if correct_idx is not None:
            try:
                idx = int(correct_idx)
                if 0 <= idx < len(opts):
                    opts[idx]['is_correct'] = 1
            except (TypeError, ValueError):
                pass
        options_data = opts
    if len(options_data) < 2:
        return jsonify({'ok': False, 'error': 'At least two options required'}), 400
    correct_count = sum(1 for o in options_data if o.get('is_correct'))
    if correct_count != 1:
        return jsonify({'ok': False, 'error': 'Exactly one correct answer required'}), 400
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'SELECT COALESCE(MAX(order_index), -1) + 1 FROM questions WHERE quiz_id = ?',
            (quiz_id,)
        )
        order_index = cur.fetchone()[0]
        cur.execute(
            'INSERT INTO questions (quiz_id, question_text, topic, time_limit_seconds, order_index) VALUES (?, ?, ?, ?, ?)',
            (quiz_id, question_text, topic, time_limit, order_index)
        )
        question_id = cur.lastrowid
        for i, opt in enumerate(options_data):
            cur.execute(
                'INSERT INTO options (question_id, option_text, is_correct, order_index) VALUES (?, ?, ?, ?)',
                (question_id, opt.get('option_text', ''), 1 if opt.get('is_correct') else 0, i)
            )
    if request.is_json:
        return jsonify({'ok': True, 'question_id': question_id})
    flash('Question added.', 'success')
    return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))


@app.route(
    '/classroom/<int:classroom_id>/quiz/<int:quiz_id>/document',
    methods=['POST'],
)
@login_required
@host_required()
def quiz_document_upload(classroom_id, quiz_id):
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'SELECT id FROM quizzes WHERE id = ? AND classroom_id = ?',
            (quiz_id, classroom_id),
        )
        if not cur.fetchone():
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))

    upload = request.files.get('document')
    if not upload or not upload.filename:
        flash('Choose a PDF or TXT file.', 'error')
        return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))

    filename = upload.filename.replace('\\', '/').rsplit('/', 1)[-1]
    filename = ''.join(
        char for char in filename
        if ord(char) >= 32 and ord(char) != 127
    ).strip()[:255]
    if not filename:
        flash('Choose a PDF or TXT file.', 'error')
        return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))

    payload = upload.stream.read(RAG_MAX_UPLOAD_BYTES + 1)
    try:
        processed = process_document(
            filename,
            payload,
            RAG_MAX_UPLOAD_BYTES,
            RAG_CHUNK_SIZE,
            RAG_CHUNK_OVERLAP,
        )
        _, chunk_count = store_document(
            quiz_id,
            user['id'],
            filename,
            processed,
            payload,
            RAG_STORAGE_DIR,
            app.static_folder,
        )
    except DocumentIngestionError as exc:
        flash(str(exc), 'error')
        return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))

    flash('Source document processed successfully ({} chunks).'.format(chunk_count), 'success')
    return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/question/<int:question_id>/delete', methods=['POST'])
@login_required
def quiz_question_delete(classroom_id, quiz_id, question_id):
    """Delete a question from a quiz (host only, JSON API)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] != user['id']:
            return jsonify({'ok': False, 'error': 'Not allowed'}), 403
        cur.execute('SELECT id FROM quizzes WHERE id = ? AND classroom_id = ?', (quiz_id, classroom_id))
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Quiz not found'}), 404
        cur.execute('SELECT id FROM questions WHERE id = ? AND quiz_id = ?', (question_id, quiz_id))
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Question not found'}), 404
        # Delete options first (no cascade in older sqlite)
        cur.execute('DELETE FROM options WHERE question_id = ?', (question_id,))
        cur.execute('DELETE FROM questions WHERE id = ?', (question_id,))
    return jsonify({'ok': True})


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/publish', methods=['POST'])
@login_required
def quiz_publish(classroom_id, quiz_id):
    """Publish a quiz (host only). Can also re-publish to notify of new questions."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] != user['id']:
            flash('Not allowed.', 'error')
            return redirect(url_for('dashboard'))
        cur.execute(
            'SELECT id, is_published FROM quizzes WHERE id = ? AND classroom_id = ?',
            (quiz_id, classroom_id)
        )
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        cur.execute('SELECT COUNT(*) as count FROM questions WHERE quiz_id = ?', (quiz_id,))
        question_count = cur.fetchone()['count']
        if question_count == 0:
            flash('Cannot publish a quiz with no questions.', 'error')
            return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))
        cur.execute(
            'UPDATE quizzes SET is_published = 1, published_at = CURRENT_TIMESTAMP WHERE id = ?',
            (quiz_id,)
        )
    on_quiz_published(app, quiz_id, classroom_id)
    if quiz['is_published']:
        flash('Quiz updated — new questions are now live for students!', 'success')
    else:
        flash('Quiz published successfully! Students can now attempt it.', 'success')
    return redirect(url_for('quiz_edit', classroom_id=classroom_id, quiz_id=quiz_id))


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/attendance')
@login_required
def quiz_attendance(classroom_id, quiz_id):
    """Return attendance summary for a quiz (host view)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        row = cur.fetchone()
        if not row or row['host_id'] != user['id']:
            return jsonify({'error': 'Forbidden'}), 403
        summary = get_quiz_attendance_summary(cur, quiz_id, classroom_id, row['host_id'])
    return jsonify(summary)


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/attendance/view')
@login_required
@host_required()
def quiz_attendance_view(classroom_id, quiz_id):
    """Host page: per-student attendance for a quiz."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        cur.execute('SELECT id, title FROM quizzes WHERE id = ? AND classroom_id = ?', (quiz_id, classroom_id))
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        attendance = get_quiz_attendance_detail(cur, quiz_id, classroom_id, room['host_id'])
    return render_template(
        'quiz_attendance_detail.html',
        classroom=dict(room),
        quiz=dict(quiz),
        attendance=attendance,
        user=user,
    )


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/grant-attempt/<int:student_id>', methods=['POST'])
@login_required
@host_required()
def quiz_grant_attempt(classroom_id, quiz_id, student_id):
    """Host grants one additional quiz attempt to a student."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        cur.execute('SELECT id, title FROM quizzes WHERE id = ? AND classroom_id = ?', (quiz_id, classroom_id))
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        cur.execute(
            'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
            (classroom_id, student_id),
        )
        if not cur.fetchone():
            flash('Student is not a member of this classroom.', 'error')
            return redirect(url_for('quiz_attendance_view', classroom_id=classroom_id, quiz_id=quiz_id))
        if student_id == room['host_id']:
            flash('Cannot grant attempts to the classroom host.', 'error')
            return redirect(url_for('quiz_attendance_view', classroom_id=classroom_id, quiz_id=quiz_id))
        new_max = grant_extra_attempt(cur, quiz_id, student_id, user['id'])
        cur.execute('SELECT username FROM users WHERE id = ?', (student_id,))
        student = cur.fetchone()
    flash(f'Extra attempt granted to {student["username"]}. They now have up to {new_max} attempt(s).', 'success')
    return redirect(url_for('quiz_attendance_view', classroom_id=classroom_id, quiz_id=quiz_id))


# ---------------------------------------------------------------------------
# Email test endpoint (host only)
# ---------------------------------------------------------------------------

@app.route('/classroom/<int:classroom_id>/test-email', methods=['POST'])
@login_required
@host_required()
def test_email(classroom_id):
    """Send a test email to the host to verify SMTP config."""
    user = get_current_user()
    ok, msg = send_test_email(app, user['email'], user['username'])
    if ok:
        flash(f'Test email sent to {user["email"]}! Check your inbox.', 'success')
    else:
        flash(f'Email failed: {msg}', 'error')
    return redirect(url_for('classroom_view', classroom_id=classroom_id))


# ---------------------------------------------------------------------------
# Quiz attempt (member) & auto-save on time expiry
# ---------------------------------------------------------------------------

@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>')
@login_required
def quiz_start(classroom_id, quiz_id):
    """Start or continue a quiz attempt (load questions, timer)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room:
            flash('Classroom not found.', 'error')
            return redirect(url_for('dashboard'))
        if room['host_id'] == user['id']:
            flash('Host cannot attempt their own quiz here. Use review from history.', 'info')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        cur.execute(
            'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
            (classroom_id, user['id'])
        )
        if not cur.fetchone():
            flash('You are not in this classroom.', 'error')
            return redirect(url_for('dashboard'))
        cur.execute(
            'SELECT id, title, timing_mode, overall_time_seconds, is_published FROM quizzes WHERE id = ? AND classroom_id = ?',
            (quiz_id, classroom_id)
        )
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        if not quiz['is_published']:
            flash('This quiz has not been published yet.', 'info')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))
        cur.execute(
            'SELECT id, question_text, topic, time_limit_seconds, order_index FROM questions WHERE quiz_id = ? ORDER BY order_index, id',
            (quiz_id,)
        )
        questions = []
        for q in cur.fetchall():
            q = dict(q)
            cur.execute(
                'SELECT id, option_text, is_correct, order_index FROM options WHERE question_id = ? ORDER BY order_index, id',
                (q['id'],)
            )
            q['options'] = [dict(o) for o in cur.fetchall()]
            questions.append(q)
        if not questions:
            flash('This quiz has no questions yet.', 'error')
            return redirect(url_for('classroom_view', classroom_id=classroom_id))

        cur.execute(
            '''
            SELECT id, started_at FROM quiz_attempts
            WHERE quiz_id = ? AND user_id = ? AND submitted_at IS NULL
            ORDER BY id DESC LIMIT 1
            ''',
            (quiz_id, user['id']),
        )
        attempt = cur.fetchone()
        if not attempt:
            attempt_status = get_attempt_status(cur, quiz_id, user['id'])
            if not attempt_status['can_attempt']:
                flash('You have used all allowed attempts for this quiz.', 'info')
                if attempt_status['latest_attempt_id']:
                    return redirect(url_for('attempt_results', attempt_id=attempt_status['latest_attempt_id']))
                return redirect(url_for('classroom_view', classroom_id=classroom_id))
            cur.execute(
                '''
                INSERT OR IGNORE INTO quiz_attempts (user_id, quiz_id, started_at, total_questions)
                VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f', 'now'), ?)
                ''',
                (user['id'], quiz_id, len(questions)),
            )
            cur.execute(
                '''
                SELECT id, started_at FROM quiz_attempts
                WHERE quiz_id = ? AND user_id = ? AND submitted_at IS NULL
                ORDER BY id DESC LIMIT 1
                ''',
                (quiz_id, user['id']),
            )
            attempt = cur.fetchone()
        record_quiz_start(cur, quiz_id, user['id'])
        for question in questions:
            cur.execute(
                '''
                SELECT selected_option_id FROM quiz_attempt_question_state
                WHERE attempt_id = ? AND question_id = ?
                ''',
                (attempt['id'], question['id']),
            )
            question_state = cur.fetchone()
            question['selected_option_id'] = (
                question_state['selected_option_id'] if question_state else None
            )
        if quiz['timing_mode'] == 'per_question':
            cur.execute(
                '''
                INSERT OR IGNORE INTO quiz_attempt_question_state
                    (attempt_id, question_id, started_at)
                VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f', 'now'))
                ''',
                (attempt['id'], questions[0]['id']),
            )
        quiz = dict(quiz)
        overall_remaining_seconds = None
        if quiz['timing_mode'] == 'overall' and quiz['overall_time_seconds']:
            elapsed = _elapsed_seconds(cur, attempt['started_at'])
            overall_remaining_seconds = max(0, quiz['overall_time_seconds'] - elapsed)
    if not questions:
        flash('This quiz has no questions yet.', 'error')
        return redirect(url_for('classroom_view', classroom_id=classroom_id))
    return render_template(
        'quiz_take.html',
        classroom_id=classroom_id,
        quiz=quiz,
        questions=questions,
        user=user,
        attempt_id=attempt['id'],
        overall_remaining_seconds=overall_remaining_seconds,
    )


@app.route(
    '/classroom/<int:classroom_id>/quiz/<int:quiz_id>/attempt/<int:attempt_id>/question/<int:question_id>/start',
    methods=['POST'],
)
@login_required
def quiz_question_start(classroom_id, quiz_id, attempt_id, question_id):
    user_id = session.get('user_id')
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] == user_id:
            return jsonify({'ok': False, 'error': 'Not allowed'}), 403
        cur.execute(
            'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
            (classroom_id, user_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Not a classroom member'}), 403
        cur.execute(
            '''
            SELECT timing_mode, is_published FROM quizzes
            WHERE id = ? AND classroom_id = ?
            ''',
            (quiz_id, classroom_id),
        )
        quiz = cur.fetchone()
        if not quiz or not quiz['is_published']:
            return jsonify({'ok': False, 'error': 'Quiz not found or not published'}), 404
        if quiz['timing_mode'] != 'per_question':
            return jsonify({'ok': False, 'error': 'Per-question timing is not enabled'}), 400
        cur.execute(
            '''
            SELECT id FROM quiz_attempts
            WHERE id = ? AND quiz_id = ? AND user_id = ? AND submitted_at IS NULL
            ''',
            (attempt_id, quiz_id, user_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Active attempt not found'}), 404
        cur.execute(
            'SELECT time_limit_seconds FROM questions WHERE id = ? AND quiz_id = ?',
            (question_id, quiz_id),
        )
        question = cur.fetchone()
        if not question:
            return jsonify({'ok': False, 'error': 'Question not found'}), 404
        cur.execute(
            '''
            INSERT OR IGNORE INTO quiz_attempt_question_state
                (attempt_id, question_id, started_at)
            VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f', 'now'))
            ''',
            (attempt_id, question_id),
        )
        cur.execute(
            '''
            SELECT started_at FROM quiz_attempt_question_state
            WHERE attempt_id = ? AND question_id = ?
            ''',
            (attempt_id, question_id),
        )
        question_state = cur.fetchone()
        limit = question['time_limit_seconds']
        elapsed = _elapsed_seconds(cur, question_state['started_at'])
        remaining = max(0, limit - elapsed) if limit else None
    return jsonify({'ok': True, 'remaining_seconds': remaining})


@app.route(
    '/classroom/<int:classroom_id>/quiz/<int:quiz_id>/attempt/<int:attempt_id>/question/<int:question_id>/answer',
    methods=['POST'],
)
@login_required
def quiz_question_answer(classroom_id, quiz_id, attempt_id, question_id):
    data = request.get_json(silent=True) or {}
    option_id = data.get('option_id')
    user_id = session.get('user_id')
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room or room['host_id'] == user_id:
            return jsonify({'ok': False, 'error': 'Not allowed'}), 403
        cur.execute(
            'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
            (classroom_id, user_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Not a classroom member'}), 403
        cur.execute(
            '''
            SELECT q.timing_mode, q.is_published, question.time_limit_seconds
            FROM quizzes q
            JOIN questions question ON question.quiz_id = q.id
            WHERE q.id = ? AND q.classroom_id = ? AND question.id = ?
            ''',
            (quiz_id, classroom_id, question_id),
        )
        question = cur.fetchone()
        if not question or not question['is_published'] or question['timing_mode'] != 'per_question':
            return jsonify({'ok': False, 'error': 'Question not found or timing is disabled'}), 404
        cur.execute(
            '''
            SELECT started_at FROM quiz_attempt_question_state
            WHERE attempt_id = ? AND question_id = ?
            ''',
            (attempt_id, question_id),
        )
        question_state = cur.fetchone()
        if not question_state:
            return jsonify({'ok': False, 'error': 'Question has not been started'}), 409
        cur.execute(
            '''
            SELECT id FROM quiz_attempts
            WHERE id = ? AND quiz_id = ? AND user_id = ? AND submitted_at IS NULL
            ''',
            (attempt_id, quiz_id, user_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Active attempt not found'}), 404
        cur.execute(
            'SELECT 1 FROM options WHERE id = ? AND question_id = ?',
            (option_id, question_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Option not found'}), 400
        limit = question['time_limit_seconds']
        if limit and _elapsed_seconds(cur, question_state['started_at']) > (
            limit + QUIZ_TIMER_GRACE_SECONDS
        ):
            return jsonify({'ok': False, 'error': 'Question time limit exceeded'}), 409
        cur.execute(
            '''
            UPDATE quiz_attempt_question_state
            SET selected_option_id = ?, answered_at = strftime('%Y-%m-%d %H:%M:%f', 'now')
            WHERE attempt_id = ? AND question_id = ?
            ''',
            (option_id, attempt_id, question_id),
        )
    return jsonify({'ok': True})


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/submit', methods=['POST'])
@login_required
def quiz_submit(classroom_id, quiz_id):
    """Submit answers; timing and elapsed time come from server-recorded timestamps."""
    user_id = session.get('user_id')
    data = request.get_json(silent=True) or {}
    answers = data.get('answers') if data else {}
    if not isinstance(answers, dict):
        answers = {}
    requested_attempt_id = data.get('attempt_id')
    try:
        requested_attempt_id = int(requested_attempt_id) if requested_attempt_id is not None else None
    except (TypeError, ValueError):
        return jsonify({'ok': False, 'error': 'Invalid attempt ID'}), 400
    late_submission = False
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        if not room:
            return jsonify({'ok': False, 'error': 'Classroom not found'}), 404
        if room['host_id'] == user_id:
            return jsonify({'ok': False, 'error': 'Host cannot submit quiz attempts'}), 403
        cur.execute(
            'SELECT 1 FROM classroom_members WHERE classroom_id = ? AND user_id = ?',
            (classroom_id, user_id),
        )
        if not cur.fetchone():
            return jsonify({'ok': False, 'error': 'Not a classroom member'}), 403
        cur.execute(
            'SELECT id, timing_mode, overall_time_seconds, is_published FROM quizzes WHERE id = ? AND classroom_id = ?',
            (quiz_id, classroom_id)
        )
        quiz = cur.fetchone()
        if not quiz:
            return jsonify({'ok': False, 'error': 'Quiz not found'}), 404
        if not quiz['is_published']:
            return jsonify({'ok': False, 'error': 'Quiz is not published'}), 403
        if requested_attempt_id is not None:
            cur.execute(
                '''
                SELECT id, started_at, submitted_at, score, total_questions
                FROM quiz_attempts
                WHERE id = ? AND quiz_id = ? AND user_id = ?
                ''',
                (requested_attempt_id, quiz_id, user_id),
            )
        else:
            cur.execute(
                '''
                SELECT id, started_at, submitted_at, score, total_questions
                FROM quiz_attempts
                WHERE quiz_id = ? AND user_id = ? AND submitted_at IS NULL
                ORDER BY id DESC LIMIT 1
                ''',
                (quiz_id, user_id),
            )
        attempt = cur.fetchone()
        if not attempt:
            return jsonify({'ok': False, 'error': 'Start the quiz before submitting'}), 409
        if attempt['submitted_at']:
            return jsonify({
                'ok': True,
                'attempt_id': attempt['id'],
                'score': attempt['score'],
                'total': attempt['total_questions'],
                'replayed': True,
            })
        cur.execute('SELECT id FROM questions WHERE quiz_id = ?', (quiz_id,))
        question_ids = [r[0] for r in cur.fetchall()]
        total = len(question_ids)
        elapsed_seconds = _elapsed_seconds(cur, attempt['started_at'])
        time_taken = round(elapsed_seconds)
        if (
            quiz['timing_mode'] == 'overall'
            and quiz['overall_time_seconds']
            and elapsed_seconds > quiz['overall_time_seconds'] + QUIZ_TIMER_GRACE_SECONDS
        ):
            late_submission = True
            answers = {}
        elif quiz['timing_mode'] == 'per_question':
            cur.execute(
                '''
                SELECT question_id, selected_option_id
                FROM quiz_attempt_question_state
                WHERE attempt_id = ? AND selected_option_id IS NOT NULL
                ''',
                (attempt['id'],),
            )
            answers = {str(row['question_id']): row['selected_option_id'] for row in cur.fetchall()}
        score = 0
        for qid in question_ids if not late_submission else []:
            selected_id = answers.get(str(qid)) or answers.get(qid)
            if not selected_id:
                continue
            cur.execute('SELECT is_correct FROM options WHERE id = ? AND question_id = ?', (selected_id, qid))
            row = cur.fetchone()
            if row and row[0]:
                score += 1
        cur.execute(
            '''
            UPDATE quiz_attempts
            SET submitted_at = strftime('%Y-%m-%d %H:%M:%f', 'now'),
                score = ?, total_questions = ?, time_taken_seconds = ?,
                answers_json = ?, is_late = ?
            WHERE id = ? AND submitted_at IS NULL
            ''',
            (score, total, time_taken, json.dumps(answers), int(late_submission), attempt['id']),
        )
        if cur.rowcount != 1:
            cur.execute(
                'SELECT score, total_questions FROM quiz_attempts WHERE id = ?',
                (attempt['id'],),
            )
            saved_attempt = cur.fetchone()
            return jsonify({
                'ok': True,
                'attempt_id': attempt['id'],
                'score': saved_attempt['score'],
                'total': saved_attempt['total_questions'],
                'replayed': True,
            })
        attempt_id = attempt['id']
        record_quiz_submit(cur, quiz_id, user_id, attempt_id)
        try:
            generate_or_update_quiz_report(cur, quiz_id, classroom_id, room['host_id'])
        except Exception:
            pass
    on_quiz_submitted(app, quiz_id, classroom_id)
    if late_submission:
        return jsonify({
            'ok': False,
            'late': True,
            'attempt_id': attempt_id,
            'error': 'Overall quiz time limit exceeded; attempt recorded with zero score.',
        }), 409
    return jsonify({'ok': True, 'attempt_id': attempt_id, 'score': score, 'total': total})


# ---------------------------------------------------------------------------
# Results & History
# ---------------------------------------------------------------------------

@app.route('/attempt/<int:attempt_id>')
@login_required
def attempt_results(attempt_id):
    """View results of a quiz attempt (score + question-wise review)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('''
            SELECT a.id, a.user_id, a.quiz_id, a.score, a.total_questions, a.submitted_at,
                   a.time_taken_seconds, a.answers_json, a.is_late
            FROM quiz_attempts a
            WHERE a.id = ? AND a.submitted_at IS NOT NULL
        ''', (attempt_id,))
        attempt = cur.fetchone()
        if not attempt or attempt['user_id'] != user['id']:
            flash('Attempt not found.', 'error')
            return redirect(url_for('history'))
        attempt = dict(attempt)
        cur.execute('SELECT id, title, timing_mode FROM quizzes WHERE id = ?', (attempt['quiz_id'],))
        quiz = dict(cur.fetchone())
        cur.execute('SELECT id, name FROM classrooms WHERE id = (SELECT classroom_id FROM quizzes WHERE id = ?)', (attempt['quiz_id'],))
        classroom = dict(cur.fetchone())
        cur.execute(
            'SELECT id, question_text, topic, time_limit_seconds, order_index FROM questions WHERE quiz_id = ? ORDER BY order_index, id',
            (attempt['quiz_id'],)
        )
        questions = []
        answers_map = json.loads(attempt['answers_json'] or '{}')
        for q in cur.fetchall():
            q = dict(q)
            cur.execute(
                'SELECT id, option_text, is_correct, order_index FROM options WHERE question_id = ? ORDER BY order_index, id',
                (q['id'],)
            )
            q['options'] = [dict(o) for o in cur.fetchall()]
            q['selected_option_id'] = answers_map.get(str(q['id'])) or answers_map.get(q['id'])
            questions.append(q)
        topic_stats = compute_topic_stats_for_attempt(cur, attempt_id)
    return render_template(
        'quiz_results.html',
        attempt=attempt,
        quiz=quiz,
        classroom=classroom,
        questions=questions,
        topic_stats=topic_stats,
        user=user,
    )


@app.route('/history')
@login_required
def history():
    """Quiz history: list attempts with classroom name, quiz name, date, score."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('''
            SELECT a.id AS attempt_id, a.quiz_id, a.score, a.total_questions, a.submitted_at,
                   q.title AS quiz_title, c.name AS classroom_name
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            JOIN classrooms c ON c.id = q.classroom_id
            WHERE a.user_id = ? AND a.submitted_at IS NOT NULL
            ORDER BY a.submitted_at DESC
        ''', (user['id'],))
        attempts = [dict(r) for r in cur.fetchall()]
        topic_stats = compute_user_topic_stats(cur, user['id'])
    return render_template('history.html', attempts=attempts, topic_stats=topic_stats, user=user)


# ---------------------------------------------------------------------------
# Analytics & reporting
# ---------------------------------------------------------------------------

@app.route('/performance')
@login_required
def student_performance():
    """Student performance dashboard with topic-wise analytics."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        topic_stats = compute_user_topic_stats(cur, user['id'])
        cur.execute('''
            SELECT COUNT(*) AS total_attempts,
                   AVG(score * 100.0 / NULLIF(total_questions, 0)) AS avg_accuracy
            FROM quiz_attempts
            WHERE user_id = ? AND submitted_at IS NOT NULL
        ''', (user['id'],))
        summary = dict(cur.fetchone())
    return render_template(
        'student_performance.html',
        user=user,
        topic_stats=topic_stats,
        summary=summary,
    )


@app.route('/classroom/<int:classroom_id>/analytics')
@login_required
@host_required()
def host_analytics(classroom_id):
    """Host-only analytics dashboard for a classroom."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name, code, host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = dict(cur.fetchone())
        analytics = get_host_classroom_analytics(cur, classroom_id, room['host_id'])
        attendance_history = get_attendance_history(cur, classroom_id, room['host_id'])
        cur.execute('''
            SELECT q.id, q.title, r.generated_at
            FROM quiz_summary_reports r
            JOIN quizzes q ON q.id = r.quiz_id
            WHERE r.classroom_id = ?
            ORDER BY r.generated_at DESC
        ''', (classroom_id,))
        reports = [dict(r) for r in cur.fetchall()]
    return render_template(
        'host_analytics.html',
        classroom=room,
        analytics=analytics,
        attendance_history=attendance_history,
        reports=reports,
        user=user,
    )


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/report')
@login_required
@host_required()
def quiz_report_view(classroom_id, quiz_id):
    """View stored quiz summary report (host only)."""
    user = get_current_user()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT id, name FROM classrooms WHERE id = ?', (classroom_id,))
        room = dict(cur.fetchone())
        cur.execute('SELECT id, title FROM quizzes WHERE id = ? AND classroom_id = ?', (quiz_id, classroom_id))
        quiz = cur.fetchone()
        if not quiz:
            flash('Quiz not found.', 'error')
            return redirect(url_for('host_analytics', classroom_id=classroom_id))
        report = get_quiz_report(cur, quiz_id)
        if not report:
            cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
            host_row = cur.fetchone()
            report = generate_or_update_quiz_report(cur, quiz_id, classroom_id, host_row['host_id'])
    return render_template(
        'quiz_report.html',
        classroom=room,
        quiz=dict(quiz),
        report=report,
        user=user,
    )


@app.route('/classroom/<int:classroom_id>/quiz/<int:quiz_id>/report/generate', methods=['POST'])
@login_required
@host_required()
def quiz_report_generate(classroom_id, quiz_id):
    """Manually regenerate quiz summary report."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
        room = cur.fetchone()
        cur.execute('SELECT id FROM quizzes WHERE id = ? AND classroom_id = ?', (quiz_id, classroom_id))
        if not cur.fetchone():
            flash('Quiz not found.', 'error')
            return redirect(url_for('host_analytics', classroom_id=classroom_id))
        generate_or_update_quiz_report(cur, quiz_id, classroom_id, room['host_id'])
    flash('Quiz report generated successfully.', 'success')
    return redirect(url_for('quiz_report_view', classroom_id=classroom_id, quiz_id=quiz_id))


if __name__ == '__main__':
    init_db()
    recover_pending_quiz_emails(app)
    app.run(debug=FLASK_DEBUG, port=5000)
