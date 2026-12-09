import re

import pytest

import app as app_module
import db as db_module
import email_report_service


@pytest.fixture
def quiz_app(tmp_path, monkeypatch):
    database_path = tmp_path / 'test_quiz.db'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    app_module.app.config.update(
        TESTING=True,
        WTF_CSRF_ENABLED=True,
        WTF_CSRF_TIME_LIMIT=None,
    )
    monkeypatch.setattr(email_report_service, 'MAIL_ENABLED', False)
    db_module.init_db()
    db_module.init_db()

    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES ('host', 'host@example.test', 'x')"
        )
        host_id = cur.lastrowid
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES ('student', 'student@example.test', 'x')"
        )
        student_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Room', 'ABC123', ?)",
            (host_id,),
        )
        classroom_id = cur.lastrowid
        cur.execute(
            'INSERT INTO classroom_members (classroom_id, user_id) VALUES (?, ?)',
            (classroom_id, student_id),
        )
        cur.execute(
            '''
            INSERT INTO quizzes
                (classroom_id, title, timing_mode, overall_time_seconds, is_published, published_at)
            VALUES (?, 'Quiz', 'overall', 60, 1, CURRENT_TIMESTAMP)
            ''',
            (classroom_id,),
        )
        quiz_id = cur.lastrowid
        cur.execute(
            '''
            INSERT INTO questions (quiz_id, question_text, time_limit_seconds, order_index)
            VALUES (?, 'Question?', 30, 0)
            ''',
            (quiz_id,),
        )
        question_id = cur.lastrowid
        cur.execute(
            '''
            INSERT INTO options (question_id, option_text, is_correct, order_index)
            VALUES (?, 'Correct', 1, 0), (?, 'Wrong', 0, 1)
            ''',
            (question_id, question_id),
        )
        cur.execute('SELECT id FROM options WHERE question_id = ? ORDER BY order_index', (question_id,))
        correct_option_id, wrong_option_id = [row['id'] for row in cur.fetchall()]

    client = app_module.app.test_client()
    with client.session_transaction() as session:
        session['user_id'] = student_id
    return {
        'client': client,
        'host_id': host_id,
        'student_id': student_id,
        'classroom_id': classroom_id,
        'quiz_id': quiz_id,
        'question_id': question_id,
        'correct_option_id': correct_option_id,
        'wrong_option_id': wrong_option_id,
    }


def _quiz_page(quiz_app):
    response = quiz_app['client'].get(
        f"/classroom/{quiz_app['classroom_id']}/quiz/{quiz_app['quiz_id']}"
    )
    assert response.status_code == 200
    token = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data).group(1).decode()
    attempt_id = int(
        re.search(rb'name="attempt_id" value="(\d+)"', response.data).group(1)
    )
    return token, attempt_id


def _submit(quiz_app, token, attempt_id, answers=None, **extra):
    payload = {'attempt_id': attempt_id, 'answers': answers or {}, **extra}
    return quiz_app['client'].post(
        f"/classroom/{quiz_app['classroom_id']}/quiz/{quiz_app['quiz_id']}/submit",
        json=payload,
        headers={'X-CSRFToken': token},
    )


def test_csrf_rejects_post_without_token(quiz_app):
    response = quiz_app['client'].post('/classroom/create', data={'name': 'No token'})
    assert response.status_code == 400


def test_overall_submission_uses_server_start_and_ignores_client_elapsed(quiz_app):
    token, attempt_id = _quiz_page(quiz_app)
    assert quiz_app['client'].get(f'/attempt/{attempt_id}').status_code == 302
    response = _submit(
        quiz_app,
        token,
        attempt_id,
        {str(quiz_app['question_id']): quiz_app['correct_option_id']},
        time_taken_seconds=999999,
    )
    assert response.status_code == 200
    result = response.get_json()
    assert result['score'] == 1
    assert result['attempt_id'] == attempt_id

    with db_module.get_db() as conn:
        row = conn.execute(
            'SELECT time_taken_seconds, is_late FROM quiz_attempts WHERE id = ?',
            (attempt_id,),
        ).fetchone()
    assert row['time_taken_seconds'] < 60
    assert row['is_late'] == 0


def test_expired_overall_submission_is_flagged_and_scores_zero(quiz_app):
    token, attempt_id = _quiz_page(quiz_app)
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quiz_attempts SET started_at = datetime('now', '-120 seconds') WHERE id = ?",
            (attempt_id,),
        )
    response = _submit(
        quiz_app,
        token,
        attempt_id,
        {str(quiz_app['question_id']): quiz_app['correct_option_id']},
    )
    assert response.status_code == 409
    assert response.get_json()['late'] is True
    with db_module.get_db() as conn:
        row = conn.execute(
            'SELECT submitted_at, score, is_late FROM quiz_attempts WHERE id = ?',
            (attempt_id,),
        ).fetchone()
    assert row['submitted_at'] is not None
    assert row['score'] == 0
    assert row['is_late'] == 1


def test_per_question_answers_use_server_starts_and_reject_late_selection(quiz_app):
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quizzes SET timing_mode = 'per_question', overall_time_seconds = NULL WHERE id = ?",
            (quiz_app['quiz_id'],),
        )
    token, attempt_id = _quiz_page(quiz_app)
    answer_url = (
        f"/classroom/{quiz_app['classroom_id']}/quiz/{quiz_app['quiz_id']}"
        f"/attempt/{attempt_id}/question/{quiz_app['question_id']}/answer"
    )
    answer = quiz_app['client'].post(
        answer_url,
        json={'option_id': quiz_app['correct_option_id']},
        headers={'X-CSRFToken': token},
    )
    assert answer.status_code == 200
    refreshed = quiz_app['client'].get(
        f"/classroom/{quiz_app['classroom_id']}/quiz/{quiz_app['quiz_id']}"
    )
    assert re.search(
        rb'value="' + str(quiz_app['correct_option_id']).encode() + rb'"\s+checked',
        refreshed.data,
    )

    result = _submit(
        quiz_app,
        token,
        attempt_id,
        {str(quiz_app['question_id']): quiz_app['wrong_option_id']},
    )
    assert result.status_code == 200
    assert result.get_json()['score'] == 1

    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quizzes SET timing_mode = 'per_question' WHERE id = ?",
            (quiz_app['quiz_id'],),
        )
        conn.execute(
            'UPDATE quiz_attempts SET submitted_at = NULL WHERE id = ?',
            (attempt_id,),
        )
        conn.execute(
            "UPDATE quiz_attempt_question_state SET started_at = datetime('now', '-120 seconds') WHERE attempt_id = ?",
            (attempt_id,),
        )
        conn.execute(
            "UPDATE quiz_attempts SET submitted_at = NULL, is_late = 0 WHERE id = ?",
            (attempt_id,),
        )
    late_answer = quiz_app['client'].post(
        answer_url,
        json={'option_id': quiz_app['wrong_option_id']},
        headers={'X-CSRFToken': token},
    )
    assert late_answer.status_code == 409
    assert late_answer.get_json()['error'] == 'Question time limit exceeded'


def test_repeated_submit_is_idempotent_and_next_attempt_is_distinct(quiz_app):
    with db_module.get_db() as conn:
        conn.execute(
            '''
            INSERT INTO quiz_attempt_allowances (quiz_id, user_id, extra_attempts)
            VALUES (?, ?, 1)
            ''',
            (quiz_app['quiz_id'], quiz_app['student_id']),
        )
    token, first_attempt_id = _quiz_page(quiz_app)
    first = _submit(quiz_app, token, first_attempt_id)
    replay = _submit(quiz_app, token, first_attempt_id)
    assert first.status_code == 200
    assert replay.status_code == 200
    assert replay.get_json()['replayed'] is True
    _, second_attempt_id = _quiz_page(quiz_app)
    assert second_attempt_id != first_attempt_id
    with db_module.get_db() as conn:
        count = conn.execute(
            'SELECT COUNT(*) FROM quiz_attempts WHERE user_id = ? AND quiz_id = ?',
            (quiz_app['student_id'], quiz_app['quiz_id']),
        ).fetchone()[0]
    assert count == 2


def test_manual_quiz_creation_editing_publishing_and_submission(quiz_app):
    client = quiz_app['client']
    with client.session_transaction() as session:
        session['user_id'] = quiz_app['host_id']
    dashboard = client.get('/dashboard')
    token = re.search(rb'<meta name="csrf-token" content="([^"]+)"', dashboard.data).group(1).decode()
    created = client.post(
        f"/classroom/{quiz_app['classroom_id']}/quiz/new",
        data={
            'csrf_token': token,
            'title': 'Manual quiz',
            'timing_mode': 'overall',
            'overall_time': '90',
        },
    )
    edit_url = created.headers['Location']
    edit_page = client.get(edit_url)
    token = re.search(rb'<meta name="csrf-token" content="([^"]+)"', edit_page.data).group(1).decode()
    added = client.post(
        edit_url,
        json={
            'question_text': 'Manual question?',
            'topic': 'General',
            'options': [
                {'option_text': 'First', 'is_correct': 0},
                {'option_text': 'Second', 'is_correct': 1},
            ],
        },
        headers={'X-CSRFToken': token},
    )
    assert added.status_code == 200
    publish_url = edit_url.rsplit('/edit', 1)[0] + '/publish'
    published = client.post(publish_url, data={'csrf_token': token})
    assert published.status_code == 302
    manual_quiz_id = int(edit_url.rsplit('/', 2)[1])

    with client.session_transaction() as session:
        session['user_id'] = quiz_app['student_id']
    page = client.get(
        f"/classroom/{quiz_app['classroom_id']}/quiz/{manual_quiz_id}"
    )
    assert page.status_code == 200, page.location
    token = re.search(rb'<meta name="csrf-token" content="([^"]+)"', page.data).group(1).decode()
    attempt_id = int(re.search(rb'name="attempt_id" value="(\d+)"', page.data).group(1))
    with db_module.get_db() as conn:
        question_id = conn.execute(
            'SELECT id FROM questions WHERE quiz_id = ?', (manual_quiz_id,)
        ).fetchone()[0]
        option_id = conn.execute(
            '''
            SELECT id FROM options
            WHERE question_id = ? AND is_correct = 1
            ''',
            (question_id,),
        ).fetchone()[0]
    submitted = client.post(
        f"/classroom/{quiz_app['classroom_id']}/quiz/{manual_quiz_id}/submit",
        json={
            'attempt_id': attempt_id,
            'answers': {str(question_id): option_id},
        },
        headers={'X-CSRFToken': token},
    )
    assert submitted.status_code == 200
    assert submitted.get_json()['score'] == 1
