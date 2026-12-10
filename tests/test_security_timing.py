import json
import re

import pytest

import app as app_module
import analytics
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


def _add_questions(quiz_app, count):
    correct_options = {}
    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            'SELECT COALESCE(MAX(order_index), -1) FROM questions WHERE quiz_id = ?',
            (quiz_app['quiz_id'],),
        )
        order_index = cur.fetchone()[0] + 1
        for index in range(count):
            cur.execute(
                '''
                INSERT INTO questions
                    (quiz_id, question_text, topic, time_limit_seconds, order_index)
                VALUES (?, ?, 'General', 30, ?)
                ''',
                (quiz_app['quiz_id'], 'Extra question {}?'.format(index), order_index + index),
            )
            question_id = cur.lastrowid
            cur.execute(
                '''
                INSERT INTO options (question_id, option_text, is_correct, order_index)
                VALUES (?, 'Correct', 1, 0), (?, 'Wrong', 0, 1)
                ''',
                (question_id, question_id),
            )
            correct_options[question_id] = cur.execute(
                'SELECT id FROM options WHERE question_id = ? AND is_correct = 1',
                (question_id,),
            ).fetchone()[0]
    return correct_options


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


def test_unanswered_questions_count_in_score_and_topic_accuracy(quiz_app):
    extra_correct_options = _add_questions(quiz_app, 9)
    token, attempt_id = _quiz_page(quiz_app)
    answers = {
        str(quiz_app['question_id']): quiz_app['correct_option_id'],
        str(next(iter(extra_correct_options))): next(iter(extra_correct_options.values())),
    }

    response = _submit(quiz_app, token, attempt_id, answers)

    assert response.status_code == 200
    assert response.get_json()['score'] == 2
    assert response.get_json()['total'] == 10
    with db_module.get_db() as conn:
        stats = analytics.compute_topic_stats_for_attempt(
            conn.cursor(),
            attempt_id,
        )
        attempt = conn.execute(
            'SELECT score, total_questions FROM quiz_attempts WHERE id = ?',
            (attempt_id,),
        ).fetchone()
        report = conn.execute(
            'SELECT report_data_json FROM quiz_summary_reports WHERE quiz_id = ?',
            (quiz_app['quiz_id'],),
        ).fetchone()
    assert attempt['score'] == 2
    assert attempt['total_questions'] == 10
    assert stats == [{
        'topic': 'General',
        'attempted': 2,
        'total': 10,
        'correct': 2,
        'accuracy_pct': 20.0,
        'classification': 'Weak',
    }]
    report_topic = json.loads(report['report_data_json'])['topic_breakdown'][0]
    assert report_topic['total'] == 10
    assert report_topic['accuracy_pct'] == 20.0
    assert email_report_service._topic_insights([report_topic])[
        'overall_class_performance'
    ] == 20.0
    with db_module.get_db() as conn:
        legacy_report = json.loads(
            conn.execute(
                'SELECT report_data_json FROM quiz_summary_reports WHERE quiz_id = ?',
                (quiz_app['quiz_id'],),
            ).fetchone()['report_data_json']
        )
        legacy_report['topic_breakdown'][0].pop('total')
        conn.execute(
            'UPDATE quiz_summary_reports SET report_data_json = ? WHERE quiz_id = ?',
            (json.dumps(legacy_report), quiz_app['quiz_id']),
        )
        legacy = analytics.get_quiz_report(conn.cursor(), quiz_app['quiz_id'])
    assert legacy['topic_breakdown'][0]['total'] == 10
    assert legacy['topic_breakdown'][0]['accuracy_pct'] == 20.0
    result_page = quiz_app['client'].get('/attempt/{}'.format(attempt_id))
    assert result_page.status_code == 200
    assert b'2 / 10' in result_page.data
    assert b'20.0%' in result_page.data
    assert b'Unanswered' in result_page.data
    assert b'maxBarThickness: 18' in result_page.data


def test_expired_overall_submission_scores_all_questions_as_incorrect(quiz_app):
    extra_correct_options = _add_questions(quiz_app, 9)
    token, attempt_id = _quiz_page(quiz_app)
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quiz_attempts SET started_at = datetime('now', '-120 seconds') WHERE id = ?",
            (attempt_id,),
        )
    answers = {
        str(quiz_app['question_id']): quiz_app['correct_option_id'],
        **{
            str(question_id): option_id
            for question_id, option_id in extra_correct_options.items()
        },
    }

    response = _submit(quiz_app, token, attempt_id, answers)

    assert response.status_code == 409
    assert response.get_json()['late'] is True
    with db_module.get_db() as conn:
        row = conn.execute(
            'SELECT score, total_questions, is_late FROM quiz_attempts WHERE id = ?',
            (attempt_id,),
        ).fetchone()
    assert row['score'] == 0
    assert row['total_questions'] == 10
    assert row['is_late'] == 1


def test_host_score_keeps_best_attempt_denominator_with_that_attempt(quiz_app):
    with db_module.get_db() as conn:
        conn.execute(
            '''
            INSERT INTO quiz_attempts
                (user_id, quiz_id, submitted_at, score, total_questions)
            VALUES (?, ?, '2026-01-01 10:00:00', 9, 10)
            ''',
            (quiz_app['student_id'], quiz_app['quiz_id']),
        )
        conn.execute(
            '''
            INSERT INTO quiz_attempts
                (user_id, quiz_id, submitted_at, score, total_questions)
            VALUES (?, ?, '2026-01-02 10:00:00', 8, 20)
            ''',
            (quiz_app['student_id'], quiz_app['quiz_id']),
        )
        scores = analytics._quiz_attempt_scores(
            conn.cursor(),
            quiz_app['quiz_id'],
        )

    assert scores == [{
        'user_id': quiz_app['student_id'],
        'username': 'student',
        'score': 9,
        'total_questions': 10,
        'submitted_at': '2026-01-01 10:00:00',
    }]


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


def test_random_question_order_is_stable_per_attempt_and_answers_keep_mapping(
    quiz_app,
    monkeypatch,
):
    extra_correct_options = _add_questions(quiz_app, 3)
    correct_options = {
        quiz_app['question_id']: quiz_app['correct_option_id'],
        **extra_correct_options,
    }
    question_texts = {
        quiz_app['question_id']: 'Question?',
        **{
            question_id: 'Extra question {}?'.format(index)
            for index, question_id in enumerate(extra_correct_options)
        },
    }
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quizzes SET timing_mode = 'per_question', overall_time_seconds = NULL WHERE id = ?",
            (quiz_app['quiz_id'],),
        )
        conn.execute(
            "INSERT INTO users (username, email, password_hash) VALUES ('student-two', 'two@example.test', 'x')"
        )
        student_two_id = conn.execute(
            'SELECT id FROM users WHERE email = ?',
            ('two@example.test',),
        ).fetchone()[0]
        conn.execute(
            'INSERT INTO classroom_members (classroom_id, user_id) VALUES (?, ?)',
            (quiz_app['classroom_id'], student_two_id),
        )

    shuffle_calls = []

    def deterministic_shuffle(question_ids):
        shuffle_calls.append(tuple(question_ids))
        if len(shuffle_calls) == 1:
            question_ids.reverse()

    monkeypatch.setattr(app_module.random, 'shuffle', deterministic_shuffle)
    first_page = quiz_app['client'].get(
        '/classroom/{}/quiz/{}'.format(
            quiz_app['classroom_id'],
            quiz_app['quiz_id'],
        )
    )
    first_token = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"',
        first_page.data,
    ).group(1).decode()
    first_attempt = int(
        re.search(rb'name="attempt_id" value="(\d+)"', first_page.data).group(1)
    )
    first_order = [
        int(question_id)
        for question_id in re.findall(
            rb'class="question-card" data-question-id="(\d+)"',
            first_page.data,
        )
    ]
    refreshed = quiz_app['client'].get(
        '/classroom/{}/quiz/{}'.format(
            quiz_app['classroom_id'],
            quiz_app['quiz_id'],
        )
    )
    assert [
        int(question_id)
        for question_id in re.findall(
            rb'class="question-card" data-question-id="(\d+)"',
            refreshed.data,
        )
    ] == first_order
    assert len(shuffle_calls) == 1

    def answer_attempt(attempt_id, token, question_order):
        for question_id in question_order:
            route = (
                '/classroom/{}/quiz/{}/attempt/{}/question/{}/start'
                .format(
                    quiz_app['classroom_id'],
                    quiz_app['quiz_id'],
                    attempt_id,
                    question_id,
                )
            )
            started = quiz_app['client'].post(
                route,
                headers={'X-CSRFToken': token},
            )
            assert started.status_code == 200
            answer_route = route.replace('/start', '/answer')
            saved = quiz_app['client'].post(
                answer_route,
                json={'option_id': correct_options[question_id]},
                headers={'X-CSRFToken': token},
            )
            assert saved.status_code == 200
        return _submit(quiz_app, token, attempt_id)

    first_result = answer_attempt(first_attempt, first_token, first_order)
    assert first_result.get_json()['score'] == 4
    first_results_page = quiz_app['client'].get(
        '/attempt/{}'.format(first_attempt)
    )
    question_positions = [
        first_results_page.data.index(question_texts[question_id].encode())
        for question_id in first_order
    ]
    assert question_positions == sorted(question_positions)

    with quiz_app['client'].session_transaction() as session:
        session['user_id'] = student_two_id
    second_page = quiz_app['client'].get(
        '/classroom/{}/quiz/{}'.format(
            quiz_app['classroom_id'],
            quiz_app['quiz_id'],
        )
    )
    second_token = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"',
        second_page.data,
    ).group(1).decode()
    second_attempt = int(
        re.search(rb'name="attempt_id" value="(\d+)"', second_page.data).group(1)
    )
    second_order = [
        int(question_id)
        for question_id in re.findall(
            rb'class="question-card" data-question-id="(\d+)"',
            second_page.data,
        )
    ]
    assert second_order != first_order
    second_result = answer_attempt(second_attempt, second_token, second_order)
    assert second_result.get_json()['score'] == 4
    with db_module.get_db() as conn:
        orders = conn.execute(
            'SELECT user_id, question_order_json FROM quiz_attempts WHERE quiz_id = ? ORDER BY user_id',
            (quiz_app['quiz_id'],),
        ).fetchall()
    assert json.loads(orders[0]['question_order_json']) == first_order
    assert json.loads(orders[1]['question_order_json']) == second_order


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
