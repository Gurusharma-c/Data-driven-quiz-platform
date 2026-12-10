import json

import pytest

import app as app_module
import db as db_module
import email_report_service as email_service


@pytest.fixture
def email_environment(tmp_path, monkeypatch):
    database_path = tmp_path / 'email-service.db'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setitem(app_module.app.config, 'TESTING', True)
    db_module.init_db()
    email_service._host_report_timers.clear()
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
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Room', 'EMAIL1', ?)",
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
                (classroom_id, title, timing_mode, is_published, published_at)
            VALUES (?, 'Email quiz', 'overall', 1, CURRENT_TIMESTAMP)
            ''',
            (classroom_id,),
        )
        quiz_id = cur.lastrowid
        cur.execute(
            '''
            INSERT INTO questions (quiz_id, question_text, topic, order_index)
            VALUES (?, 'Question?', 'Science', 0)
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
        correct_option_id = cur.execute(
            'SELECT id FROM options WHERE question_id = ? AND is_correct = 1',
            (question_id,),
        ).fetchone()[0]
        cur.execute(
            '''
            INSERT INTO quiz_attempts
                (user_id, quiz_id, submitted_at, score, total_questions, answers_json)
            VALUES (?, ?, CURRENT_TIMESTAMP, 1, 1, ?)
            ''',
            (student_id, quiz_id, json.dumps({str(question_id): correct_option_id})),
        )
        attempt_id = cur.lastrowid
        cur.execute(
            '''
            INSERT INTO quiz_attendance
                (quiz_id, user_id, status, started_at, submitted_at, attempt_id)
            VALUES (?, ?, 'present', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, ?)
            ''',
            (quiz_id, student_id, attempt_id),
        )
    yield {
        'app': app_module.app,
        'host_id': host_id,
        'student_id': student_id,
        'classroom_id': classroom_id,
        'quiz_id': quiz_id,
    }
    email_service._host_report_timers.clear()


class FakeSMTP:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.events = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def ehlo(self):
        self.events.append(('ehlo',))

    def starttls(self, **kwargs):
        self.events.append(('starttls', kwargs))

    def login(self, username, password):
        self.events.append(('login', username, password))

    def sendmail(self, sender, recipients, message):
        self.events.append(('sendmail', sender, recipients, message))


@pytest.mark.parametrize('use_ssl', [False, True])
def test_smtp_helper_uses_configured_tls_or_ssl(monkeypatch, use_ssl):
    created = []

    def create_smtp(*args, **kwargs):
        smtp = FakeSMTP(*args, **kwargs)
        created.append(smtp)
        return smtp

    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)
    monkeypatch.setattr(email_service, 'MAIL_USERNAME', 'smtp-user')
    monkeypatch.setattr(email_service, 'MAIL_PASSWORD', 'test-only-password')
    monkeypatch.setattr(email_service, 'MAIL_SERVER', 'smtp.example.test')
    monkeypatch.setattr(email_service, 'MAIL_PORT', 465 if use_ssl else 587)
    monkeypatch.setattr(email_service, 'MAIL_USE_SSL', use_ssl)
    monkeypatch.setattr(email_service, 'MAIL_USE_TLS', not use_ssl)
    monkeypatch.setattr(email_service.smtplib, 'SMTP', create_smtp)
    monkeypatch.setattr(email_service.smtplib, 'SMTP_SSL', create_smtp)

    email_service._send_smtp_email(
        'student@example.test',
        'Quiz notice',
        '<p>Quiz available</p>',
    )

    smtp = created[0]
    assert ('login', 'smtp-user', 'test-only-password') in smtp.events
    assert any(event[0] == 'sendmail' for event in smtp.events)
    assert any(event[0] == 'starttls' for event in smtp.events) is not use_ssl
    assert smtp.args == ('smtp.example.test', 465 if use_ssl else 587)
    if use_ssl:
        assert 'context' in smtp.kwargs


def test_test_email_failure_returns_safe_message_and_hides_provider_details(
    email_environment,
    caplog,
    monkeypatch,
):
    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)
    monkeypatch.setattr(email_service, 'MAIL_USERNAME', 'smtp-user')
    monkeypatch.setattr(email_service, 'MAIL_PASSWORD', 'test-only-password')

    def fail_smtp(*args):
        raise RuntimeError('private SMTP response')

    monkeypatch.setattr(email_service, '_send_smtp_email', fail_smtp)
    sent, message = email_service.send_test_email(
        email_environment['app'],
        'host@example.test',
        'host',
    )

    assert sent is False
    assert message == 'Email could not be sent. Check SMTP settings and try again.'
    assert 'private SMTP response' not in message
    assert 'private SMTP response' not in caplog.text


def test_published_quiz_notifies_students_without_starting_a_thread(
    email_environment,
    monkeypatch,
):
    captured_threads = []
    sent = []

    class CapturedThread:
        def __init__(self, target, args=(), daemon=None):
            self.target = target
            self.args = args
            self.daemon = daemon
            captured_threads.append(self)

        def start(self):
            return None

    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)
    monkeypatch.setattr(email_service, 'Thread', CapturedThread)
    monkeypatch.setattr(
        email_service,
        '_send_smtp_email',
        lambda recipient, subject, body: sent.append((recipient, subject, body)),
    )

    email_service.notify_students_quiz_published(
        email_environment['app'],
        email_environment['quiz_id'],
        email_environment['classroom_id'],
    )

    assert len(captured_threads) == 1
    assert sent == []
    captured_threads[0].target(*captured_threads[0].args)
    assert len(sent) == 1
    assert sent[0][0] == 'student@example.test'
    assert 'Email quiz' in sent[0][1]


def test_publish_hook_keeps_120_minute_report_timer_without_starting_it(
    email_environment,
    monkeypatch,
):
    captured = {}
    notifications = []

    class CapturedTimer:
        def __init__(self, interval, function, args=()):
            captured['interval'] = interval
            captured['function'] = function
            captured['args'] = args
            self.function = function

        def start(self):
            captured['started'] = True

        def cancel(self):
            captured['cancelled'] = True

    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)
    monkeypatch.setattr(email_service, 'Timer', CapturedTimer)
    monkeypatch.setattr(
        email_service,
        'notify_students_quiz_published',
        lambda *args: notifications.append(args),
    )

    email_service.on_quiz_published(
        email_environment['app'],
        email_environment['quiz_id'],
        email_environment['classroom_id'],
    )

    assert captured['interval'] == 120 * 60
    assert captured['started'] is True
    assert notifications
    assert email_service._host_report_timers[email_environment['quiz_id']].function == captured['function']


def test_all_submitted_hook_sends_one_host_report_early(
    email_environment,
    monkeypatch,
):
    captured_threads = []
    sent = []
    cancelled = []

    class CapturedThread:
        def __init__(self, target, args=(), daemon=None):
            self.target = target
            self.args = args
            captured_threads.append(self)

        def start(self):
            return None

    class CapturedTimer:
        def cancel(self):
            cancelled.append(True)

    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)
    monkeypatch.setattr(email_service, 'Thread', CapturedThread)
    monkeypatch.setattr(
        email_service,
        '_send_smtp_email',
        lambda recipient, subject, body: sent.append((recipient, subject, body)),
    )
    email_service._host_report_timers[email_environment['quiz_id']] = CapturedTimer()

    email_service.on_quiz_submitted(
        email_environment['app'],
        email_environment['quiz_id'],
        email_environment['classroom_id'],
    )

    assert len(captured_threads) == 1
    captured_threads[0].target(*captured_threads[0].args)
    assert len(sent) == 1
    assert sent[0][0] == 'host@example.test'
    assert cancelled == [True]
    assert email_service._send_host_report(
        email_environment['app'],
        email_environment['quiz_id'],
        email_environment['classroom_id'],
        'duplicate-check',
    ) is False
    assert len(sent) == 1


def test_host_report_smtp_failure_is_retried_and_details_stay_private(
    email_environment,
    caplog,
    monkeypatch,
):
    attempts = []
    monkeypatch.setattr(email_service, 'MAIL_ENABLED', True)

    def fail_smtp(*args):
        attempts.append(args)
        raise RuntimeError('private SMTP response')

    monkeypatch.setattr(email_service, '_send_smtp_email', fail_smtp)

    sent = email_service._send_host_report(
        email_environment['app'],
        email_environment['quiz_id'],
        email_environment['classroom_id'],
        'test',
    )

    assert sent is False
    assert len(attempts) == 2
    assert 'private SMTP response' not in caplog.text
    with db_module.get_db() as conn:
        delivery = conn.execute(
            'SELECT status, error_message, retry_count FROM quiz_email_deliveries WHERE quiz_id = ?',
            (email_environment['quiz_id'],),
        ).fetchone()
    assert delivery['status'] == 'failed'
    assert delivery['error_message'] == 'RuntimeError'
    assert delivery['retry_count'] == 1


def test_reset_email_escapes_link_and_does_not_log_token(monkeypatch, caplog):
    token = 'secret-reset-token'
    captured = []
    monkeypatch.setattr(
        email_service,
        '_send_smtp_email',
        lambda recipient, subject, body: captured.append(body),
    )

    email_service.send_password_reset_email(
        'student@example.test',
        'https://quiz.example.test/reset-password#' + token,
    )

    assert token in captured[0]
    assert token not in caplog.text
