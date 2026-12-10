import hashlib
import re

import pytest
from werkzeug.security import check_password_hash, generate_password_hash

import app as app_module
import db as db_module


@pytest.fixture
def reset_app(tmp_path, monkeypatch):
    database_path = tmp_path / 'password-reset.db'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setitem(app_module.app.config, 'TESTING', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_ENABLED', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_TIME_LIMIT', None)
    monkeypatch.setitem(
        app_module.app.config,
        'SECRET_KEY',
        'test-reset-secret-with-at-least-32-characters',
    )
    monkeypatch.setitem(
        app_module.app.config,
        'PUBLIC_BASE_URL',
        'https://quiz.example.test',
    )
    db_module.init_db()
    with db_module.get_db() as conn:
        cursor = conn.execute(
            '''
            INSERT INTO users (username, email, password_hash)
            VALUES (?, ?, ?)
            ''',
            (
                'reset-user',
                'reset@example.test',
                generate_password_hash('old-password'),
            ),
        )
        user_id = cursor.lastrowid
    return {
        'client': app_module.app.test_client(),
        'user_id': user_id,
        'email': 'reset@example.test',
    }


def _csrf_token(client, path, **kwargs):
    response = client.get(path, **kwargs)
    assert response.status_code == 200
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    assert match
    return match.group(1).decode()


def _forgot(client, token, email, **kwargs):
    return client.post(
        '/forgot-password',
        data={'csrf_token': token, 'email': email},
        follow_redirects=True,
        **kwargs,
    )


def _reset(client, csrf_token, token, password='new-password'):
    return client.post(
        '/reset-password',
        data={
            'csrf_token': csrf_token,
            'reset_token': token,
            'password': password,
            'confirm_password': password,
        },
    )


def test_reset_request_is_generic_and_rate_limited(reset_app, monkeypatch):
    sent_links = []
    monkeypatch.setattr(
        app_module,
        'send_password_reset_email',
        lambda email, link: sent_links.append((email, link)),
    )
    client = reset_app['client']
    token = _csrf_token(
        client,
        '/forgot-password',
        base_url='http://attacker.example',
    )

    responses = [
        _forgot(
            client,
            token,
            reset_app['email'],
            base_url='http://attacker.example',
        )
        for _ in range(4)
    ]
    unknown_response = _forgot(
        client,
        token,
        'unknown@example.test',
        base_url='http://attacker.example',
    )

    assert all(response.status_code == 200 for response in responses)
    assert all(
        b'If that email is registered, we sent a password reset link.'
        in response.data
        for response in responses
    )
    assert b'If that email is registered, we sent a password reset link.' in unknown_response.data
    assert len(sent_links) == 3
    assert sent_links[0][0] == reset_app['email']
    assert sent_links[0][1].startswith('https://quiz.example.test/reset-password#')
    assert 'attacker.example' not in sent_links[0][1]
    assert len(sent_links[0][1].rsplit('#', 1)[1]) >= 40

    with db_module.get_db() as conn:
        rows = conn.execute(
            'SELECT token_hash FROM password_reset_tokens WHERE user_id = ?',
            (reset_app['user_id'],),
        ).fetchall()
    assert len(rows) == 1
    raw_token = sent_links[-1][1].rsplit('#', 1)[1]
    assert rows[0]['token_hash'] == hashlib.sha256(raw_token.encode()).hexdigest()
    assert raw_token != rows[0]['token_hash']


def test_password_reset_hashes_token_and_allows_single_use_login(
    reset_app,
    monkeypatch,
):
    sent_links = []
    monkeypatch.setattr(
        app_module,
        'send_password_reset_email',
        lambda email, link: sent_links.append(link),
    )
    client = reset_app['client']
    forgot_token = _csrf_token(client, '/forgot-password')
    _forgot(client, forgot_token, reset_app['email'])
    reset_token = sent_links[0].rsplit('#', 1)[1]
    reset_csrf_token = _csrf_token(client, '/reset-password')

    with db_module.get_db() as conn:
        row = conn.execute(
            'SELECT token_hash, expires_at FROM password_reset_tokens WHERE user_id = ?',
            (reset_app['user_id'],),
        ).fetchone()
        remaining_seconds = conn.execute(
            '''
            SELECT (julianday(expires_at) - julianday('now')) * 86400
            FROM password_reset_tokens WHERE user_id = ?
            ''',
            (reset_app['user_id'],),
        ).fetchone()[0]
        original_hash = conn.execute(
            'SELECT password_hash FROM users WHERE id = ?',
            (reset_app['user_id'],),
        ).fetchone()['password_hash']
    assert row['token_hash'] == hashlib.sha256(reset_token.encode()).hexdigest()
    assert reset_token not in row['token_hash']
    assert 1700 < remaining_seconds <= 1800

    reset_page = client.get('/reset-password#' + reset_token)
    assert reset_token.encode() not in reset_page.data
    assert b'window.location.hash.slice(1)' in reset_page.data
    assert b'window.location.pathname + window.location.hash' in reset_page.data
    response = _reset(client, reset_csrf_token, reset_token)
    assert response.status_code == 302
    assert response.headers['Location'].endswith('/login')

    with db_module.get_db() as conn:
        new_hash = conn.execute(
            'SELECT password_hash FROM users WHERE id = ?',
            (reset_app['user_id'],),
        ).fetchone()['password_hash']
        used_at = conn.execute(
            'SELECT used_at FROM password_reset_tokens WHERE user_id = ?',
            (reset_app['user_id'],),
        ).fetchone()['used_at']
    assert new_hash != original_hash
    assert check_password_hash(new_hash, 'new-password')
    assert used_at is not None
    assert _reset(client, reset_csrf_token, reset_token).status_code == 400

    login_token = _csrf_token(client, '/login')
    login_response = client.post(
        '/login',
        data={
            'csrf_token': login_token,
            'email': reset_app['email'],
            'password': 'new-password',
        },
    )
    assert login_response.status_code == 302
    with client.session_transaction() as session:
        assert session['user_id'] == reset_app['user_id']


def test_expired_and_invalid_reset_tokens_are_rejected(reset_app, monkeypatch):
    sent_links = []
    monkeypatch.setattr(
        app_module,
        'send_password_reset_email',
        lambda email, link: sent_links.append(link),
    )
    client = reset_app['client']
    forgot_token = _csrf_token(client, '/forgot-password')
    _forgot(client, forgot_token, reset_app['email'])
    reset_token = sent_links[0].rsplit('#', 1)[1]
    reset_csrf_token = _csrf_token(client, '/reset-password')

    assert _reset(client, reset_csrf_token, 'not-a-valid-token').status_code == 400
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE password_reset_tokens SET expires_at = datetime('now', '-1 minute') WHERE user_id = ?",
            (reset_app['user_id'],),
        )
    expired = _reset(client, reset_csrf_token, reset_token)
    assert expired.status_code == 400
    assert b'invalid or expired' in expired.data


def test_reset_routes_require_csrf_and_email_failure_does_not_leak_details(
    reset_app,
    caplog,
    monkeypatch,
):
    client = reset_app['client']
    assert client.post('/forgot-password', data={'email': reset_app['email']}).status_code == 400
    assert client.post(
        '/reset-password',
        data={
            'reset_token': 'token',
            'password': 'new-password',
            'confirm_password': 'new-password',
        },
    ).status_code == 400

    token = _csrf_token(client, '/forgot-password')

    def fail_email(*args):
        raise RuntimeError('private SMTP provider details')

    monkeypatch.setattr(app_module, 'send_password_reset_email', fail_email)
    response = _forgot(client, token, reset_app['email'])

    assert response.status_code == 200
    assert b'If that email is registered, we sent a password reset link.' in response.data
    assert 'private SMTP provider details' not in caplog.text
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM password_reset_tokens WHERE user_id = ?',
            (reset_app['user_id'],),
        ).fetchone()[0] == 0


def test_password_reset_migrations_are_idempotent_and_preserve_users(reset_app):
    db_module.init_db()
    db_module.init_db()
    with db_module.get_db() as conn:
        attempt_columns = {
            row['name']
            for row in conn.execute('PRAGMA table_info(quiz_attempts)').fetchall()
        }
        user_count = conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]
        tables = {
            row['name']
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert 'question_order_json' in attempt_columns
    assert 'password_reset_tokens' in tables
    assert 'password_reset_requests' in tables
    assert user_count == 1
