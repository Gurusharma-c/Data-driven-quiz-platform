import re
from contextlib import contextmanager
from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app as app_module
import db as db_module
import rag_ingestion_service
from rag_ingestion_service import (
    chunk_text,
    process_document,
)


@pytest.fixture
def ingestion_app(tmp_path, monkeypatch):
    database_path = tmp_path / 'ingestion.db'
    storage_path = tmp_path / 'private-documents'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setattr(app_module, 'RAG_STORAGE_DIR', str(storage_path))
    monkeypatch.setattr(app_module, 'RAG_MAX_UPLOAD_BYTES', 1024 * 1024)
    monkeypatch.setattr(app_module, 'RAG_CHUNK_SIZE', 32)
    monkeypatch.setattr(app_module, 'RAG_CHUNK_OVERLAP', 4)
    monkeypatch.setitem(
        app_module.app.config,
        'MAX_CONTENT_LENGTH',
        1024 * 1024 + 64 * 1024,
    )
    monkeypatch.setitem(app_module.app.config, 'TESTING', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_ENABLED', True)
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
            "INSERT INTO users (username, email, password_hash) VALUES ('outsider', 'outsider@example.test', 'x')"
        )
        outsider_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Room', 'DOC123', ?)",
            (host_id,),
        )
        classroom_id = cur.lastrowid
        cur.execute(
            'INSERT INTO classroom_members (classroom_id, user_id) VALUES (?, ?)',
            (classroom_id, student_id),
        )
        cur.execute(
            "INSERT INTO quizzes (classroom_id, title, timing_mode) VALUES (?, 'Notes quiz', 'overall')",
            (classroom_id,),
        )
        quiz_id = cur.lastrowid

    return {
        'client': app_module.app.test_client(),
        'host_id': host_id,
        'student_id': student_id,
        'outsider_id': outsider_id,
        'classroom_id': classroom_id,
        'quiz_id': quiz_id,
        'storage_path': storage_path,
    }


def _csrf_token(client):
    response = client.get('/dashboard')
    assert response.status_code == 200
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    return match.group(1).decode()


def _upload(ingestion_app, filename, content, user_id=None):
    client = ingestion_app['client']
    if user_id is not None:
        with client.session_transaction() as session:
            session['user_id'] = user_id
    token = _csrf_token(client)
    return client.post(
        f"/classroom/{ingestion_app['classroom_id']}/quiz/{ingestion_app['quiz_id']}/document",
        data={
            'csrf_token': token,
            'document': (BytesIO(content), filename),
        },
        content_type='multipart/form-data',
    )


def _redirected_page(client, response):
    return client.get(response.headers['Location'])


def _make_pdf(page_texts):
    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
    }))
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F1'): font}),
        })
        if text:
            stream = DecodedStreamObject()
            stream.set_data(
                ('BT /F1 12 Tf 72 720 Td ({}) Tj ET'.format(text)).encode('ascii')
            )
            page[NameObject('/Contents')] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_valid_txt_upload_stores_chunks_without_text_or_public_path(ingestion_app):
    content = b'alpha\r\nbeta\rgamma'
    response = _upload(
        ingestion_app,
        r'..\outside\lesson.txt',
        content,
        ingestion_app['host_id'],
    )
    assert response.status_code == 302
    assert str(ingestion_app['storage_path']) not in response.get_data(as_text=True)

    with db_module.get_db() as conn:
        document = conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone()
        chunks = conn.execute(
            '''
            SELECT chunk_index, source_page_number, chroma_vector_id
            FROM rag_chunks WHERE document_id = ? ORDER BY chunk_index
            ''',
            (document['id'],),
        ).fetchall()
        chunk_columns = {
            row['name'] for row in conn.execute('PRAGMA table_info(rag_chunks)')
        }

    assert document['original_filename'] == 'lesson.txt'
    assert document['file_type'] == 'txt'
    assert document['file_size_bytes'] == len(content)
    assert document['processing_status'] == 'completed'
    assert document['chunk_count'] == len(chunks)
    assert re.fullmatch(r'[0-9a-f]{64}', document['checksum_sha256'])
    assert re.fullmatch(r'[0-9a-f]{32}\.txt', document['stored_path'])
    assert (ingestion_app['storage_path'] / document['stored_path']).is_file()
    assert [row['chunk_index'] for row in chunks] == list(range(len(chunks)))
    assert all(row['source_page_number'] is None for row in chunks)
    assert all(row['chroma_vector_id'] is None for row in chunks)
    assert 'text' not in chunk_columns


def test_pdf_extraction_preserves_one_based_page_numbers():
    processed = process_document(
        'course.pdf',
        _make_pdf(['First page', 'Second page']),
        max_upload_bytes=100000,
        chunk_size=1000,
        overlap=100,
    )
    assert [chunk['source_page_number'] for chunk in processed['chunks']] == [1, 2]
    assert [chunk['text'] for chunk in processed['chunks']] == [
        'First page',
        'Second page',
    ]


def test_txt_chunks_have_null_page_numbers_and_normalized_line_endings():
    processed = process_document(
        'notes.txt',
        b'line one\r\nline two\rline three',
        max_upload_bytes=1000,
        chunk_size=100,
        overlap=10,
    )
    assert len(processed['chunks']) == 1
    assert processed['chunks'][0]['source_page_number'] is None
    assert processed['chunks'][0]['text'] == 'line one\nline two\nline three'


def test_chunk_size_and_overlap_are_deterministic():
    assert chunk_text('ABCDEFGHIJKL', chunk_size=6, overlap=2) == [
        'ABCDEF',
        'EFGHIJ',
        'IJKL',
    ]
    assert chunk_text('   ', chunk_size=4, overlap=1) == []
    with pytest.raises(ValueError):
        chunk_text('text', chunk_size=4, overlap=4)


@pytest.mark.parametrize(
    ('filename', 'content', 'expected_error'),
    [
        ('notes.exe', b'plain text', 'Only PDF and TXT'),
        ('notes.pdf', b'plain text', 'does not match'),
        ('notes.txt', b'%PDF-not-text', 'does not match'),
        ('notes.txt', b'\xff\xfe', 'UTF-8'),
    ],
)
def test_rejects_unsupported_or_mismatched_files(
    ingestion_app, filename, content, expected_error
):
    response = _upload(ingestion_app, filename, content, ingestion_app['host_id'])
    assert response.status_code == 302
    assert expected_error.encode() in _redirected_page(
        ingestion_app['client'], response
    ).data
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_rejects_empty_file_and_pdf_without_extractable_text(ingestion_app):
    empty = _upload(ingestion_app, 'empty.txt', b'', ingestion_app['host_id'])
    assert empty.status_code == 302
    assert b'Uploaded file is empty' in _redirected_page(
        ingestion_app['client'], empty
    ).data

    no_text = _upload(
        ingestion_app,
        'blank.pdf',
        _make_pdf([None]),
        ingestion_app['host_id'],
    )
    assert no_text.status_code == 302
    assert b'PDF contains no extractable text' in _redirected_page(
        ingestion_app['client'], no_text
    ).data
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_rejects_malformed_pdf_without_storing_it(ingestion_app):
    response = _upload(
        ingestion_app,
        'malformed.pdf',
        b'%PDF-1.4\nnot a valid PDF',
        ingestion_app['host_id'],
    )
    assert response.status_code == 302
    assert b'PDF is malformed or unreadable' in _redirected_page(
        ingestion_app['client'], response
    ).data
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_rejects_oversized_upload(ingestion_app, monkeypatch):
    monkeypatch.setattr(app_module, 'RAG_MAX_UPLOAD_BYTES', 8)
    response = _upload(ingestion_app, 'large.txt', b'0123456789', ingestion_app['host_id'])
    assert response.status_code == 302
    assert b'exceeds the configured upload size limit' in _redirected_page(
        ingestion_app['client'], response
    ).data
    assert not ingestion_app['storage_path'].exists()


@pytest.mark.parametrize('user_key', ['student_id', 'outsider_id'])
def test_only_classroom_host_can_upload(ingestion_app, user_key):
    response = _upload(
        ingestion_app,
        'notes.txt',
        b'valid notes',
        ingestion_app[user_key],
    )
    assert response.status_code == 302
    assert response.headers['Location'].endswith('/dashboard')
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_rejects_host_upload_when_quiz_is_not_in_classroom(ingestion_app):
    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Other room', 'OTHER1', ?)",
            (ingestion_app['host_id'],),
        )
        other_classroom_id = cur.lastrowid
    client = ingestion_app['client']
    with client.session_transaction() as session:
        session['user_id'] = ingestion_app['host_id']
    token = _csrf_token(client)
    response = client.post(
        f"/classroom/{other_classroom_id}/quiz/{ingestion_app['quiz_id']}/document",
        data={
            'csrf_token': token,
            'document': (BytesIO(b'valid notes'), 'notes.txt'),
        },
        content_type='multipart/form-data',
    )
    assert response.status_code == 302
    assert 'classroom' in response.headers['Location']
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_upload_route_rejects_missing_csrf_token(ingestion_app):
    client = ingestion_app['client']
    with client.session_transaction() as session:
        session['user_id'] = ingestion_app['host_id']
    response = client.post(
        f"/classroom/{ingestion_app['classroom_id']}/quiz/{ingestion_app['quiz_id']}/document",
        data={'document': (BytesIO(b'valid notes'), 'notes.txt')},
        content_type='multipart/form-data',
    )
    assert response.status_code == 400
    with db_module.get_db() as conn:
        assert conn.execute('SELECT COUNT(*) FROM rag_documents').fetchone()[0] == 0
    assert not ingestion_app['storage_path'].exists()


def test_replacement_is_safe_and_preserves_old_document_on_database_failure(ingestion_app):
    first = _upload(
        ingestion_app, 'first.txt', b'first source', ingestion_app['host_id']
    )
    assert first.status_code == 302
    with db_module.get_db() as conn:
        previous = dict(conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone())
    old_file = ingestion_app['storage_path'] / previous['stored_path']
    assert old_file.is_file()

    with db_module.get_db() as conn:
        conn.execute('''
            CREATE TRIGGER fail_rag_chunk_insert
            BEFORE INSERT ON rag_chunks
            BEGIN
                SELECT RAISE(FAIL, 'injected database error');
            END
        ''')
    failed_replacement = _upload(
        ingestion_app, 'second.txt', b'second source', ingestion_app['host_id']
    )
    assert failed_replacement.status_code == 302
    assert b'Any existing document was retained' in _redirected_page(
        ingestion_app['client'], failed_replacement
    ).data

    with db_module.get_db() as conn:
        current = dict(conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone())
        chunk_count = conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE document_id = ?',
            (previous['id'],),
        ).fetchone()[0]
    assert current['id'] == previous['id']
    assert current['stored_path'] == previous['stored_path']
    assert chunk_count == previous['chunk_count']
    assert old_file.is_file()
    assert list(ingestion_app['storage_path'].glob('*.txt')) == [old_file]


def test_unexpected_database_error_cleans_new_file_and_preserves_old_document(
    ingestion_app, monkeypatch
):
    _upload(ingestion_app, 'first.txt', b'first source', ingestion_app['host_id'])
    with db_module.get_db() as conn:
        previous = dict(conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone())
    old_file = ingestion_app['storage_path'] / previous['stored_path']
    assert old_file.is_file()

    original_get_db = db_module.get_db

    @contextmanager
    def fail_before_commit():
        with original_get_db() as conn:
            yield conn
            raise RuntimeError('injected unexpected transaction failure')

    monkeypatch.setattr(rag_ingestion_service, 'get_db', fail_before_commit)
    failed_replacement = _upload(
        ingestion_app, 'second.txt', b'second source', ingestion_app['host_id']
    )
    assert failed_replacement.status_code == 302
    assert b'Any existing document was retained' in _redirected_page(
        ingestion_app['client'], failed_replacement
    ).data

    with db_module.get_db() as conn:
        current = dict(conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone())
        chunk_count = conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE document_id = ?',
            (previous['id'],),
        ).fetchone()[0]
    assert current['id'] == previous['id']
    assert current['stored_path'] == previous['stored_path']
    assert chunk_count == previous['chunk_count']
    assert old_file.is_file()
    assert list(ingestion_app['storage_path'].glob('*.txt')) == [old_file]


def test_successful_replacement_removes_old_file_and_keeps_one_document(ingestion_app):
    _upload(ingestion_app, 'first.txt', b'first source', ingestion_app['host_id'])
    with db_module.get_db() as conn:
        old_path = conn.execute(
            'SELECT stored_path FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchone()['stored_path']

    replaced = _upload(
        ingestion_app, 'replacement.txt', b'replacement source', ingestion_app['host_id']
    )
    assert replaced.status_code == 302
    with db_module.get_db() as conn:
        rows = conn.execute(
            'SELECT stored_path, original_filename FROM rag_documents WHERE quiz_id = ?',
            (ingestion_app['quiz_id'],),
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]['original_filename'] == 'replacement.txt'
    assert rows[0]['stored_path'] != old_path
    assert not (ingestion_app['storage_path'] / old_path).exists()
    assert (ingestion_app['storage_path'] / rows[0]['stored_path']).is_file()
