import sqlite3

import pytest

import db as db_module


@pytest.fixture
def rag_database(tmp_path, monkeypatch):
    database_path = tmp_path / 'rag_schema.db'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    db_module.init_db()

    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES ('owner', 'owner@example.test', 'hash')"
        )
        user_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Class', 'RAG123', ?)",
            (user_id,),
        )
        classroom_id = cur.lastrowid
        cur.execute(
            '''
            INSERT INTO quizzes (classroom_id, title, timing_mode)
            VALUES (?, 'Source quiz', 'overall')
            ''',
            (classroom_id,),
        )
        quiz_id = cur.lastrowid

    return {
        'user_id': user_id,
        'classroom_id': classroom_id,
        'quiz_id': quiz_id,
    }


def _insert_document(cur, quiz_id, user_id, original_filename='notes.pdf'):
    cur.execute(
        '''
        INSERT INTO rag_documents
            (quiz_id, uploaded_by_user_id, original_filename, stored_path,
             file_type, file_size_bytes, checksum_sha256)
        VALUES (?, ?, ?, ?, 'pdf', 1024, ?)
        ''',
        (quiz_id, user_id, original_filename, 'documents/notes.pdf', 'a' * 64),
    )
    return cur.lastrowid


def test_rag_tables_have_expected_columns_and_defaults(rag_database):
    with db_module.get_db() as conn:
        tables = {
            row['name']
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {'rag_documents', 'rag_chunks', 'rag_question_drafts'} <= tables

        document_columns = {
            row['name'] for row in conn.execute('PRAGMA table_info(rag_documents)')
        }
        chunk_columns = {
            row['name'] for row in conn.execute('PRAGMA table_info(rag_chunks)')
        }
        draft_columns = {
            row['name']
            for row in conn.execute('PRAGMA table_info(rag_question_drafts)')
        }
    assert {
        'id', 'quiz_id', 'uploaded_by_user_id', 'original_filename', 'stored_path',
        'file_type', 'file_size_bytes', 'checksum_sha256', 'processing_status',
        'error_message', 'chunk_count', 'created_at', 'updated_at',
    } <= document_columns
    assert {
        'id', 'document_id', 'chunk_index', 'source_page_number',
        'chroma_vector_id', 'created_at',
    } <= chunk_columns
    assert {
        'id', 'quiz_id', 'created_by_user_id', 'topic', 'draft_json',
        'created_at', 'updated_at',
    } <= draft_columns


def test_migration_is_idempotent_and_preserves_existing_records(rag_database):
    with db_module.get_db() as conn:
        original_user = conn.execute(
            'SELECT id, username, email FROM users WHERE id = ?',
            (rag_database['user_id'],),
        ).fetchone()
        original_quiz = conn.execute(
            'SELECT id, classroom_id, title FROM quizzes WHERE id = ?',
            (rag_database['quiz_id'],),
        ).fetchone()
        existing_schema = {
            table: [tuple(row) for row in conn.execute('PRAGMA table_info({})'.format(table))]
            for table in ('users', 'classrooms', 'quizzes', 'questions', 'options', 'quiz_attempts')
        }
        # Simulate the pre-RAG database using only this isolated test database.
        conn.execute('DROP TABLE rag_chunks')
        conn.execute('DROP TABLE rag_documents')
        db_module.run_migrations(conn)
        db_module.run_migrations(conn)

        assert tuple(conn.execute(
            'SELECT id, username, email FROM users WHERE id = ?',
            (rag_database['user_id'],),
        ).fetchone()) == tuple(original_user)
        assert tuple(conn.execute(
            'SELECT id, classroom_id, title FROM quizzes WHERE id = ?',
            (rag_database['quiz_id'],),
        ).fetchone()) == tuple(original_quiz)
        assert existing_schema == {
            table: [tuple(row) for row in conn.execute('PRAGMA table_info({})'.format(table))]
            for table in existing_schema
        }
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            ('rag_question_drafts',),
        ).fetchone()


def test_draft_migration_is_idempotent_and_foreign_keys_cascade(rag_database):
    with db_module.get_db() as conn:
        conn.execute('DROP TABLE rag_question_drafts')
        db_module.run_migrations(conn)
        db_module.run_migrations(conn)
        cursor = conn.execute(
            '''
            INSERT INTO rag_question_drafts
                (quiz_id, created_by_user_id, topic, draft_json)
            VALUES (?, ?, 'Biology', '{}')
            ''',
            (rag_database['quiz_id'], rag_database['user_id']),
        )
        draft_id = cursor.lastrowid
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 1
        foreign_keys = {
            row['table']: row['on_delete']
            for row in conn.execute(
                'PRAGMA foreign_key_list(rag_question_drafts)'
            ).fetchall()
        }
        assert foreign_keys == {'quizzes': 'CASCADE', 'users': 'CASCADE'}

        conn.execute('DELETE FROM quizzes WHERE id = ?', (rag_database['quiz_id'],))
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 0


def test_database_allows_only_one_document_per_quiz(rag_database):
    with db_module.get_db() as conn:
        _insert_document(conn.cursor(), rag_database['quiz_id'], rag_database['user_id'])

    with pytest.raises(sqlite3.IntegrityError):
        with db_module.get_db() as conn:
            _insert_document(
                conn.cursor(),
                rag_database['quiz_id'],
                rag_database['user_id'],
                'second.pdf',
            )


def test_chunks_are_unique_and_cascade_with_their_document(rag_database):
    with db_module.get_db() as conn:
        document_id = _insert_document(
            conn.cursor(), rag_database['quiz_id'], rag_database['user_id']
        )
        conn.execute(
            '''
            INSERT INTO rag_chunks
                (document_id, chunk_index, source_page_number, chroma_vector_id)
            VALUES (?, 0, 1, 'vector-1')
            ''',
            (document_id,),
        )

    with pytest.raises(sqlite3.IntegrityError):
        with db_module.get_db() as conn:
            conn.execute(
                'INSERT INTO rag_chunks (document_id, chunk_index) VALUES (?, 0)',
                (document_id,),
            )

    with db_module.get_db() as conn:
        conn.execute('DELETE FROM rag_documents WHERE id = ?', (document_id,))
        remaining = conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE document_id = ?',
            (document_id,),
        ).fetchone()[0]
    assert remaining == 0


def test_foreign_keys_reject_missing_quiz_user_and_document(rag_database):
    with db_module.get_db() as conn:
        assert conn.execute('PRAGMA foreign_keys').fetchone()[0] == 1

    with pytest.raises(sqlite3.IntegrityError):
        with db_module.get_db() as conn:
            _insert_document(conn.cursor(), -1, rag_database['user_id'])

    with pytest.raises(sqlite3.IntegrityError):
        with db_module.get_db() as conn:
            _insert_document(conn.cursor(), rag_database['quiz_id'], -1)

    with pytest.raises(sqlite3.IntegrityError):
        with db_module.get_db() as conn:
            conn.execute(
                'INSERT INTO rag_chunks (document_id, chunk_index) VALUES (-1, 0)'
            )
