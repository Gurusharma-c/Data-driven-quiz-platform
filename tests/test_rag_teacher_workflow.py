import hashlib
import json
import re

import pytest

import app as app_module
import db as db_module


SOURCE_CHUNKS = [{
    'text': 'Chlorophyll absorbs light energy during photosynthesis.',
    'chunk_index': 0,
    'page_number': 1,
}]

GENERATED_QUESTIONS = [
    {
        'question': 'What does chlorophyll absorb?',
        'options': ['Light energy', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source says chlorophyll absorbs light energy.',
        'source_references': [{'chunk_index': 0, 'page_number': 1}],
    },
    {
        'question': 'Which pigment absorbs light energy?',
        'options': ['Chlorophyll', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source identifies chlorophyll as absorbing light energy.',
        'source_references': [{'chunk_index': 0, 'page_number': 1}],
    },
]


@pytest.fixture
def teacher_rag_app(tmp_path, monkeypatch):
    database_path = tmp_path / 'teacher-rag.db'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setitem(app_module.app.config, 'TESTING', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_ENABLED', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_TIME_LIMIT', None)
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
            "INSERT INTO users (username, email, password_hash) VALUES ('other-host', 'other@example.test', 'x')"
        )
        other_host_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Room', 'AI1234', ?)",
            (host_id,),
        )
        classroom_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Other room', 'AI5678', ?)",
            (other_host_id,),
        )
        other_classroom_id = cur.lastrowid
        cur.execute(
            "INSERT INTO quizzes (classroom_id, title, timing_mode) VALUES (?, 'AI quiz', 'overall')",
            (classroom_id,),
        )
        quiz_id = cur.lastrowid
        cur.execute(
            "INSERT INTO quizzes (classroom_id, title, timing_mode) VALUES (?, 'Other quiz', 'overall')",
            (other_classroom_id,),
        )
        other_quiz_id = cur.lastrowid

    service_calls = {'index': [], 'generate': [], 'retrieve': [], 'validate': []}

    def fake_index(requested_quiz_id):
        service_calls['index'].append(requested_quiz_id)
        with db_module.get_db() as conn:
            conn.execute(
                '''
                UPDATE rag_chunks SET chroma_vector_id = 'vector-{}'
                WHERE document_id = (
                    SELECT id FROM rag_documents WHERE quiz_id = ?
                )
                '''.format(requested_quiz_id),
                (requested_quiz_id,),
            )
        return 1

    def fake_generate(requested_quiz_id, topic, difficulty, question_count):
        service_calls['generate'].append(
            (requested_quiz_id, topic, difficulty, question_count)
        )
        return [
            GENERATED_QUESTIONS[index % len(GENERATED_QUESTIONS)]
            for index in range(question_count)
        ]

    def fake_retrieve(requested_quiz_id, topic, top_k):
        service_calls['retrieve'].append((requested_quiz_id, topic, top_k))
        return SOURCE_CHUNKS

    def fake_validate(questions, chunks):
        service_calls['validate'].append((questions, chunks))
        return True

    monkeypatch.setattr(
        app_module.rag_retrieval_service,
        'index_document',
        fake_index,
    )
    monkeypatch.setattr(
        app_module.rag_generation_service,
        'generate_questions',
        fake_generate,
    )
    monkeypatch.setattr(
        app_module.rag_retrieval_service,
        'retrieve_relevant_chunks',
        fake_retrieve,
    )
    monkeypatch.setattr(
        app_module.rag_validation_service,
        'validate_questions',
        fake_validate,
    )

    client = app_module.app.test_client()
    with client.session_transaction() as session:
        session['user_id'] = host_id
    return {
        'client': client,
        'host_id': host_id,
        'student_id': student_id,
        'other_host_id': other_host_id,
        'classroom_id': classroom_id,
        'quiz_id': quiz_id,
        'other_classroom_id': other_classroom_id,
        'other_quiz_id': other_quiz_id,
        'service_calls': service_calls,
    }


def _edit_url(environment, classroom_id=None, quiz_id=None):
    return '/classroom/{}/quiz/{}/edit'.format(
        classroom_id or environment['classroom_id'],
        quiz_id or environment['quiz_id'],
    )


def _csrf_token(environment):
    response = environment['client'].get(_edit_url(environment))
    assert response.status_code == 200
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    return match.group(1).decode()


def _post(environment, path, token, payload=None):
    return environment['client'].post(
        path,
        json=payload if payload is not None else {},
        headers={'X-CSRFToken': token},
    )


def _add_document(environment, indexed=False, quiz_id=None, uploader_id=None):
    quiz_id = quiz_id or environment['quiz_id']
    uploader_id = uploader_id or environment['host_id']
    with db_module.get_db() as conn:
        cursor = conn.execute(
            '''
            INSERT INTO rag_documents
                (quiz_id, uploaded_by_user_id, original_filename, stored_path,
                 file_type, file_size_bytes, checksum_sha256, processing_status,
                 chunk_count)
            VALUES (?, ?, 'notes.txt', 'private.txt', 'txt', 32, ?, 'completed', 1)
            ''',
            (
                quiz_id,
                uploader_id,
                hashlib.sha256(b'notes').hexdigest(),
            ),
        )
        document_id = cursor.lastrowid
        conn.execute(
            '''
            INSERT INTO rag_chunks
                (document_id, chunk_index, source_page_number, chroma_vector_id)
            VALUES (?, 0, 1, ?)
            ''',
            (document_id, 'vector-initial' if indexed else None),
        )
    return document_id


def _add_draft(environment, topic='biology', question=None, user_id=None, quiz_id=None):
    question = question or GENERATED_QUESTIONS[0]
    with db_module.get_db() as conn:
        cursor = conn.execute(
            '''
            INSERT INTO rag_question_drafts
                (quiz_id, created_by_user_id, topic, draft_json)
            VALUES (?, ?, ?, ?)
            ''',
            (
                quiz_id or environment['quiz_id'],
                user_id or environment['host_id'],
                topic,
                json.dumps(question),
            ),
        )
    return cursor.lastrowid


def _generate_url(environment):
    return '/classroom/{}/quiz/{}/rag/generate'.format(
        environment['classroom_id'],
        environment['quiz_id'],
    )


def _draft_payload(draft_id, **updates):
    payload = {
        'draft_id': draft_id,
        'question': 'Reviewed question?',
        'options': ['A', 'B', 'C', 'D'],
        'correct_option_index': 1,
        'explanation': 'Reviewed explanation.',
    }
    payload.update(updates)
    return payload


def _save_url(environment):
    return '/classroom/{}/quiz/{}/rag/questions/save'.format(
        environment['classroom_id'],
        environment['quiz_id'],
    )


def test_ai_review_section_shows_indexing_status_and_persisted_drafts(
    teacher_rag_app,
):
    _add_document(teacher_rag_app, indexed=True)
    _add_draft(teacher_rag_app)

    response = teacher_rag_app['client'].get(_edit_url(teacher_rag_app))

    assert response.status_code == 200
    assert b'Generate Questions with AI' in response.data
    assert b'Re-index source document' in response.data
    assert b'What does chlorophyll absorb?' in response.data
    assert b'page_number' in response.data
    assert b'page ' in response.data
    assert b'id="ai-select-all"' in response.data
    assert b'id="ai-deselect-all"' in response.data
    assert b'setAllSelected(true)' in response.data
    assert b'setAllSelected(false)' in response.data
    assert b'checkbox.checked = selected' in response.data
    match = re.search(rb'<input id="ai-question-count"[^>]*>', response.data)
    assert match
    input_markup = match.group()
    assert b'type="number"' in input_markup
    assert b'min="1"' in input_markup
    assert b'max="30"' in input_markup
    assert b'step="1"' in input_markup
    assert b'value="10"' in input_markup
    assert b'required' in input_markup
    assert b'Number.isInteger(questionCount)' in response.data


@pytest.mark.parametrize(
    'suffix',
    ['rag/index', 'rag/generate'],
)
def test_students_cannot_index_or_generate(teacher_rag_app, suffix):
    _add_document(teacher_rag_app, indexed=True)
    token = _csrf_token(teacher_rag_app)
    with teacher_rag_app['client'].session_transaction() as session:
        session['user_id'] = teacher_rag_app['student_id']

    response = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/{}'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
            suffix,
        ),
        token,
        {'topic': 'biology', 'difficulty': 'easy', 'question_count': 1},
    )

    assert response.status_code == 302
    assert not teacher_rag_app['service_calls']['index']
    assert not teacher_rag_app['service_calls']['generate']


def test_other_host_cannot_access_quiz_or_existing_draft(teacher_rag_app):
    _add_document(teacher_rag_app, indexed=True)
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)
    with teacher_rag_app['client'].session_transaction() as session:
        session['user_id'] = teacher_rag_app['other_host_id']

    index = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/rag/index'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
        ),
        token,
    )
    delete = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/rag/drafts/{}/delete'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
            draft_id,
        ),
        token,
    )

    assert index.status_code == 302
    assert delete.status_code == 302
    assert not teacher_rag_app['service_calls']['index']
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 1


def test_quiz_must_belong_to_requested_classroom(teacher_rag_app):
    _add_document(
        teacher_rag_app,
        indexed=True,
        quiz_id=teacher_rag_app['other_quiz_id'],
        uploader_id=teacher_rag_app['other_host_id'],
    )
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/rag/index'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['other_quiz_id'],
        ),
        token,
    )

    assert response.status_code == 404
    assert not teacher_rag_app['service_calls']['index']


def test_index_requires_completed_document_and_updates_index_status(teacher_rag_app):
    token = _csrf_token(teacher_rag_app)
    index_url = '/classroom/{}/quiz/{}/rag/index'.format(
        teacher_rag_app['classroom_id'],
        teacher_rag_app['quiz_id'],
    )
    missing = _post(teacher_rag_app, index_url, token)
    assert missing.status_code == 409

    _add_document(teacher_rag_app, indexed=False)
    indexed = _post(teacher_rag_app, index_url, token)
    assert indexed.status_code == 200
    assert indexed.get_json()['indexed_chunk_count'] == 1
    assert teacher_rag_app['service_calls']['index'] == [teacher_rag_app['quiz_id']]


def test_index_errors_are_not_exposed(teacher_rag_app, monkeypatch):
    _add_document(teacher_rag_app, indexed=False)
    token = _csrf_token(teacher_rag_app)

    def fail_index(_quiz_id):
        raise app_module.rag_retrieval_service.RAGIndexingError(
            'private path and provider details'
        )

    monkeypatch.setattr(
        app_module.rag_retrieval_service,
        'index_document',
        fail_index,
    )
    response = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/rag/index'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
        ),
        token,
    )
    assert response.status_code == 502
    assert b'private path' not in response.data
    assert b'provider details' not in response.data


@pytest.mark.parametrize(
    ('topic', 'difficulty', 'question_count'),
    [
        (' ', 'easy', 1),
        ('biology', 'expert', 1),
        ('biology', 'easy', 0),
        ('biology', 'easy', 31),
        ('biology', 'easy', True),
    ],
)
def test_generation_rejects_invalid_inputs(
    teacher_rag_app,
    topic,
    difficulty,
    question_count,
):
    _add_document(teacher_rag_app, indexed=True)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _generate_url(teacher_rag_app),
        token,
        {
            'topic': topic,
            'difficulty': difficulty,
            'question_count': question_count,
        },
    )

    assert response.status_code == 400
    assert not teacher_rag_app['service_calls']['generate']


@pytest.mark.parametrize(
    ('has_document', 'indexed'),
    [(False, False), (True, False), (True, True)],
)
def test_generation_requires_completed_and_indexed_source(
    teacher_rag_app,
    has_document,
    indexed,
):
    if has_document:
        _add_document(teacher_rag_app, indexed=indexed)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _generate_url(teacher_rag_app),
        token,
        {'topic': 'biology', 'difficulty': 'easy', 'question_count': 1},
    )

    if indexed:
        assert response.status_code == 200
    else:
        assert response.status_code == 409
        assert not teacher_rag_app['service_calls']['generate']


@pytest.mark.parametrize('question_count', [1, 5, 10, 17, 30])
def test_generation_route_persists_exact_supported_question_count(
    teacher_rag_app,
    question_count,
):
    _add_document(teacher_rag_app, indexed=True)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _generate_url(teacher_rag_app),
        token,
        {
            'topic': 'biology',
            'difficulty': 'easy',
            'question_count': question_count,
        },
    )

    assert response.status_code == 200
    assert len(response.get_json()['drafts']) == question_count
    assert teacher_rag_app['service_calls']['generate'][-1][-1] == question_count
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == question_count


def test_generation_persists_private_drafts_without_saving_questions(
    teacher_rag_app,
):
    _add_document(teacher_rag_app, indexed=True)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _generate_url(teacher_rag_app),
        token,
        {'topic': 'biology', 'difficulty': 'medium', 'question_count': 2},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert len(body['drafts']) == 2
    assert teacher_rag_app['service_calls']['generate'] == [
        (teacher_rag_app['quiz_id'], 'biology', 'medium', 2)
    ]
    with db_module.get_db() as conn:
        drafts = conn.execute(
            'SELECT draft_json FROM rag_question_drafts WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchall()
        assert len(drafts) == 2
        assert all(
            SOURCE_CHUNKS[0]['text'] not in row['draft_json']
            for row in drafts
        )
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT is_published FROM quizzes WHERE id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == 0


def test_generation_failure_is_safe_and_does_not_save_drafts(
    teacher_rag_app,
    monkeypatch,
):
    _add_document(teacher_rag_app, indexed=True)
    token = _csrf_token(teacher_rag_app)

    def fail_generation(*_args):
        raise app_module.rag_generation_service.RAGGenerationError(
            'provider detail and secret key'
        )

    monkeypatch.setattr(
        app_module.rag_generation_service,
        'generate_questions',
        fail_generation,
    )
    response = _post(
        teacher_rag_app,
        _generate_url(teacher_rag_app),
        token,
        {'topic': 'biology', 'difficulty': 'easy', 'question_count': 1},
    )

    assert response.status_code == 422
    assert 'provider detail' not in response.get_json()['error']
    assert 'secret key' not in response.get_json()['error']
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts'
        ).fetchone()[0] == 0


def test_draft_edits_persist_and_remove_is_scoped(teacher_rag_app):
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)
    update_url = '/classroom/{}/quiz/{}/rag/drafts/{}/update'.format(
        teacher_rag_app['classroom_id'],
        teacher_rag_app['quiz_id'],
        draft_id,
    )
    updated = _post(
        teacher_rag_app,
        update_url,
        token,
        {
            'question': 'Edited question?',
            'options': ['one', 'two', 'three', 'four'],
            'correct_option_index': 2,
            'explanation': 'Edited explanation.',
        },
    )
    assert updated.status_code == 200
    page = teacher_rag_app['client'].get(_edit_url(teacher_rag_app))
    assert b'Edited question?' in page.data

    delete_url = '/classroom/{}/quiz/{}/rag/drafts/{}/delete'.format(
        teacher_rag_app['classroom_id'],
        teacher_rag_app['quiz_id'],
        draft_id,
    )
    removed = _post(teacher_rag_app, delete_url, token)
    assert removed.status_code == 200
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 0


@pytest.mark.parametrize(
    'changes',
    [
        {'question': ' ', 'options': ['A', 'B', 'C', 'D'], 'correct_option_index': 0,
         'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'A', 'C', 'D'], 'correct_option_index': 0,
         'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C'], 'correct_option_index': 0,
         'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C', 'D'], 'correct_option_index': True,
         'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C', 'D'], 'correct_option_index': 4,
         'explanation': 'Valid.'},
    ],
)
def test_draft_update_revalidates_edited_fields(teacher_rag_app, changes):
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)
    response = _post(
        teacher_rag_app,
        '/classroom/{}/quiz/{}/rag/drafts/{}/update'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
            draft_id,
        ),
        token,
        changes,
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    'changes',
    [
        {'question': 'Q?', 'options': ['A', 'A', 'C', 'D'],
         'correct_option_index': 0, 'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C'],
         'correct_option_index': 0, 'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C', 'D'],
         'correct_option_index': True, 'explanation': 'Valid.'},
        {'question': 'Q?', 'options': ['A', 'B', 'C', 'D'],
         'correct_option_index': 4, 'explanation': 'Valid.'},
    ],
)
def test_save_route_revalidates_reviewed_questions(teacher_rag_app, changes):
    _add_document(teacher_rag_app, indexed=True)
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _save_url(teacher_rag_app),
        token,
        {'selected_drafts': [_draft_payload(draft_id, **changes)]},
    )

    assert response.status_code == 400
    assert not teacher_rag_app['service_calls']['validate']
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == 0


def test_only_selected_questions_are_revalidated_and_saved(teacher_rag_app):
    _add_document(teacher_rag_app, indexed=True)
    selected_id = _add_draft(teacher_rag_app)
    unselected_id = _add_draft(teacher_rag_app, topic='plants', question=GENERATED_QUESTIONS[1])
    token = _csrf_token(teacher_rag_app)
    with db_module.get_db() as conn:
        conn.execute(
            "UPDATE quizzes SET timing_mode = 'per_question' WHERE id = ?",
            (teacher_rag_app['quiz_id'],),
        )

    response = _post(
        teacher_rag_app,
        _save_url(teacher_rag_app),
        token,
        {
            'selected_drafts': [
                _draft_payload(
                    selected_id,
                    question='Teacher reviewed question?',
                    options=['first', 'second', 'third', 'fourth'],
                    correct_option_index=2,
                )
            ],
            'time_limit_seconds': 30,
        },
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body['saved_count'] == 1
    assert len(body['question_ids']) == 1
    assert teacher_rag_app['service_calls']['retrieve'] == [
        (teacher_rag_app['quiz_id'], 'biology', 1)
    ]
    assert teacher_rag_app['service_calls']['validate'][0][0][0]['question'] == (
        'Teacher reviewed question?'
    )
    with db_module.get_db() as conn:
        question = conn.execute(
            'SELECT question_text, topic, time_limit_seconds FROM questions WHERE id = ?',
            (body['question_ids'][0],),
        ).fetchone()
        options = conn.execute(
            'SELECT option_text, is_correct, order_index FROM options WHERE question_id = ? ORDER BY order_index',
            (body['question_ids'][0],),
        ).fetchall()
        remaining_drafts = {
            row['id']
            for row in conn.execute(
                'SELECT id FROM rag_question_drafts'
            ).fetchall()
        }
    assert tuple(question) == ('Teacher reviewed question?', 'biology', 30)
    assert [row['is_correct'] for row in options] == [0, 0, 1, 0]
    assert [row['order_index'] for row in options] == [0, 1, 2, 3]
    assert remaining_drafts == {unselected_id}


@pytest.mark.parametrize(
    'time_limit',
    [0, -1, True, 'not-a-number'],
)
def test_save_rejects_invalid_time_limits(teacher_rag_app, time_limit):
    _add_document(teacher_rag_app, indexed=True)
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)

    response = _post(
        teacher_rag_app,
        _save_url(teacher_rag_app),
        token,
        {
            'selected_drafts': [_draft_payload(draft_id)],
            'time_limit_seconds': time_limit,
        },
    )

    assert response.status_code == 400
    assert not teacher_rag_app['service_calls']['validate']


def test_failed_option_insert_rolls_back_question_and_keeps_draft(teacher_rag_app):
    _add_document(teacher_rag_app, indexed=True)
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)
    with db_module.get_db() as conn:
        conn.execute('''
            CREATE TRIGGER reject_test_option
            BEFORE INSERT ON options
            WHEN NEW.option_text = 'FAIL'
            BEGIN
                SELECT RAISE(ABORT, 'simulated option failure');
            END
        ''')

    response = _post(
        teacher_rag_app,
        _save_url(teacher_rag_app),
        token,
        {
            'selected_drafts': [
                _draft_payload(
                    draft_id,
                    options=['one', 'FAIL', 'three', 'four'],
                )
            ]
        },
    )

    assert response.status_code == 500
    assert 'simulated option failure' not in response.get_data(as_text=True)
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 1


def test_repeated_save_does_not_duplicate_question(teacher_rag_app):
    _add_document(teacher_rag_app, indexed=True)
    draft_id = _add_draft(teacher_rag_app)
    token = _csrf_token(teacher_rag_app)
    payload = {'selected_drafts': [_draft_payload(draft_id)]}

    first = _post(teacher_rag_app, _save_url(teacher_rag_app), token, payload)
    second = _post(teacher_rag_app, _save_url(teacher_rag_app), token, payload)

    assert first.status_code == 200
    assert second.status_code == 404
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (teacher_rag_app['quiz_id'],),
        ).fetchone()[0] == 1


@pytest.mark.parametrize(
    'path',
    [
        'rag/index',
        'rag/generate',
        'rag/drafts/1/update',
        'rag/drafts/1/delete',
        'rag/questions/save',
    ],
)
def test_ai_post_routes_require_csrf(teacher_rag_app, path):
    response = teacher_rag_app['client'].post(
        '/classroom/{}/quiz/{}/{}'.format(
            teacher_rag_app['classroom_id'],
            teacher_rag_app['quiz_id'],
            path,
        ),
        json={},
    )
    assert response.status_code == 400
