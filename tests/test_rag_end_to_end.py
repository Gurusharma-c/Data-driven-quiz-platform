import hashlib
import json
import re
from io import BytesIO
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app as app_module
import db as db_module
import rag_generation_service
import rag_retrieval_service
import rag_validation_service


SOURCE_TEXT = (
    'Chlorophyll absorbs light energy during photosynthesis. '
    'Photosynthesis converts light energy into chemical energy.'
)
GENERATED_QUESTIONS = [
    {
        'question': 'What does chlorophyll absorb?',
        'options': ['Light energy', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source says chlorophyll absorbs light energy.',
        'source_references': [{'chunk_index': 0, 'page_number': None}],
    },
    {
        'question': 'What does photosynthesis convert light energy into?',
        'options': [
            'Chemical energy',
            'Sound energy',
            'Thermal energy',
            'Mechanical energy',
        ],
        'correct_option_index': 0,
        'explanation': (
            'The source says photosynthesis converts light energy into '
            'chemical energy.'
        ),
        'source_references': [{'chunk_index': 0, 'page_number': None}],
    },
]


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.upsert_error = None

    def upsert(self, ids, embeddings, documents, metadatas):
        if self.upsert_error:
            raise self.upsert_error
        for vector_id, embedding, document, metadata in zip(
            ids, embeddings, documents, metadatas
        ):
            self.records[vector_id] = {
                'embedding': list(embedding),
                'document': document,
                'metadata': dict(metadata),
            }

    def get(self, where=None, include=None):
        matches = self._matching_records(where)
        return {
            'ids': [vector_id for vector_id, _ in matches],
            'metadatas': [record['metadata'] for _, record in matches],
        }

    def delete(self, ids):
        for vector_id in ids:
            self.records.pop(vector_id, None)

    def query(self, query_embeddings, n_results, where, include):
        matches = self._matching_records(where)[:n_results]
        return {
            'ids': [[vector_id for vector_id, _ in matches]],
            'documents': [[record['document'] for _, record in matches]],
            'metadatas': [[record['metadata'] for _, record in matches]],
            'distances': [[0.0 for _ in matches]],
        }

    def _matching_records(self, where):
        def matches_filter(metadata, condition):
            if '$and' in condition:
                return all(
                    matches_filter(metadata, item)
                    for item in condition['$and']
                )
            return all(
                metadata.get(key) == value.get('$eq')
                for key, value in condition.items()
            )

        return [
            (vector_id, record)
            for vector_id, record in self.records.items()
            if not where or matches_filter(record['metadata'], where)
        ]


class FakeGeminiModels:
    def __init__(self):
        self.embed_calls = []
        self.generation_calls = []
        self.validation_inputs = []
        self.embedding_error = None
        self.generation_error = None
        self.reject_validation = False
        self.generation_payload = {'questions': GENERATED_QUESTIONS}

    def embed_content(self, model, contents, config):
        self.embed_calls.append({
            'model': model,
            'contents': list(contents),
            'task_type': config.task_type,
        })
        if self.embedding_error:
            raise self.embedding_error
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[
                    float(len(text) + 1),
                    float(sum(map(ord, text)) % 101 + 1),
                    1.0,
                ])
                for text in contents
            ]
        )

    def generate_content(self, model, contents, config):
        if config.system_instruction == rag_validation_service.VALIDATION_INSTRUCTIONS:
            data = json.loads(contents)
            self.validation_inputs.append(data)
            assessments = []
            for index, _question in enumerate(data['questions']):
                assessment = {
                    'question_index': index,
                    'answerable_from_sources': True,
                    'correct_answer_supported': True,
                    'explanation_supported': True,
                    'has_unsupported_claims': False,
                    'has_ambiguous_options': False,
                    'duplicates_another_question': False,
                }
                if self.reject_validation:
                    assessment['correct_answer_supported'] = False
                assessments.append(assessment)
            return SimpleNamespace(text=json.dumps({'assessments': assessments}))

        self.generation_calls.append({
            'model': model,
            'contents': contents,
            'config': config,
        })
        if self.generation_error:
            raise self.generation_error
        return SimpleNamespace(text=json.dumps(self.generation_payload))


@pytest.fixture
def rag_e2e(tmp_path, monkeypatch):
    database_path = tmp_path / 'rag-e2e.db'
    storage_path = tmp_path / 'private-rag'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setattr(app_module, 'RAG_STORAGE_DIR', str(storage_path))
    monkeypatch.setattr(rag_retrieval_service, 'RAG_STORAGE_DIR', str(storage_path))
    for module in (app_module, rag_retrieval_service):
        monkeypatch.setattr(module, 'RAG_MAX_UPLOAD_BYTES', 1024 * 1024)
        monkeypatch.setattr(module, 'RAG_CHUNK_SIZE', 1024)
        monkeypatch.setattr(module, 'RAG_CHUNK_OVERLAP', 100)
    monkeypatch.setitem(app_module.app.config, 'TESTING', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_ENABLED', True)
    monkeypatch.setitem(app_module.app.config, 'WTF_CSRF_TIME_LIMIT', None)
    monkeypatch.setitem(
        app_module.app.config,
        'MAX_CONTENT_LENGTH',
        1024 * 1024 + 64 * 1024,
    )
    for module in (
        rag_retrieval_service,
        rag_generation_service,
        rag_validation_service,
    ):
        monkeypatch.setattr(module, 'GEMINI_API_KEY', 'test-api-key')
    monkeypatch.setattr(
        rag_retrieval_service,
        'RAG_EMBEDDING_MODEL',
        'test-embedding-model',
    )
    monkeypatch.setattr(
        rag_generation_service,
        'RAG_GENERATION_MODEL',
        'test-generation-model',
    )
    monkeypatch.setattr(
        rag_validation_service,
        'RAG_GENERATION_MODEL',
        'test-generation-model',
    )

    db_module.init_db()
    with db_module.get_db() as conn:
        host_id = conn.execute(
            "INSERT INTO users (username, email, password_hash) "
            "VALUES ('host', 'host@example.test', 'x')"
        ).lastrowid
        student_id = conn.execute(
            "INSERT INTO users (username, email, password_hash) "
            "VALUES ('student', 'student@example.test', 'x')"
        ).lastrowid
        other_host_id = conn.execute(
            "INSERT INTO users (username, email, password_hash) "
            "VALUES ('other-host', 'other@example.test', 'x')"
        ).lastrowid
        classroom_id = conn.execute(
            "INSERT INTO classrooms (name, code, host_id) "
            "VALUES ('Room', 'E2E123', ?)",
            (host_id,),
        ).lastrowid
        other_classroom_id = conn.execute(
            "INSERT INTO classrooms (name, code, host_id) "
            "VALUES ('Other room', 'E2E456', ?)",
            (other_host_id,),
        ).lastrowid
        conn.execute(
            'INSERT INTO classroom_members (classroom_id, user_id) VALUES (?, ?)',
            (classroom_id, student_id),
        )
        quiz_id = conn.execute(
            '''
            INSERT INTO quizzes
                (classroom_id, title, timing_mode, is_published)
            VALUES (?, 'RAG quiz', 'per_question', 0)
            ''',
            (classroom_id,),
        ).lastrowid
        other_quiz_id = conn.execute(
            '''
            INSERT INTO quizzes (classroom_id, title, timing_mode)
            VALUES (?, 'Other quiz', 'overall')
            ''',
            (other_classroom_id,),
        ).lastrowid

    models = FakeGeminiModels()
    gemini_client = SimpleNamespace(models=models)
    monkeypatch.setattr(
        rag_retrieval_service.genai,
        'Client',
        lambda api_key: gemini_client,
    )
    collection = FakeCollection()
    chroma_paths = []

    class FakePersistentClient:
        def __init__(self, path, settings):
            chroma_paths.append(path)

        def get_or_create_collection(self, name, metadata):
            assert name == rag_retrieval_service.COLLECTION_NAME
            assert metadata == {'hnsw:space': 'cosine'}
            return collection

    monkeypatch.setattr(
        rag_retrieval_service.chromadb,
        'PersistentClient',
        FakePersistentClient,
    )

    email_calls = []
    monkeypatch.setattr(
        app_module,
        'on_quiz_published',
        lambda app, quiz, classroom: email_calls.append(
            ('published', quiz, classroom)
        ),
    )
    monkeypatch.setattr(
        app_module,
        'on_quiz_submitted',
        lambda app, quiz, classroom: email_calls.append(
            ('submitted', quiz, classroom)
        ),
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
        'other_classroom_id': other_classroom_id,
        'quiz_id': quiz_id,
        'other_quiz_id': other_quiz_id,
        'storage_path': storage_path,
        'models': models,
        'collection': collection,
        'chroma_paths': chroma_paths,
        'email_calls': email_calls,
    }


def _quiz_url(environment, suffix=''):
    return '/classroom/{}/quiz/{}{}'.format(
        environment['classroom_id'],
        environment['quiz_id'],
        suffix,
    )


def _csrf_token(client, environment):
    response = client.get(_quiz_url(environment, '/edit'))
    assert response.status_code == 200
    match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', response.data)
    assert match
    return match.group(1).decode()


def _upload(client, environment, filename, content):
    token = _csrf_token(client, environment)
    return client.post(
        _quiz_url(environment, '/document'),
        data={
            'document': (BytesIO(content), filename),
            'csrf_token': token,
        },
        content_type='multipart/form-data',
    )


def _post_json(client, path, token, payload=None):
    return client.post(
        path,
        json=payload if payload is not None else {},
        headers={'X-CSRFToken': token},
    )


def _upload_and_index(environment, content=SOURCE_TEXT.encode('utf-8')):
    client = environment['client']
    upload = _upload(client, environment, 'notes.txt', content)
    assert upload.status_code == 302
    token = _csrf_token(client, environment)
    indexed = _post_json(
        client,
        _quiz_url(environment, '/rag/index'),
        token,
    )
    assert indexed.status_code == 200, indexed.get_data(as_text=True)
    return token


def _generate_two_drafts(environment, token):
    response = _post_json(
        environment['client'],
        _quiz_url(environment, '/rag/generate'),
        token,
        {
            'topic': 'photosynthesis',
            'difficulty': 'medium',
            'question_count': 2,
        },
    )
    return response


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
        stream = DecodedStreamObject()
        stream.set_data(
            ('BT /F1 12 Tf 72 720 Td ({}) Tj ET'.format(text)).encode('ascii')
        )
        page[NameObject('/Contents')] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_complete_txt_rag_workflow_through_student_submission(rag_e2e):
    client = rag_e2e['client']
    token = _upload_and_index(rag_e2e)

    with db_module.get_db() as conn:
        document = conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()
        chunks = conn.execute(
            '''
            SELECT chunk_index, source_page_number, chroma_vector_id
            FROM rag_chunks WHERE document_id = ? ORDER BY chunk_index
            ''',
            (document['id'],),
        ).fetchall()
    assert document['processing_status'] == 'completed'
    assert document['file_type'] == 'txt'
    assert document['checksum_sha256'] == hashlib.sha256(SOURCE_TEXT.encode()).hexdigest()
    assert (rag_e2e['storage_path'] / document['stored_path']).read_bytes() == (
        SOURCE_TEXT.encode()
    )
    assert len(chunks) == 1
    assert chunks[0]['chunk_index'] == 0
    assert chunks[0]['source_page_number'] is None
    assert chunks[0]['chroma_vector_id']
    assert rag_e2e['chroma_paths'] == [
        str(rag_e2e['storage_path'] / 'chroma')
    ]

    retrieved = rag_retrieval_service.retrieve_relevant_chunks(
        rag_e2e['quiz_id'],
        'photosynthesis',
        2,
    )
    assert retrieved == [{
        'text': SOURCE_TEXT,
        'quiz_id': rag_e2e['quiz_id'],
        'document_id': document['id'],
        'chunk_index': 0,
        'page_number': None,
        'distance': 0.0,
    }]

    generated = _generate_two_drafts(rag_e2e, token)
    assert generated.status_code == 200, generated.get_data(as_text=True)
    drafts = generated.get_json()['drafts']
    assert len(drafts) == 2
    assert rag_e2e['models'].generation_calls
    assert rag_e2e['models'].validation_inputs[-1]['source_chunks'][0]['text'] == (
        SOURCE_TEXT
    )
    assert rag_e2e['models'].validation_inputs[-1]['questions'][0]['question'] == (
        GENERATED_QUESTIONS[0]['question']
    )
    page = client.get(_quiz_url(rag_e2e, '/edit'))
    assert page.status_code == 200
    assert GENERATED_QUESTIONS[0]['question'].encode() in page.data
    assert GENERATED_QUESTIONS[1]['question'].encode() in page.data

    edited = {
        'question': 'Which pigment absorbs light energy during photosynthesis?',
        'options': ['Chlorophyll', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source says chlorophyll absorbs light energy.',
    }
    update = _post_json(
        client,
        _quiz_url(
            rag_e2e,
            '/rag/drafts/{}/update'.format(drafts[0]['id']),
        ),
        token,
        edited,
    )
    assert update.status_code == 200

    saved = _post_json(
        client,
        _quiz_url(rag_e2e, '/rag/questions/save'),
        token,
        {
            'selected_drafts': [{
                'draft_id': drafts[0]['id'],
                **edited,
            }],
            'time_limit_seconds': 30,
        },
    )
    assert saved.status_code == 200, saved.get_data(as_text=True)
    saved_body = saved.get_json()
    assert saved_body['saved_count'] == 1
    assert len(saved_body['question_ids']) == 1
    with db_module.get_db() as conn:
        saved_question = conn.execute(
            '''
            SELECT question_text, topic, time_limit_seconds
            FROM questions WHERE id = ?
            ''',
            (saved_body['question_ids'][0],),
        ).fetchone()
        options = conn.execute(
            '''
            SELECT option_text, is_correct
            FROM options WHERE question_id = ? ORDER BY order_index
            ''',
            (saved_body['question_ids'][0],),
        ).fetchall()
        remaining_drafts = conn.execute(
            'SELECT id FROM rag_question_drafts WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchall()
    assert tuple(saved_question) == (
        edited['question'],
        'photosynthesis',
        30,
    )
    assert [row['is_correct'] for row in options] == [1, 0, 0, 0]
    assert len(remaining_drafts) == 1
    assert remaining_drafts[0]['id'] == drafts[1]['id']

    published = client.post(
        _quiz_url(rag_e2e, '/publish'),
        data={'csrf_token': token},
    )
    assert published.status_code == 302
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT is_published FROM quizzes WHERE id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 1
    assert rag_e2e['email_calls'] == [
        ('published', rag_e2e['quiz_id'], rag_e2e['classroom_id'])
    ]

    with client.session_transaction() as session:
        session['user_id'] = rag_e2e['student_id']
    student_page = client.get(_quiz_url(rag_e2e))
    assert student_page.status_code == 200
    assert edited['question'].encode() in student_page.data
    assert GENERATED_QUESTIONS[1]['question'].encode() not in student_page.data
    token_match = re.search(
        rb'<meta name="csrf-token" content="([^"]+)"',
        student_page.data,
    )
    attempt_match = re.search(
        rb'name="attempt_id" value="(\d+)"',
        student_page.data,
    )
    assert token_match and attempt_match
    student_token = token_match.group(1).decode()
    attempt_id = int(attempt_match.group(1))
    with db_module.get_db() as conn:
        correct_option_id = conn.execute(
            'SELECT id FROM options WHERE question_id = ? AND is_correct = 1',
            (saved_body['question_ids'][0],),
        ).fetchone()[0]

    answer_url = _quiz_url(
        rag_e2e,
        '/attempt/{}/question/{}/answer'.format(
            attempt_id,
            saved_body['question_ids'][0],
        ),
    )
    answered = _post_json(
        client,
        answer_url,
        student_token,
        {'option_id': correct_option_id},
    )
    assert answered.status_code == 200
    submitted = _post_json(
        client,
        _quiz_url(rag_e2e, '/submit'),
        student_token,
        {'attempt_id': attempt_id, 'answers': {}},
    )
    assert submitted.status_code == 200
    assert submitted.get_json()['score'] == 1
    with db_module.get_db() as conn:
        attempt = conn.execute(
            'SELECT score, total_questions FROM quiz_attempts WHERE id = ?',
            (attempt_id,),
        ).fetchone()
    assert tuple(attempt) == (1, 1)
    assert rag_e2e['email_calls'][-1] == (
        'submitted',
        rag_e2e['quiz_id'],
        rag_e2e['classroom_id'],
    )

    private_edit = client.get(_quiz_url(rag_e2e, '/edit'))
    private_draft_update = _post_json(
        client,
        _quiz_url(
            rag_e2e,
            '/rag/drafts/{}/update'.format(drafts[1]['id']),
        ),
        student_token,
        {
            'question': 'Student must not edit this.',
            'options': ['One', 'Two', 'Three', 'Four'],
            'correct_option_index': 0,
            'explanation': 'Not authorized.',
        },
    )
    private_draft_delete = _post_json(
        client,
        _quiz_url(
            rag_e2e,
            '/rag/drafts/{}/delete'.format(drafts[1]['id']),
        ),
        student_token,
    )
    assert private_edit.status_code == 302
    assert private_draft_update.status_code == 302
    assert private_draft_delete.status_code == 302
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (drafts[1]['id'],),
        ).fetchone()[0] == 1


def test_pdf_upload_persists_extracted_page_metadata(rag_e2e):
    payload = _make_pdf(['First page lesson.', 'Second page lesson.'])
    response = _upload(
        rag_e2e['client'],
        rag_e2e,
        'course.pdf',
        payload,
    )
    assert response.status_code == 302

    with db_module.get_db() as conn:
        document = conn.execute(
            'SELECT * FROM rag_documents WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()
        chunks = conn.execute(
            '''
            SELECT chunk_index, source_page_number, chroma_vector_id
            FROM rag_chunks WHERE document_id = ? ORDER BY chunk_index
            ''',
            (document['id'],),
        ).fetchall()
        columns = {
            row['name'] for row in conn.execute('PRAGMA table_info(rag_chunks)')
        }

    assert document['file_type'] == 'pdf'
    assert document['processing_status'] == 'completed'
    assert document['file_size_bytes'] == len(payload)
    assert document['checksum_sha256'] == hashlib.sha256(payload).hexdigest()
    assert document['chunk_count'] == 2
    assert [row['chunk_index'] for row in chunks] == [0, 1]
    assert [row['source_page_number'] for row in chunks] == [1, 2]
    assert all(row['chroma_vector_id'] is None for row in chunks)
    assert 'text' not in columns
    assert (rag_e2e['storage_path'] / document['stored_path']).read_bytes() == payload


def test_generation_without_source_document_is_rejected(rag_e2e):
    token = _csrf_token(rag_e2e['client'], rag_e2e)

    response = _generate_two_drafts(rag_e2e, token)

    assert response.status_code == 409
    assert response.get_json()['error'] == (
        'A completed source document is required.'
    )
    assert not rag_e2e['models'].generation_calls
    assert not rag_e2e['models'].validation_inputs
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_documents WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0


def test_failed_indexing_keeps_generation_unavailable(rag_e2e):
    upload = _upload(
        rag_e2e['client'],
        rag_e2e,
        'notes.txt',
        SOURCE_TEXT.encode('utf-8'),
    )
    assert upload.status_code == 302
    rag_e2e['models'].embedding_error = RuntimeError('private embedding failure')
    token = _csrf_token(rag_e2e['client'], rag_e2e)

    failed_index = _post_json(
        rag_e2e['client'],
        _quiz_url(rag_e2e, '/rag/index'),
        token,
    )
    assert failed_index.status_code == 502
    assert 'private embedding failure' not in failed_index.get_data(as_text=True)
    generation = _generate_two_drafts(rag_e2e, token)
    assert generation.status_code == 409
    assert not rag_e2e['models'].generation_calls
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts'
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE chroma_vector_id IS NOT NULL'
        ).fetchone()[0] == 0


def test_gemini_generation_failure_returns_safe_error_without_saving(rag_e2e):
    token = _upload_and_index(rag_e2e)
    rag_e2e['models'].generation_error = RuntimeError(
        'private provider response and API key'
    )

    response = _generate_two_drafts(rag_e2e, token)

    assert response.status_code == 422
    assert 'private provider response' not in response.get_data(as_text=True)
    assert 'API key' not in response.get_data(as_text=True)
    assert len(rag_e2e['models'].generation_calls) == 1
    assert not rag_e2e['models'].validation_inputs
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0


def test_invalid_generated_questions_are_not_persisted(rag_e2e):
    token = _upload_and_index(rag_e2e)
    invalid = [dict(question) for question in GENERATED_QUESTIONS]
    invalid[0]['options'] = ['duplicate', 'duplicate', 'Salt', 'Water vapor']
    rag_e2e['models'].generation_payload = {'questions': invalid}

    response = _generate_two_drafts(rag_e2e, token)

    assert response.status_code == 422
    assert not rag_e2e['models'].validation_inputs
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts'
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0


def test_grounding_validation_failure_does_not_persist_drafts(rag_e2e):
    token = _upload_and_index(rag_e2e)
    rag_e2e['models'].reject_validation = True

    response = _generate_two_drafts(rag_e2e, token)

    assert response.status_code == 422
    assert len(rag_e2e['models'].generation_calls) == 1
    assert len(rag_e2e['models'].validation_inputs) == 1
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts'
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0


def test_later_question_insert_failure_rolls_back_all_selected_saves(rag_e2e):
    token = _upload_and_index(rag_e2e)
    generated = _generate_two_drafts(rag_e2e, token)
    assert generated.status_code == 200
    drafts = generated.get_json()['drafts']
    with db_module.get_db() as conn:
        conn.execute('''
            CREATE TRIGGER reject_later_rag_option
            BEFORE INSERT ON options
            WHEN NEW.option_text = 'FAIL LATER INSERT'
            BEGIN
                SELECT RAISE(ABORT, 'simulated later option failure');
            END
        ''')

    first_question = {
        'question': 'What does chlorophyll absorb?',
        'options': ['Light energy', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source says chlorophyll absorbs light energy.',
    }
    second_question = {
        'question': 'What does photosynthesis convert light energy into?',
        'options': [
            'Chemical energy',
            'FAIL LATER INSERT',
            'Thermal energy',
            'Mechanical energy',
        ],
        'correct_option_index': 0,
        'explanation': (
            'The source says photosynthesis converts light energy into '
            'chemical energy.'
        ),
    }
    response = _post_json(
        rag_e2e['client'],
        _quiz_url(rag_e2e, '/rag/questions/save'),
        token,
        {
            'selected_drafts': [
                {'draft_id': drafts[0]['id'], **first_question},
                {'draft_id': drafts[1]['id'], **second_question},
            ],
        },
    )

    assert response.status_code == 500
    assert 'simulated later option failure' not in response.get_data(as_text=True)
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            '''
            SELECT COUNT(*) FROM options
            WHERE question_id IN (
                SELECT id FROM questions WHERE quiz_id = ?
            )
            ''',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 2


def test_other_classroom_host_cannot_generate_or_save_questions(rag_e2e):
    token = _upload_and_index(rag_e2e)
    generated = _generate_two_drafts(rag_e2e, token)
    assert generated.status_code == 200
    draft_id = generated.get_json()['drafts'][0]['id']
    before_calls = len(rag_e2e['models'].generation_calls)
    with rag_e2e['client'].session_transaction() as session:
        session['user_id'] = rag_e2e['other_host_id']

    generation = _post_json(
        rag_e2e['client'],
        _quiz_url(rag_e2e, '/rag/generate'),
        token,
        {
            'topic': 'photosynthesis',
            'difficulty': 'easy',
            'question_count': 1,
        },
    )
    save = _post_json(
        rag_e2e['client'],
        _quiz_url(rag_e2e, '/rag/questions/save'),
        token,
        {
            'selected_drafts': [{
                'draft_id': draft_id,
                'question': GENERATED_QUESTIONS[0]['question'],
                'options': GENERATED_QUESTIONS[0]['options'],
                'correct_option_index': 0,
                'explanation': GENERATED_QUESTIONS[0]['explanation'],
            }],
        },
    )

    assert generation.status_code == 302
    assert save.status_code == 302
    assert len(rag_e2e['models'].generation_calls) == before_calls
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM questions WHERE quiz_id = ?',
            (rag_e2e['quiz_id'],),
        ).fetchone()[0] == 0
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_question_drafts WHERE id = ?',
            (draft_id,),
        ).fetchone()[0] == 1
