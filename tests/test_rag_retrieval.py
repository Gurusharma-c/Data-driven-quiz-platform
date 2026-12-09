import hashlib
import threading
import uuid
from io import BytesIO
from types import SimpleNamespace

import chromadb
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app as app_module
import db as db_module
import rag_retrieval_service as rag_service
from rag_ingestion_service import process_document


class FakeModels:
    def __init__(self):
        self.calls = []
        self.error = None
        self.revision = 1

    def embed_content(self, model, contents, config):
        self.calls.append({
            'model': model,
            'contents': list(contents),
            'task_type': config.task_type,
        })
        if self.error:
            raise self.error
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[
                    float(len(text)),
                    float(sum(ord(character) for character in text) % 97),
                    float(self.revision),
                ])
                for text in contents
            ]
        )


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.upsert_calls = []
        self.upsert_attempts = 0
        self.fail_on_upsert_number = None
        self.query_calls = []
        self.upsert_error = None
        self.query_error = None

    def upsert(self, ids, embeddings, documents, metadatas):
        self.upsert_attempts += 1
        if self.upsert_error:
            raise self.upsert_error
        if self.upsert_attempts == self.fail_on_upsert_number:
            raise RuntimeError('injected later batch failure')
        self.upsert_calls.append(list(ids))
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
        if self.query_error:
            raise self.query_error
        self.query_calls.append(where)
        query_vector = query_embeddings[0]
        matches = self._matching_records(where)
        matches.sort(
            key=lambda item: (
                sum(
                    (left - right) ** 2
                    for left, right in zip(query_vector, item[1]['embedding'])
                ),
                item[0],
            )
        )
        matches = matches[:n_results]
        return {
            'ids': [[vector_id for vector_id, _ in matches]],
            'documents': [[record['document'] for _, record in matches]],
            'metadatas': [[record['metadata'] for _, record in matches]],
            'distances': [[
                sum(
                    (left - right) ** 2
                    for left, right in zip(query_vector, record['embedding'])
                )
                for _, record in matches
            ]],
        }

    def _matching_records(self, where):
        def matches_filter(metadata, condition):
            if '$and' in condition:
                return all(matches_filter(metadata, item) for item in condition['$and'])
            return all(metadata.get(key) == value.get('$eq') for key, value in condition.items())

        return [
            (vector_id, record)
            for vector_id, record in self.records.items()
            if not where or matches_filter(record['metadata'], where)
        ]


@pytest.fixture
def rag_environment(tmp_path, monkeypatch):
    database_path = tmp_path / 'rag-retrieval.db'
    storage_path = tmp_path / 'private-rag'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setattr(rag_service, 'RAG_STORAGE_DIR', str(storage_path))
    monkeypatch.setattr(rag_service, 'RAG_MAX_UPLOAD_BYTES', 1024 * 1024)
    monkeypatch.setattr(rag_service, 'RAG_CHUNK_SIZE', 32)
    monkeypatch.setattr(rag_service, 'RAG_CHUNK_OVERLAP', 4)
    monkeypatch.setattr(rag_service, 'RAG_EMBEDDING_MODEL', 'test-embedding-model')
    monkeypatch.setattr(rag_service, 'GEMINI_API_KEY', 'test-api-key')
    db_module.init_db()

    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES ('host', 'host@example.test', 'x')"
        )
        host_id = cur.lastrowid
        cur.execute(
            "INSERT INTO classrooms (name, code, host_id) VALUES ('Room', 'RAG123', ?)",
            (host_id,),
        )
        classroom_id = cur.lastrowid
        quiz_ids = []
        for title in ('First quiz', 'Second quiz'):
            cur.execute(
                'INSERT INTO quizzes (classroom_id, title, timing_mode) VALUES (?, ?, ?)',
                (classroom_id, title, 'overall'),
            )
            quiz_ids.append(cur.lastrowid)

    models = FakeModels()
    gemini_client = SimpleNamespace(models=models)
    client_api_keys = []

    def fake_gemini_client(api_key):
        client_api_keys.append(api_key)
        return gemini_client

    monkeypatch.setattr(rag_service.genai, 'Client', fake_gemini_client)
    collection = FakeCollection()
    persistent_paths = []

    class FakePersistentClient:
        def __init__(self, path, settings):
            persistent_paths.append(path)

        def get_or_create_collection(self, name, metadata):
            assert name == rag_service.COLLECTION_NAME
            assert metadata == {'hnsw:space': 'cosine'}
            return collection

    monkeypatch.setattr(
        rag_service.chromadb,
        'PersistentClient',
        FakePersistentClient,
    )
    return {
        'database_path': database_path,
        'storage_path': storage_path,
        'quiz_ids': quiz_ids,
        'models': models,
        'client_api_keys': client_api_keys,
        'collection': collection,
        'persistent_paths': persistent_paths,
    }


def _add_document(environment, quiz_id, text, filename='notes.txt'):
    payload = text if isinstance(text, bytes) else text.encode('utf-8')
    processed = process_document(
        filename,
        payload,
        rag_service.RAG_MAX_UPLOAD_BYTES,
        rag_service.RAG_CHUNK_SIZE,
        rag_service.RAG_CHUNK_OVERLAP,
    )
    environment['storage_path'].mkdir(parents=True, exist_ok=True)
    stored_path = '{}.{}'.format(uuid.uuid4().hex, processed['file_type'])
    (environment['storage_path'] / stored_path).write_bytes(payload)

    with db_module.get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            '''
            INSERT INTO rag_documents
                (quiz_id, uploaded_by_user_id, original_filename, stored_path,
                 file_type, file_size_bytes, checksum_sha256, processing_status,
                 chunk_count)
            VALUES (?, 1, ?, ?, ?, ?, ?, 'completed', ?)
            ''',
            (
                quiz_id,
                filename,
                stored_path,
                processed['file_type'],
                len(payload),
                hashlib.sha256(payload).hexdigest(),
                len(processed['chunks']),
            ),
        )
        document_id = cur.lastrowid
        cur.executemany(
            '''
            INSERT INTO rag_chunks
                (document_id, chunk_index, source_page_number)
            VALUES (?, ?, ?)
            ''',
            [
                (document_id, chunk['chunk_index'], chunk['source_page_number'])
                for chunk in processed['chunks']
            ],
        )
    return document_id, processed['chunks']


def _make_pdf(text):
    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
    }))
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


def test_embedding_generation_uses_configured_gemini_model_and_task(rag_environment):
    vectors = rag_service._generate_embeddings(
        SimpleNamespace(models=rag_environment['models']),
        ['vector text'],
        'RETRIEVAL_QUERY',
    )
    assert len(vectors) == 1
    assert len(vectors[0]) == 3
    assert rag_environment['models'].calls == [{
        'model': 'test-embedding-model',
        'contents': ['vector text'],
        'task_type': 'RETRIEVAL_QUERY',
    }]


def test_successful_indexing_persists_vectors_and_sqlite_ids(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    document_id, chunks = _add_document(
        rag_environment,
        quiz_id,
        'A first lesson has useful semantic content for students.',
    )

    indexed_count = rag_service.index_document(quiz_id)

    assert indexed_count == len(chunks)
    assert len(rag_environment['collection'].records) == len(chunks)
    assert len(rag_environment['persistent_paths']) == 1
    assert rag_environment['client_api_keys'] == ['test-api-key']
    assert rag_environment['persistent_paths'][0] == str(
        rag_environment['storage_path'] / 'chroma'
    )
    expected_ids = [
        'document-{}-chunk-{}'.format(document_id, chunk['chunk_index'])
        for chunk in chunks
    ]
    assert set(rag_environment['collection'].records) == set(expected_ids)
    for chunk in chunks:
        vector_id = 'document-{}-chunk-{}'.format(document_id, chunk['chunk_index'])
        metadata = rag_environment['collection'].records[vector_id]['metadata']
        assert metadata == {
            'quiz_id': quiz_id,
            'document_id': document_id,
            'chunk_index': chunk['chunk_index'],
            'page_number': -1,
        }

    with db_module.get_db() as conn:
        rows = conn.execute(
            'SELECT chunk_index, chroma_vector_id FROM rag_chunks WHERE document_id = ?',
            (document_id,),
        ).fetchall()
    assert [row['chroma_vector_id'] for row in rows] == expected_ids


def test_pdf_page_number_is_saved_as_chroma_metadata(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    document_id, chunks = _add_document(
        rag_environment,
        quiz_id,
        _make_pdf('Page one source material'),
        filename='course.pdf',
    )

    assert rag_service.index_document(quiz_id) == 1
    metadata = rag_environment['collection'].records[
        'document-{}-chunk-0'.format(document_id)
    ]['metadata']

    assert len(chunks) == 1
    assert metadata['page_number'] == 1


def test_reindexing_upserts_deterministic_ids_without_duplicates(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _, chunks = _add_document(
        rag_environment, quiz_id, 'Repeated indexing keeps stored vectors unique.'
    )

    assert rag_service.index_document(quiz_id) == len(chunks)
    first_ids = set(rag_environment['collection'].records)
    assert rag_service.index_document(quiz_id) == len(chunks)

    assert set(rag_environment['collection'].records) == first_ids
    assert len(rag_environment['collection'].upsert_calls) == 2


def test_failed_reindex_after_batch_leaves_index_unavailable(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    document_id, chunks = _add_document(
        rag_environment,
        quiz_id,
        '0123456789abcdef' * 250,
    )
    assert len(chunks) > rag_service.EMBEDDING_BATCH_SIZE
    rag_service.index_document(quiz_id)

    with db_module.get_db() as conn:
        previous_ids = {
            row['chroma_vector_id']
            for row in conn.execute(
                'SELECT chroma_vector_id FROM rag_chunks WHERE document_id = ?',
                (document_id,),
            ).fetchall()
        }
    rag_environment['models'].revision = 2
    rag_environment['collection'].fail_on_upsert_number = (
        rag_environment['collection'].upsert_attempts + 2
    )
    with pytest.raises(rag_service.RAGIndexingError):
        rag_service.index_document(quiz_id)

    assert len(rag_environment['collection'].upsert_calls) == 3
    assert any(
        record['embedding'][-1] == 2
        for record in rag_environment['collection'].records.values()
    )
    assert any(
        record['embedding'][-1] == 1
        for record in rag_environment['collection'].records.values()
    )
    with db_module.get_db() as conn:
        current_ids = {
            row['chroma_vector_id']
            for row in conn.execute(
                'SELECT chroma_vector_id FROM rag_chunks WHERE document_id = ?',
                (document_id,),
            ).fetchall()
        }
    assert current_ids == {None}
    assert previous_ids

    query_count = len(rag_environment['collection'].query_calls)
    with pytest.raises(rag_service.RAGRetrievalError, match='not been fully indexed'):
        rag_service.retrieve_relevant_chunks(quiz_id, 'retrieval', 5)
    assert len(rag_environment['collection'].query_calls) == query_count


def test_concurrent_indexing_cannot_publish_partial_index(rag_environment, monkeypatch):
    quiz_id = rag_environment['quiz_ids'][0]
    document_id, chunks = _add_document(
        rag_environment,
        quiz_id,
        '0123456789abcdef' * 3,
    )
    assert len(chunks) == 2
    monkeypatch.setattr(rag_service, 'EMBEDDING_BATCH_SIZE', 1)

    original_generate = rag_service._generate_embeddings

    def versioned_embeddings(client, texts, task_type):
        vectors = original_generate(client, texts, task_type)
        if task_type == 'RETRIEVAL_DOCUMENT':
            revision = 1 if threading.current_thread().name == 'first-index' else 2
            return [vector[:-1] + [revision] for vector in vectors]
        return vectors

    monkeypatch.setattr(rag_service, '_generate_embeddings', versioned_embeddings)
    collection = rag_environment['collection']
    original_upsert = collection.upsert
    first_second_batch_started = threading.Event()
    second_first_batch_finished = threading.Event()
    release_first_second_batch = threading.Event()
    release_second_first_batch = threading.Event()
    results = {}
    errors = {}

    def controlled_upsert(ids, embeddings, documents, metadatas):
        thread_name = threading.current_thread().name
        chunk_index = metadatas[0]['chunk_index']
        if thread_name == 'first-index' and chunk_index == 1:
            first_second_batch_started.set()
            if not release_first_second_batch.wait(5):
                raise RuntimeError('test timed out waiting to release first index')
        if thread_name == 'second-index' and chunk_index == 0:
            original_upsert(ids, embeddings, documents, metadatas)
            second_first_batch_finished.set()
            if not release_second_first_batch.wait(5):
                raise RuntimeError('test timed out waiting to release second index')
            return
        if thread_name == 'second-index' and chunk_index == 1:
            raise RuntimeError('injected second index failure')
        original_upsert(ids, embeddings, documents, metadatas)

    collection.upsert = controlled_upsert

    def run_index(name):
        try:
            results[name] = rag_service.index_document(quiz_id)
        except Exception as exc:
            errors[name] = exc

    first = threading.Thread(target=run_index, args=('first',), name='first-index')
    second = threading.Thread(target=run_index, args=('second',), name='second-index')
    first.start()
    try:
        assert first_second_batch_started.wait(5)
        second.start()
        second_first_batch_finished.wait(0.5)
        release_first_second_batch.set()
        first.join(5)
        assert not first.is_alive()
        assert second_first_batch_finished.wait(5)

        with db_module.get_db() as conn:
            active_index_ids = {
                row['chroma_vector_id']
                for row in conn.execute(
                    'SELECT chroma_vector_id FROM rag_chunks WHERE document_id = ?',
                    (document_id,),
                ).fetchall()
            }
        active_vectors = [
            collection.records['document-{}-chunk-{}'.format(document_id, index)]
            for index in range(len(chunks))
        ]
    finally:
        release_first_second_batch.set()
        release_second_first_batch.set()
        first.join(5)
        second.join(5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert results['first'] == len(chunks)
    assert isinstance(errors['second'], rag_service.RAGIndexingError)
    assert active_index_ids == {None}
    assert [record['embedding'][-1] for record in active_vectors] == [2, 1]


def test_retrieval_returns_page_metadata_and_isolates_quizzes(rag_environment):
    first_quiz, second_quiz = rag_environment['quiz_ids']
    first_id, first_chunks = _add_document(
        rag_environment, first_quiz, 'First quiz discusses data and retrieval.'
    )
    _add_document(
        rag_environment, second_quiz, 'Second quiz contains private unrelated material.'
    )
    rag_service.index_document(first_quiz)
    rag_service.index_document(second_quiz)

    relevant = rag_service.retrieve_relevant_chunks(first_quiz, 'data retrieval', 5)

    assert relevant
    assert all(item['quiz_id'] == first_quiz for item in relevant)
    assert all(item['document_id'] == first_id for item in relevant)
    assert all(item['page_number'] is None for item in relevant)
    assert all(item['text'] in [chunk['text'] for chunk in first_chunks] for item in relevant)
    assert rag_environment['collection'].query_calls[-1] == {
        '$and': [
            {'quiz_id': {'$eq': first_quiz}},
            {'document_id': {'$eq': first_id}},
        ]
    }
    assert rag_environment['models'].calls[-1]['task_type'] == 'RETRIEVAL_QUERY'


def test_missing_document_and_empty_chunks_fail_safely(rag_environment):
    with pytest.raises(rag_service.RAGIndexingError, match='No completed source'):
        rag_service.index_document(rag_environment['quiz_ids'][0])

    quiz_id = rag_environment['quiz_ids'][0]
    with db_module.get_db() as conn:
        conn.execute(
            '''
            INSERT INTO rag_documents
                (quiz_id, uploaded_by_user_id, original_filename, stored_path,
                 file_type, file_size_bytes, checksum_sha256, processing_status,
                 chunk_count)
            VALUES (?, 1, 'empty.txt', 'empty.txt', 'txt', 0, ?, 'completed', 0)
            ''',
            (quiz_id, hashlib.sha256(b'').hexdigest()),
        )
    with pytest.raises(rag_service.RAGIndexingError, match='no chunks'):
        rag_service.index_document(quiz_id)


@pytest.mark.parametrize(
    ('topic', 'top_k'),
    [
        ('', 1),
        ('   ', 1),
        ('valid topic', 0),
        ('valid topic', -1),
        ('valid topic', True),
        ('valid topic', rag_service.MAX_TOP_K + 1),
    ],
)
def test_retrieval_rejects_invalid_topic_and_top_k(rag_environment, topic, top_k):
    with pytest.raises(ValueError):
        rag_service.retrieve_relevant_chunks(
            rag_environment['quiz_ids'][0],
            topic,
            top_k,
        )
    assert not rag_environment['models'].calls


@pytest.mark.parametrize('quiz_id', [0, -1, True, '1'])
def test_indexing_and_retrieval_reject_invalid_quiz_ids(rag_environment, quiz_id):
    with pytest.raises(ValueError):
        rag_service.index_document(quiz_id)
    with pytest.raises(ValueError):
        rag_service.retrieve_relevant_chunks(quiz_id, 'topic', 1)


def test_gemini_failure_returns_safe_error_and_does_not_index(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text for a mocked Gemini failure.')
    rag_environment['models'].error = RuntimeError('failed request with secret token')

    with pytest.raises(rag_service.RAGIndexingError) as raised:
        rag_service.index_document(quiz_id)

    assert 'Gemini embedding request failed' in str(raised.value)
    assert 'secret token' not in str(raised.value)
    assert not rag_environment['collection'].records
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE chroma_vector_id IS NOT NULL'
        ).fetchone()[0] == 0


def test_missing_gemini_api_key_fails_without_client_creation(rag_environment, monkeypatch):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text without a configured API key.')
    monkeypatch.setattr(rag_service, 'GEMINI_API_KEY', '')

    with pytest.raises(rag_service.RAGIndexingError, match='not configured'):
        rag_service.index_document(quiz_id)
    assert not rag_environment['client_api_keys']
    assert not rag_environment['collection'].records


def test_chroma_upsert_failure_is_safe_and_does_not_mark_sqlite_indexed(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text for a mocked Chroma failure.')
    rag_environment['collection'].upsert_error = RuntimeError('internal chroma details')

    with pytest.raises(rag_service.RAGIndexingError) as raised:
        rag_service.index_document(quiz_id)

    assert 'vector index' in str(raised.value)
    assert 'internal chroma details' not in str(raised.value)
    with db_module.get_db() as conn:
        assert conn.execute(
            'SELECT COUNT(*) FROM rag_chunks WHERE chroma_vector_id IS NOT NULL'
        ).fetchone()[0] == 0


def test_retrieval_rejects_missing_index_and_returns_empty_results_safely(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text for retrieval with no index.')
    with pytest.raises(rag_service.RAGRetrievalError, match='not been fully indexed'):
        rag_service.retrieve_relevant_chunks(quiz_id, 'retrieval', 3)

    rag_service.index_document(quiz_id)
    rag_environment['collection'].records.clear()
    assert rag_service.retrieve_relevant_chunks(quiz_id, 'retrieval', 3) == []


def test_chroma_query_failure_returns_safe_error(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text for a mocked Chroma query failure.')
    rag_service.index_document(quiz_id)
    rag_environment['collection'].query_error = RuntimeError('internal chroma details')

    with pytest.raises(rag_service.RAGRetrievalError) as raised:
        rag_service.retrieve_relevant_chunks(quiz_id, 'retrieval', 3)

    assert 'unavailable' in str(raised.value)
    assert 'internal chroma details' not in str(raised.value)


def test_gemini_retrieval_failure_is_safe(rag_environment):
    quiz_id = rag_environment['quiz_ids'][0]
    _add_document(rag_environment, quiz_id, 'Text for a mocked Gemini query failure.')
    rag_service.index_document(quiz_id)
    rag_environment['models'].error = RuntimeError('failed request with secret token')

    with pytest.raises(rag_service.RAGRetrievalError) as raised:
        rag_service.retrieve_relevant_chunks(quiz_id, 'retrieval', 3)

    assert 'Gemini embedding request failed' in str(raised.value)
    assert 'secret token' not in str(raised.value)


def test_chroma_initialization_failure_is_safe(rag_environment, monkeypatch):
    def fail_client(*args, **kwargs):
        raise RuntimeError('internal chroma details')

    monkeypatch.setattr(rag_service.chromadb, 'PersistentClient', fail_client)
    with pytest.raises(rag_service.RAGServiceError) as raised:
        rag_service._get_collection()
    assert 'unavailable' in str(raised.value)
    assert 'internal chroma details' not in str(raised.value)


def test_chromadb_persists_inside_configured_storage_directory(tmp_path, monkeypatch):
    storage_path = tmp_path / 'configured-rag'
    monkeypatch.setattr(rag_service, 'RAG_STORAGE_DIR', str(storage_path))
    collection = rag_service._get_collection()
    collection.upsert(
        ids=['persistent-test-vector'],
        embeddings=[[0.1, 0.2, 0.3]],
        documents=['persistent text'],
        metadatas=[{
            'quiz_id': 9,
            'document_id': 12,
            'chunk_index': 0,
            'page_number': -1,
        }],
    )

    reopened = chromadb.PersistentClient(
        path=str(storage_path / 'chroma'),
        settings=rag_service.Settings(anonymized_telemetry=False),
    )
    persisted = reopened.get_collection(name=rag_service.COLLECTION_NAME)
    filtered = persisted.query(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=1,
        where={
            '$and': [
                {'quiz_id': {'$eq': 9}},
                {'document_id': {'$eq': 12}},
            ]
        },
        include=['documents', 'metadatas'],
    )

    assert (storage_path / 'chroma').is_dir()
    assert persisted.get(ids=['persistent-test-vector'])['documents'] == [
        'persistent text'
    ]
    assert filtered['ids'] == [['persistent-test-vector']]
