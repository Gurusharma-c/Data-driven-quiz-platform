"""Gemini embeddings and persistent ChromaDB retrieval for quiz documents."""

import hashlib
import logging
import os
import sqlite3
import threading
import weakref

import chromadb
from google import genai
from google.genai import types
from chromadb.config import Settings

from config import (
    GEMINI_API_KEY,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_EMBEDDING_MODEL,
    RAG_MAX_UPLOAD_BYTES,
    RAG_STORAGE_DIR,
)
from db import get_db
from rag_ingestion_service import DocumentIngestionError, process_document

logger = logging.getLogger(__name__)

COLLECTION_NAME = 'quiz_document_chunks'
EMBEDDING_BATCH_SIZE = 100
MAX_TOP_K = 50
MAX_TOPIC_LENGTH = 1000
NO_PAGE_NUMBER = -1

_index_locks = weakref.WeakValueDictionary()
_index_locks_guard = threading.Lock()


class RAGServiceError(RuntimeError):
    """Safe, user-facing error raised by the RAG services."""


class RAGIndexingError(RAGServiceError):
    """A source document could not be indexed."""


class RAGRetrievalError(RAGServiceError):
    """Relevant chunks could not be retrieved."""


def _validate_quiz_id(quiz_id):
    if type(quiz_id) is not int or quiz_id < 1:
        raise ValueError('quiz_id must be a positive integer.')


def _validate_topic(topic):
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError('topic must not be empty.')
    topic = topic.strip()
    if len(topic) > MAX_TOPIC_LENGTH:
        raise ValueError('topic is too long.')
    return topic


def _validate_top_k(top_k):
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError('top_k must be an integer from 1 to {}.'.format(MAX_TOP_K))


def _create_gemini_client():
    if not GEMINI_API_KEY:
        raise RAGServiceError('Gemini API key is not configured.')
    try:
        return genai.Client(api_key=GEMINI_API_KEY)
    except Exception as exc:
        logger.error('Gemini client initialization failed (%s)', type(exc).__name__)
        raise RAGServiceError('Gemini embedding service is unavailable.') from None


def _generate_embeddings(client, texts, task_type):
    if not texts:
        return []
    try:
        response = client.models.embed_content(
            model=RAG_EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        embeddings = getattr(response, 'embeddings', None) or []
        vectors = [list(embedding.values) for embedding in embeddings]
        if (
            len(vectors) != len(texts)
            or any(not vector for vector in vectors)
            or len({len(vector) for vector in vectors}) != 1
        ):
            raise RAGServiceError('Gemini returned invalid embeddings.')
        return vectors
    except RAGServiceError:
        raise
    except Exception as exc:
        logger.error('Gemini embedding request failed (%s)', type(exc).__name__)
        raise RAGServiceError('Gemini embedding request failed.') from None


def _get_collection():
    chroma_path = os.path.join(RAG_STORAGE_DIR, 'chroma')
    try:
        os.makedirs(chroma_path, mode=0o700, exist_ok=True)
        client = chromadb.PersistentClient(
            path=chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={'hnsw:space': 'cosine'},
        )
    except Exception as exc:
        logger.error('ChromaDB initialization failed (%s)', type(exc).__name__)
        raise RAGServiceError('Persistent vector index is unavailable.') from None


def _read_document_chunks(document, database_chunks):
    root = os.path.realpath(RAG_STORAGE_DIR)
    stored_path = document['stored_path']
    if not stored_path or os.path.basename(stored_path) != stored_path:
        raise RAGIndexingError('Stored source document is unavailable.')

    document_path = os.path.realpath(os.path.join(root, stored_path))
    try:
        if os.path.commonpath((root, document_path)) != root:
            raise RAGIndexingError('Stored source document is unavailable.')
        with open(document_path, 'rb') as source_file:
            payload = source_file.read(RAG_MAX_UPLOAD_BYTES + 1)
    except RAGIndexingError:
        raise
    except (OSError, ValueError) as exc:
        logger.error('Source document read failed (%s)', type(exc).__name__)
        raise RAGIndexingError('Stored source document is unavailable.') from None

    if (
        len(payload) != document['file_size_bytes']
        or hashlib.sha256(payload).hexdigest() != document['checksum_sha256']
    ):
        raise RAGIndexingError('Stored source document failed integrity validation.')

    try:
        processed = process_document(
            document['original_filename'],
            payload,
            RAG_MAX_UPLOAD_BYTES,
            RAG_CHUNK_SIZE,
            RAG_CHUNK_OVERLAP,
        )
    except DocumentIngestionError as exc:
        logger.error('Source document extraction failed (%s)', type(exc).__name__)
        raise RAGIndexingError('Stored source document could not be processed.') from None

    chunks = processed['chunks']
    if not chunks or len(chunks) != document['chunk_count'] or len(chunks) != len(database_chunks):
        raise RAGIndexingError('Source document chunks do not match SQLite records.')
    for index, (chunk, database_chunk) in enumerate(zip(chunks, database_chunks)):
        if (
            chunk['chunk_index'] != index
            or database_chunk['chunk_index'] != index
            or chunk['source_page_number'] != database_chunk['source_page_number']
        ):
            raise RAGIndexingError('Source document chunks do not match SQLite records.')
    return chunks


def _read_completed_document(conn, quiz_id):
    document = conn.execute(
        '''
        SELECT id, quiz_id, original_filename, stored_path, file_size_bytes,
               checksum_sha256, chunk_count
        FROM rag_documents
        WHERE quiz_id = ? AND processing_status = 'completed'
        ''',
        (quiz_id,),
    ).fetchone()
    if not document:
        return None, []
    document = dict(document)
    chunks = [
        dict(row)
        for row in conn.execute(
            '''
            SELECT chunk_index, source_page_number, chroma_vector_id
            FROM rag_chunks
            WHERE document_id = ?
            ORDER BY chunk_index
            ''',
            (document['id'],),
        ).fetchall()
    ]
    return document, chunks


def _load_completed_document(quiz_id):
    try:
        with get_db() as conn:
            return _read_completed_document(conn, quiz_id)
    except sqlite3.Error as exc:
        logger.error('SQLite document lookup failed (%s)', type(exc).__name__)
        raise RAGServiceError('Document records are unavailable.') from None


def _mark_index_unavailable(document_id, quiz_id, expected_chunk_count):
    try:
        with get_db() as conn:
            conn.execute('BEGIN IMMEDIATE')
            current = conn.execute(
                '''
                SELECT id FROM rag_documents
                WHERE id = ? AND quiz_id = ? AND processing_status = 'completed'
                ''',
                (document_id, quiz_id),
            ).fetchone()
            chunk_count = conn.execute(
                'SELECT COUNT(*) FROM rag_chunks WHERE document_id = ?',
                (document_id,),
            ).fetchone()[0]
            if not current or chunk_count != expected_chunk_count:
                raise RAGIndexingError('Source document changed during indexing.')
            conn.execute(
                'UPDATE rag_chunks SET chroma_vector_id = NULL WHERE document_id = ?',
                (document_id,),
            )
    except RAGIndexingError:
        raise
    except sqlite3.Error as exc:
        logger.error('SQLite index invalidation failed (%s)', type(exc).__name__)
        raise RAGIndexingError('Vector index could not be prepared for indexing.') from None


def _get_index_lock(quiz_id):
    with _index_locks_guard:
        lock = _index_locks.get(quiz_id)
        if lock is None:
            lock = threading.Lock()
            _index_locks[quiz_id] = lock
        return lock


def _vector_id(document_id, chunk_index):
    return 'document-{}-chunk-{}'.format(document_id, chunk_index)


def _delete_stale_vectors(collection, document_id, expected_ids):
    try:
        existing = collection.get(
            where={'document_id': document_id},
            include=['metadatas'],
        )
        stale_ids = set(existing.get('ids') or []) - set(expected_ids)
        if stale_ids:
            collection.delete(ids=sorted(stale_ids))
    except Exception as exc:
        logger.warning('Stale ChromaDB vector cleanup failed (%s)', type(exc).__name__)


def index_document(quiz_id):
    """Re-extract and embed a completed quiz source document into ChromaDB."""
    _validate_quiz_id(quiz_id)
    with _get_index_lock(quiz_id):
        return _index_document(quiz_id)


def _index_document(quiz_id):
    document, database_chunks = _load_completed_document(quiz_id)
    if not document:
        raise RAGIndexingError('No completed source document exists for this quiz.')
    if not database_chunks:
        raise RAGIndexingError('Source document has no chunks to index.')

    chunks = _read_document_chunks(document, database_chunks)
    try:
        gemini_client = _create_gemini_client()
        collection = _get_collection()
    except RAGServiceError as exc:
        raise RAGIndexingError(str(exc)) from None
    expected_ids = []
    index_marked_unavailable = False

    try:
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
            embeddings = _generate_embeddings(
                gemini_client,
                [chunk['text'] for chunk in batch],
                'RETRIEVAL_DOCUMENT',
            )
            if not index_marked_unavailable:
                _mark_index_unavailable(
                    document['id'],
                    quiz_id,
                    len(chunks),
                )
                index_marked_unavailable = True
            ids = [
                _vector_id(document['id'], chunk['chunk_index'])
                for chunk in batch
            ]
            metadata = [
                {
                    'quiz_id': quiz_id,
                    'document_id': document['id'],
                    'chunk_index': chunk['chunk_index'],
                    'page_number': (
                        chunk['source_page_number']
                        if chunk['source_page_number'] is not None
                        else NO_PAGE_NUMBER
                    ),
                }
                for chunk in batch
            ]
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=[chunk['text'] for chunk in batch],
                metadatas=metadata,
            )
            expected_ids.extend(ids)
    except RAGServiceError as exc:
        raise RAGIndexingError(str(exc)) from None
    except Exception as exc:
        logger.error('ChromaDB indexing failed (%s)', type(exc).__name__)
        raise RAGIndexingError('Source document could not be added to the vector index.') from None

    try:
        with get_db() as conn:
            current = conn.execute(
                '''
                SELECT id FROM rag_documents
                WHERE id = ? AND quiz_id = ? AND processing_status = 'completed'
                ''',
                (document['id'], quiz_id),
            ).fetchone()
            if not current:
                raise RAGIndexingError('Source document changed during indexing.')
            cursor = conn.executemany(
                '''
                UPDATE rag_chunks SET chroma_vector_id = ?
                WHERE document_id = ? AND chunk_index = ?
                ''',
                [
                    (vector_id, document['id'], chunk['chunk_index'])
                    for vector_id, chunk in zip(expected_ids, chunks)
                ],
            )
            if cursor.rowcount != len(chunks):
                raise RAGIndexingError('SQLite chunk records changed during indexing.')
    except RAGIndexingError:
        raise
    except Exception as exc:
        logger.error('SQLite vector metadata update failed (%s)', type(exc).__name__)
        raise RAGIndexingError('Vector index metadata could not be saved.') from None

    _delete_stale_vectors(collection, document['id'], expected_ids)
    return len(chunks)


def retrieve_relevant_chunks(quiz_id, topic, top_k):
    """Return semantically relevant chunks from the requested quiz document."""
    _validate_quiz_id(quiz_id)
    topic = _validate_topic(topic)
    _validate_top_k(top_k)

    document, database_chunks = _load_completed_document(quiz_id)
    if not document:
        raise RAGRetrievalError('No completed source document exists for this quiz.')
    if (
        not database_chunks
        or len(database_chunks) != document['chunk_count']
        or any(not chunk['chroma_vector_id'] for chunk in database_chunks)
    ):
        raise RAGRetrievalError('Source document has not been fully indexed.')

    try:
        gemini_client = _create_gemini_client()
        query_embedding = _generate_embeddings(
            gemini_client,
            [topic],
            'RETRIEVAL_QUERY',
        )[0]
        collection = _get_collection()
    except RAGServiceError as exc:
        raise RAGRetrievalError(str(exc)) from None
    try:
        with get_db() as conn:
            conn.execute('BEGIN IMMEDIATE')
            current_document, current_chunks = _read_completed_document(conn, quiz_id)
            if (
                not current_document
                or current_document['id'] != document['id']
                or len(current_chunks) != current_document['chunk_count']
                or any(not chunk['chroma_vector_id'] for chunk in current_chunks)
            ):
                raise RAGRetrievalError(
                    'Source document has not been fully indexed.'
                )
            try:
                result = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(top_k, len(current_chunks)),
                    where={
                        '$and': [
                            {'quiz_id': {'$eq': quiz_id}},
                            {'document_id': {'$eq': current_document['id']}},
                        ]
                    },
                    include=['documents', 'metadatas', 'distances'],
                )
            except Exception as exc:
                logger.error('ChromaDB retrieval failed (%s)', type(exc).__name__)
                raise RAGRetrievalError(
                    'Relevant source chunks are unavailable.'
                ) from None
            document = current_document
            database_chunks = current_chunks
    except RAGRetrievalError:
        raise
    except sqlite3.Error as exc:
        logger.error('SQLite retrieval lock failed (%s)', type(exc).__name__)
        raise RAGRetrievalError('Document index is unavailable.') from None

    ids = (result.get('ids') or [[]])[0]
    documents = (result.get('documents') or [[]])[0]
    metadatas = (result.get('metadatas') or [[]])[0]
    distances = (result.get('distances') or [[]])[0]
    allowed_chunks = {
        chunk['chroma_vector_id']: chunk
        for chunk in database_chunks
    }

    relevant = []
    for index, vector_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else {}
        database_chunk = allowed_chunks.get(vector_id)
        if (
            not database_chunk
            or metadata.get('quiz_id') != quiz_id
            or metadata.get('document_id') != document['id']
            or metadata.get('chunk_index') != database_chunk['chunk_index']
        ):
            continue
        page_number = database_chunk['source_page_number']
        relevant.append({
            'text': documents[index] if index < len(documents) else '',
            'quiz_id': quiz_id,
            'document_id': document['id'],
            'chunk_index': database_chunk['chunk_index'],
            'page_number': page_number,
            'distance': distances[index] if index < len(distances) else None,
        })
    return relevant
