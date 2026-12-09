"""PDF/TXT extraction, deterministic chunking, and document persistence."""

import hashlib
import logging
import os
import tempfile
import uuid
from io import BytesIO

from pypdf import PdfReader

from db import get_db

logger = logging.getLogger(__name__)


class DocumentIngestionError(ValueError):
    """An expected, safe-to-display document ingestion error."""


def _normalize_text(text):
    return (text or '').replace('\r\n', '\n').replace('\r', '\n').strip()


def chunk_text(text, chunk_size, overlap):
    """Split text into deterministic character windows with configured overlap."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError('Chunk size must be positive and overlap smaller than chunk size.')

    text = _normalize_text(text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _chunk_pages(page_texts, chunk_size, overlap):
    chunks = []
    for page_number, text in page_texts:
        for chunk in chunk_text(text, chunk_size, overlap):
            chunks.append({
                'chunk_index': len(chunks),
                'source_page_number': page_number,
                'text': chunk,
            })
    return chunks


def _extract_pdf(payload, chunk_size, overlap):
    if b'%PDF-' not in payload[:1024]:
        raise DocumentIngestionError('File content does not match the PDF extension.')

    try:
        reader = PdfReader(BytesIO(payload), strict=True)
        if reader.is_encrypted:
            raise DocumentIngestionError('Encrypted PDFs are not supported.')
        page_texts = []
        for index, page in enumerate(reader.pages):
            text = _normalize_text(page.extract_text())
            if text:
                page_texts.append((index + 1, text))
    except DocumentIngestionError:
        raise
    except Exception as exc:
        raise DocumentIngestionError('PDF is malformed or unreadable.') from exc

    chunks = _chunk_pages(page_texts, chunk_size, overlap)
    if not chunks:
        raise DocumentIngestionError('PDF contains no extractable text.')
    return chunks


def _extract_txt(payload, chunk_size, overlap):
    if b'%PDF-' in payload[:1024] or b'\x00' in payload:
        raise DocumentIngestionError('File content does not match the TXT extension.')
    try:
        text = payload.decode('utf-8-sig', errors='strict')
    except UnicodeDecodeError as exc:
        raise DocumentIngestionError('TXT files must use UTF-8 encoding.') from exc
    if any(ord(char) < 32 and char not in '\t\n\f\r' for char in text):
        raise DocumentIngestionError('TXT file contains unsupported binary content.')

    chunks = _chunk_pages([(None, text)], chunk_size, overlap)
    if not chunks:
        raise DocumentIngestionError('TXT file contains no extractable text.')
    return chunks


def process_document(filename, payload, max_upload_bytes, chunk_size, overlap):
    """Validate bytes, extract text, and return metadata plus in-memory chunks."""
    if not payload:
        raise DocumentIngestionError('Uploaded file is empty.')
    if len(payload) > max_upload_bytes:
        raise DocumentIngestionError('File exceeds the configured upload size limit.')

    upload_name = (filename or '').replace('\\', '/').rsplit('/', 1)[-1]
    extension = os.path.splitext(upload_name)[1].lower()
    if extension not in ('.pdf', '.txt'):
        raise DocumentIngestionError('Only PDF and TXT files are supported.')

    if extension == '.pdf':
        chunks = _extract_pdf(payload, chunk_size, overlap)
        file_type = 'pdf'
    else:
        chunks = _extract_txt(payload, chunk_size, overlap)
        file_type = 'txt'

    return {
        'file_type': file_type,
        'file_size_bytes': len(payload),
        'checksum_sha256': hashlib.sha256(payload).hexdigest(),
        'chunks': chunks,
    }


def _storage_root(storage_dir, static_dir):
    try:
        os.makedirs(storage_dir, mode=0o700, exist_ok=True)
        root = os.path.realpath(storage_dir)
        public = os.path.realpath(static_dir)
        if os.path.commonpath((root, public)) == public:
            raise DocumentIngestionError('Document storage must be outside the public directory.')
        return root
    except DocumentIngestionError:
        raise
    except (OSError, ValueError) as exc:
        raise DocumentIngestionError('Private document storage is unavailable.') from exc


def _stored_file_path(storage_root, stored_path):
    if not stored_path or os.path.basename(stored_path) != stored_path:
        return None
    path = os.path.realpath(os.path.join(storage_root, stored_path))
    try:
        if os.path.commonpath((storage_root, path)) != storage_root:
            return None
    except ValueError:
        return None
    return path


def store_document(quiz_id, user_id, original_filename, processed, payload,
                   storage_dir, static_dir):
    """Atomically replace a quiz document and its chunk metadata."""
    root = _storage_root(storage_dir, static_dir)
    stored_path = '{}.{}'.format(uuid.uuid4().hex, processed['file_type'])
    final_path = os.path.join(root, stored_path)
    temp_path = None

    try:
        descriptor, temp_path = tempfile.mkstemp(prefix='.upload-', dir=root)
        with os.fdopen(descriptor, 'wb') as staged_file:
            staged_file.write(payload)
            staged_file.flush()
            os.fsync(staged_file.fileno())
        os.replace(temp_path, final_path)
        temp_path = None
    except OSError as exc:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.exception('Could not remove temporary upload quiz_id=%s', quiz_id)
        logger.exception('Could not stage document quiz_id=%s', quiz_id)
        raise DocumentIngestionError('Could not stage the uploaded document.') from exc

    previous_path = None
    try:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute(
                'SELECT id, stored_path FROM rag_documents WHERE quiz_id = ?',
                (quiz_id,),
            )
            previous = cur.fetchone()
            if previous:
                previous_path = previous['stored_path']
                cur.execute(
                    'DELETE FROM rag_chunks WHERE document_id = ?',
                    (previous['id'],),
                )
                cur.execute('DELETE FROM rag_documents WHERE id = ?', (previous['id'],))

            cur.execute(
                '''
                INSERT INTO rag_documents
                    (quiz_id, uploaded_by_user_id, original_filename, stored_path,
                     file_type, file_size_bytes, checksum_sha256, processing_status,
                     error_message, chunk_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'processing', NULL, ?)
                ''',
                (
                    quiz_id,
                    user_id,
                    original_filename,
                    stored_path,
                    processed['file_type'],
                    processed['file_size_bytes'],
                    processed['checksum_sha256'],
                    len(processed['chunks']),
                ),
            )
            document_id = cur.lastrowid
            cur.executemany(
                '''
                INSERT INTO rag_chunks
                    (document_id, chunk_index, source_page_number, chroma_vector_id)
                VALUES (?, ?, ?, NULL)
                ''',
                [
                    (document_id, chunk['chunk_index'], chunk['source_page_number'])
                    for chunk in processed['chunks']
                ],
            )
            cur.execute(
                '''
                UPDATE rag_documents
                SET processing_status = 'completed', updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (document_id,),
            )
    except Exception as exc:
        try:
            os.remove(final_path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.exception('Could not remove staged upload after database failure quiz_id=%s', quiz_id)
        logger.exception('Document database write failed quiz_id=%s', quiz_id)
        raise DocumentIngestionError(
            'Could not save the document. Any existing document was retained.'
        ) from exc

    if previous_path:
        old_path = _stored_file_path(root, previous_path)
        if old_path and old_path != final_path and os.path.isfile(old_path):
            try:
                os.remove(old_path)
            except OSError:
                logger.exception('Could not remove replaced document file quiz_id=%s', quiz_id)

    return document_id, len(processed['chunks'])
