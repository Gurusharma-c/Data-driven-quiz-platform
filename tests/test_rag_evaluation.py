import json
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
from rag_ingestion_service import process_document, store_document


EDUCATIONAL_CHUNKS = [
    'Chlorophyll absorbs light energy.',
    'Photosynthesis converts light energy into chemical energy.',
    'Evaporation changes liquid water into water vapor.',
    'Condensation changes water vapor into liquid droplets.',
]

SUPPORTED_QUESTION = {
    'question': 'What does chlorophyll absorb?',
    'options': ['Light energy', 'Sound waves', 'Salt', 'Water vapor'],
    'correct_option_index': 0,
    'explanation': 'Chlorophyll absorbs light energy.',
    'source_references': [{'chunk_index': 0, 'page_number': 1}],
}

UNSUPPORTED_QUESTION = {
    'question': 'What does evaporation change liquid water into?',
    'options': ['Water vapor', 'Sound waves', 'Salt', 'Light energy'],
    'correct_option_index': 0,
    'explanation': 'Evaporation changes liquid water into water vapor.',
    'source_references': [{'chunk_index': 0, 'page_number': 1}],
}

QUERY_IDS = {
    'photosynthesis': 1,
    'evaporation': 2,
    'roman aqueducts': 3,
}

RANKED_CHUNK_IDS = {
    1: ([0, 1], [0.05, 0.1]),
    2: ([2, 0], [0.08, 0.6]),
    3: ([3, 1], [0.91, 0.97]),
}


def _precision_at_k(results, relevant_chunk_ids, k):
    return sum(
        result['chunk_index'] in relevant_chunk_ids
        for result in results[:k]
    ) / k


def _recall_at_k(results, relevant_chunk_ids, k):
    if not relevant_chunk_ids:
        return None
    hits = sum(
        result['chunk_index'] in relevant_chunk_ids
        for result in results[:k]
    )
    return hits / len(relevant_chunk_ids)


def _make_pdf(pages):
    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
    }))
    for text in pages:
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


class FakeCollection:
    def __init__(self):
        self.records = {}

    def upsert(self, ids, embeddings, documents, metadatas):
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
        query_id = int(query_embeddings[0][0])
        chunk_indices, distances = RANKED_CHUNK_IDS[query_id]
        matching = {
            record['metadata']['chunk_index']: (vector_id, record)
            for vector_id, record in self._matching_records(where)
        }
        selected = [
            matching[index]
            for index in chunk_indices
            if index in matching
        ][:n_results]
        selected_distances = [
            distances[index]
            for index, chunk_index in enumerate(chunk_indices)
            if chunk_index in matching
        ][:n_results]
        return {
            'ids': [[vector_id for vector_id, _ in selected]],
            'documents': [[record['document'] for _, record in selected]],
            'metadatas': [[record['metadata'] for _, record in selected]],
            'distances': [selected_distances],
        }

    def _matching_records(self, where):
        def matches_filter(metadata, condition):
            if '$and' in condition:
                return all(
                    matches_filter(metadata, item)
                    for item in condition['$and']
                )
            return all(
                metadata.get(key)
                == (value.get('$eq') if isinstance(value, dict) else value)
                for key, value in condition.items()
            )

        return [
            (vector_id, record)
            for vector_id, record in self.records.items()
            if not where or matches_filter(record['metadata'], where)
        ]


class FakeGeminiModels:
    def __init__(self):
        self.validation_supported = True
        self.generated_question = SUPPORTED_QUESTION
        self.validation_inputs = []
        self.generation_inputs = []

    def embed_content(self, model, contents, config):
        if config.task_type == 'RETRIEVAL_DOCUMENT':
            vectors = [
                [float(10 + EDUCATIONAL_CHUNKS.index(text)), 1.0]
                for text in contents
            ]
        else:
            vectors = [
                [float(QUERY_IDS[text.strip().lower()]), 1.0]
                for text in contents
            ]
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=vector)
                for vector in vectors
            ]
        )

    def generate_content(self, model, contents, config):
        if config.system_instruction == rag_validation_service.VALIDATION_INSTRUCTIONS:
            validation_data = json.loads(contents)
            self.validation_inputs.append(validation_data)
            question_count = len(validation_data['questions'])
            assessments = []
            for index in range(question_count):
                assessments.append({
                    'question_index': index,
                    'answerable_from_sources': self.validation_supported,
                    'correct_answer_supported': self.validation_supported,
                    'explanation_supported': self.validation_supported,
                    'has_unsupported_claims': not self.validation_supported,
                    'has_ambiguous_options': False,
                    'duplicates_another_question': False,
                })
            return SimpleNamespace(
                text=json.dumps({'assessments': assessments})
            )

        generation_data = json.loads(contents)
        self.generation_inputs.append(generation_data)
        return SimpleNamespace(
            text=json.dumps({'questions': [self.generated_question]})
        )


@pytest.fixture
def rag_evaluation(tmp_path, monkeypatch):
    database_path = tmp_path / 'rag-evaluation.db'
    storage_path = tmp_path / 'private-rag'
    monkeypatch.setattr(db_module, 'DATABASE', str(database_path))
    monkeypatch.setattr(rag_retrieval_service, 'RAG_STORAGE_DIR', str(storage_path))
    monkeypatch.setattr(rag_retrieval_service, 'RAG_MAX_UPLOAD_BYTES', 1024 * 1024)
    monkeypatch.setattr(rag_retrieval_service, 'RAG_CHUNK_SIZE', 1024)
    monkeypatch.setattr(rag_retrieval_service, 'RAG_CHUNK_OVERLAP', 0)
    monkeypatch.setattr(
        rag_retrieval_service,
        'RAG_EMBEDDING_MODEL',
        'test-embedding-model',
    )
    monkeypatch.setattr(rag_retrieval_service, 'GEMINI_API_KEY', 'test-api-key')
    monkeypatch.setattr(rag_generation_service, 'GEMINI_API_KEY', 'test-api-key')
    monkeypatch.setattr(
        rag_generation_service,
        'RAG_GENERATION_MODEL',
        'test-generation-model',
    )
    monkeypatch.setattr(rag_validation_service, 'GEMINI_API_KEY', 'test-api-key')
    monkeypatch.setattr(
        rag_validation_service,
        'RAG_GENERATION_MODEL',
        'test-generation-model',
    )

    db_module.init_db()
    with db_module.get_db() as conn:
        user_id = conn.execute(
            "INSERT INTO users (username, email, password_hash) "
            "VALUES ('evaluation-host', 'evaluation@example.test', 'x')"
        ).lastrowid
        classroom_id = conn.execute(
            "INSERT INTO classrooms (name, code, host_id) "
            "VALUES ('Evaluation room', 'EVAL01', ?)",
            (user_id,),
        ).lastrowid
        quiz_id = conn.execute(
            "INSERT INTO quizzes (classroom_id, title, timing_mode) "
            "VALUES (?, 'Evaluation quiz', 'overall')",
            (classroom_id,),
        ).lastrowid

    payload = _make_pdf(EDUCATIONAL_CHUNKS)
    processed = process_document(
        'evaluation.pdf',
        payload,
        max_upload_bytes=1024 * 1024,
        chunk_size=1024,
        overlap=0,
    )
    document_id, _ = store_document(
        quiz_id,
        user_id,
        'evaluation.pdf',
        processed,
        payload,
        str(storage_path),
        app_module.app.static_folder,
    )
    assert [
        chunk['text'] for chunk in processed['chunks']
    ] == EDUCATIONAL_CHUNKS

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
    return {
        'quiz_id': quiz_id,
        'document_id': document_id,
        'storage_path': storage_path,
        'models': models,
        'collection': collection,
        'chroma_paths': chroma_paths,
    }


def test_retrieval_evaluation_precision_and_recall_at_two(rag_evaluation):
    assert rag_retrieval_service.index_document(rag_evaluation['quiz_id']) == 4
    results = {
        topic: rag_retrieval_service.retrieve_relevant_chunks(
            rag_evaluation['quiz_id'],
            topic,
            top_k=2,
        )
        for topic in ('photosynthesis', 'evaporation')
    }

    assert [item['chunk_index'] for item in results['photosynthesis']] == [0, 1]
    assert _precision_at_k(results['photosynthesis'], {0, 1}, 2) == 1.0
    assert _recall_at_k(results['photosynthesis'], {0, 1}, 2) == 1.0
    assert [item['chunk_index'] for item in results['evaporation']] == [2, 0]
    assert _precision_at_k(results['evaporation'], {2}, 2) == 0.5
    assert _recall_at_k(results['evaporation'], {2}, 2) == 1.0


def test_unrelated_query_reports_nearest_chunks_without_assuming_rejection(
    rag_evaluation,
):
    rag_retrieval_service.index_document(rag_evaluation['quiz_id'])

    results = rag_retrieval_service.retrieve_relevant_chunks(
        rag_evaluation['quiz_id'],
        'Roman aqueducts',
        top_k=2,
    )

    assert [item['chunk_index'] for item in results] == [3, 1]
    assert all(item['quiz_id'] == rag_evaluation['quiz_id'] for item in results)
    assert _precision_at_k(results, set(), 2) == 0.0
    assert _recall_at_k(results, set(), 2) is None
    assert all(item['distance'] > 0.9 for item in results)


def test_supported_generation_has_grounded_fact_and_accurate_citations(
    rag_evaluation,
):
    rag_retrieval_service.index_document(rag_evaluation['quiz_id'])
    retrieved = rag_retrieval_service.retrieve_relevant_chunks(
        rag_evaluation['quiz_id'],
        'photosynthesis',
        top_k=1,
    )

    questions = rag_generation_service.generate_questions(
        rag_evaluation['quiz_id'],
        'photosynthesis',
        'easy',
        1,
    )

    assert len(questions) == 1
    question = questions[0]
    assert question['options'][question['correct_option_index']] == 'Light energy'
    assert 'light energy' in retrieved[0]['text'].lower()
    assert question['explanation'].lower() in retrieved[0]['text'].lower()
    valid_references = sum(
        any(
            reference['chunk_index'] == chunk['chunk_index']
            and reference['page_number'] == chunk['page_number']
            for chunk in retrieved
        )
        for reference in question['source_references']
    )
    citation_accuracy = valid_references / len(question['source_references'])
    assert citation_accuracy == 1.0
    assert rag_evaluation['models'].generation_inputs[0]['source_chunks'] == [
        {
            'chunk_index': retrieved[0]['chunk_index'],
            'page_number': retrieved[0]['page_number'],
            'text': retrieved[0]['text'],
        }
    ]
    assert rag_evaluation['models'].validation_inputs[0]['source_chunks'][0][
        'text'
    ] == retrieved[0]['text']
    assert rag_evaluation['chroma_paths']
    assert set(rag_evaluation['chroma_paths']) == {
        str(rag_evaluation['storage_path'] / 'chroma')
    }


def test_unsupported_generated_question_is_rejected(rag_evaluation):
    rag_retrieval_service.index_document(rag_evaluation['quiz_id'])
    rag_evaluation['models'].generated_question = UNSUPPORTED_QUESTION
    rag_evaluation['models'].validation_supported = False

    with pytest.raises(
        rag_generation_service.RAGGenerationError,
        match='source-grounding validation',
    ):
        rag_generation_service.generate_questions(
            rag_evaluation['quiz_id'],
            'photosynthesis',
            'easy',
            1,
        )

    validation_input = rag_evaluation['models'].validation_inputs[0]
    assert validation_input['questions'][0]['question'] == (
        UNSUPPORTED_QUESTION['question']
    )
    assert validation_input['source_chunks'][0]['text'] == EDUCATIONAL_CHUNKS[0]
