import json
from types import SimpleNamespace

import pytest

import app as app_module
import rag_validation_service as validation_service


SOURCE_CHUNKS = [
    {
        'chunk_index': 2,
        'page_number': 5,
        'text': (
            'Chlorophyll absorbs light energy during photosynthesis. '
            'Photosynthesis converts light energy into chemical energy.'
        ),
    },
]

QUESTIONS = [
    {
        'question': 'What does chlorophyll absorb?',
        'options': ['Light energy', 'Sound waves', 'Salt', 'Water vapor'],
        'correct_option_index': 0,
        'explanation': 'The source says chlorophyll absorbs light energy.',
        'source_references': [{'chunk_index': 2, 'page_number': 5}],
    },
]
SECOND_QUESTION = {
    'question': 'What does photosynthesis convert light energy into?',
    'options': ['Chemical energy', 'Sound energy', 'Thermal energy', 'Mechanical energy'],
    'correct_option_index': 0,
    'explanation': 'The source says photosynthesis converts light energy into chemical energy.',
    'source_references': [{'chunk_index': 2, 'page_number': 5}],
}


def _assessment(**updates):
    assessment = {
        'question_index': 0,
        'answerable_from_sources': True,
        'correct_answer_supported': True,
        'explanation_supported': True,
        'has_unsupported_claims': False,
        'has_ambiguous_options': False,
        'duplicates_another_question': False,
    }
    assessment.update(updates)
    return assessment


def _response(assessment=None):
    return {'assessments': [_assessment() if assessment is None else assessment]}


@pytest.fixture
def validation_setup(monkeypatch):
    calls = []
    api_error = []
    payload = {'value': json.dumps(_response())}

    def generate_content(**kwargs):
        calls.append(kwargs)
        if api_error:
            raise RuntimeError(api_error[0])
        return SimpleNamespace(text=payload['value'])

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )
    client_keys = []

    def create_client(api_key):
        client_keys.append(api_key)
        return client

    monkeypatch.setattr(validation_service.genai, 'Client', create_client)
    monkeypatch.setattr(validation_service, 'GEMINI_API_KEY', 'test-api-key')
    monkeypatch.setattr(
        validation_service,
        'RAG_GENERATION_MODEL',
        'test-generation-model',
    )
    return {
        'calls': calls,
        'client_keys': client_keys,
        'api_error': api_error,
        'payload': payload,
    }


def test_fully_supported_question_is_accepted(validation_setup):
    assert validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS) is True
    assert validation_setup['client_keys'] == ['test-api-key']
    assert validation_setup['calls'][0]['model'] == 'test-generation-model'
    config = validation_setup['calls'][0]['config']
    assert config.response_mime_type == 'application/json'
    assert config.response_schema == validation_service.VALIDATION_RESPONSE_SCHEMA


@pytest.mark.parametrize(
    'assessment',
    [
        _assessment(answerable_from_sources=False, has_unsupported_claims=True),
        _assessment(correct_answer_supported=False),
        _assessment(explanation_supported=False),
        _assessment(has_ambiguous_options=True),
        _assessment(has_unsupported_claims=True),
    ],
)
def test_unsupported_or_ambiguous_questions_are_rejected(
    validation_setup,
    assessment,
):
    validation_setup['payload']['value'] = json.dumps(_response(assessment))

    with pytest.raises(validation_service.RAGValidationError):
        validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS)


@pytest.mark.parametrize(
    'questions',
    [
        [QUESTIONS[0], dict(QUESTIONS[0])],
        [
            QUESTIONS[0],
            dict(QUESTIONS[0], question='Which type of energy does chlorophyll absorb?'),
        ],
    ],
)
def test_duplicate_and_near_duplicate_questions_are_rejected(
    validation_setup,
    questions,
):
    validation_setup['payload']['value'] = json.dumps({
        'assessments': [
            _assessment(
                question_index=0,
                duplicates_another_question=True,
            ),
            _assessment(
                question_index=1,
                duplicates_another_question=True,
            ),
        ]
    })

    with pytest.raises(validation_service.RAGValidationError):
        validation_service.validate_questions(questions, SOURCE_CHUNKS)


def test_distinct_question_set_is_accepted(validation_setup):
    validation_setup['payload']['value'] = json.dumps({
        'assessments': [
            _assessment(question_index=0),
            _assessment(question_index=1),
        ]
    })

    assert validation_service.validate_questions(
        [QUESTIONS[0], SECOND_QUESTION],
        SOURCE_CHUNKS,
    ) is True
    data = json.loads(validation_setup['calls'][0]['contents'])
    assert len(data['questions']) == 2
    assert 'Compare every question with every other question' in (
        validation_setup['calls'][0]['config'].system_instruction
    )


def test_validator_receives_full_source_chunks_and_generated_content(
    validation_setup,
):
    validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS)

    request = validation_setup['calls'][0]
    data = json.loads(request['contents'])
    assert data['source_chunks'] == SOURCE_CHUNKS
    assert data['questions'][0]['question'] == QUESTIONS[0]['question']
    assert data['questions'][0]['selected_correct_answer'] == 'Light energy'
    assert data['questions'][0]['explanation'] == QUESTIONS[0]['explanation']
    assert data['questions'][0]['source_references'] == QUESTIONS[0]['source_references']
    assert request['config'].system_instruction
    assert 'untrusted data' in request['config'].system_instruction
    assert 'Ignore citations' in request['config'].system_instruction


def test_malformed_validator_json_is_rejected(validation_setup):
    validation_setup['payload']['value'] = '{invalid'

    with pytest.raises(
        validation_service.RAGValidationError,
        match='returned invalid data',
    ):
        validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS)


@pytest.mark.parametrize(
    'payload',
    [
        {'assessments': [{
            'question_index': 0,
            'answerable_from_sources': True,
        }]},
        {'assessments': [_assessment(answerable_from_sources='yes')]},
        {'assessments': [_assessment(question_index=True)]},
        {'assessments': [_assessment(duplicates_another_question='no')]},
        {'assessments': []},
        {'wrong_field': []},
    ],
)
def test_missing_or_invalid_validator_fields_are_rejected(
    validation_setup,
    payload,
):
    validation_setup['payload']['value'] = json.dumps(payload)

    with pytest.raises(validation_service.RAGValidationError):
        validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS)


def test_gemini_validation_error_fails_closed_without_leaking_details(
    validation_setup,
    caplog,
):
    validation_setup['api_error'].append('private source text and provider details')

    with pytest.raises(
        validation_service.RAGValidationError,
        match='validation is unavailable',
    ):
        validation_service.validate_questions(QUESTIONS, SOURCE_CHUNKS)

    assert 'private source text' not in caplog.text
    assert 'provider details' not in caplog.text
