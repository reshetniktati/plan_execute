import pytest

from unittest.mock import MagicMock
from pydantic import ValidationError

import knowledge

from knowledge import (
    load_documents,
    index_documents,
    retrieve_documents,
    search_knowledge
)

def test_load_documents():
    """Перевіряє завантаження бази знань."""

    documents = load_documents()

    assert isinstance(documents, list)
    assert len(documents) >= 8


def test_document_structure():
    """Перевіряє структуру кожного документа."""

    documents = load_documents()

    required_fields = {
        "id",
        "title",
        "category",
        "city",
        "content"
    }

    for document in documents:
        assert required_fields.issubset(document.keys())
        assert document["content"].strip()
        assert document["title"].strip()


def test_document_ids_are_unique():
    """Перевіряє унікальність ідентифікаторів."""

    documents = load_documents()

    ids = [document["id"] for document in documents]

    assert len(ids) == len(set(ids))


def test_document_content_length():
    """Перевіряє наявність змістовного тексту."""

    documents = load_documents()

    for document in documents:
        assert len(document["content"].split()) >= 15

@pytest.fixture
def sample_document():
    """Тестовий документ бази знань."""

    return {
        "id": "test_001",
        "title": "Транспорт Парижа",
        "category": "transport",
        "city": "paris",
        "content": (
            "У Парижі доступні метро та автобуси. "
            "Для поїздок також використовують RER. "
            "Актуальні тарифи необхідно перевіряти."
        )
    }


@pytest.fixture
def mock_collection(monkeypatch):
    """Імітує колекцію ChromaDB."""

    collection = MagicMock()

    monkeypatch.setattr(
        knowledge,
        "get_collection",
        lambda: collection
    )

    return collection


@pytest.fixture
def mock_embeddings(monkeypatch):
    """Імітує OpenAI Embeddings."""

    embeddings = MagicMock()

    embeddings.embed_documents.return_value = [
        [0.1, 0.2, 0.3]
    ]

    embeddings.embed_query.return_value = [
        0.1, 0.2, 0.3
    ]

    monkeypatch.setattr(
        knowledge,
        "get_embeddings",
        lambda: embeddings
    )

    return embeddings

def test_index_new_document(
    monkeypatch,
    sample_document,
    mock_collection,
    mock_embeddings
):
    """Перевіряє індексацію нового документа."""

    monkeypatch.setattr(
        knowledge,
        "load_documents",
        lambda: [sample_document]
    )

    mock_collection.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": []
    }

    result = index_documents()

    assert result == 1

    mock_embeddings.embed_documents.assert_called_once()

    mock_collection.upsert.assert_called_once()


def test_skip_existing_document(
    monkeypatch,
    sample_document,
    mock_collection,
    mock_embeddings
):
    """Перевіряє пропуск незміненого документа."""

    monkeypatch.setattr(
        knowledge,
        "load_documents",
        lambda: [sample_document]
    )

    mock_collection.get.return_value = {
        "ids": [sample_document["id"]],
        "documents": [sample_document["content"]],
        "metadatas": [{
            "title": sample_document["title"],
            "category": sample_document["category"],
            "city": sample_document["city"]
        }]
    }

    result = index_documents()

    assert result == 0

    mock_embeddings.embed_documents.assert_not_called()

    mock_collection.upsert.assert_not_called()


def test_reindex_updated_document(
    monkeypatch,
    sample_document,
    mock_collection,
    mock_embeddings
):
    """Перевіряє оновлення зміненого документа."""

    monkeypatch.setattr(
        knowledge,
        "load_documents",
        lambda: [sample_document]
    )

    mock_collection.get.return_value = {
        "ids": [sample_document["id"]],
        "documents": ["Старий текст документа"],
        "metadatas": [{
            "title": sample_document["title"],
            "category": sample_document["category"],
            "city": sample_document["city"]
        }]
    }

    result = index_documents()

    assert result == 1

    mock_embeddings.embed_documents.assert_called_once()

    mock_collection.upsert.assert_called_once()

def test_retrieve_documents(
    monkeypatch,
    sample_document,
    mock_collection,
    mock_embeddings
):
    """Перевіряє отримання релевантних документів."""

    monkeypatch.setattr(
        knowledge,
        "index_documents",
        lambda: 0
    )

    mock_collection.count.return_value = 1

    mock_collection.query.return_value = {
        "ids": [[sample_document["id"]]],
        "documents": [[sample_document["content"]]],
        "metadatas": [[{
            "title": sample_document["title"],
            "category": sample_document["category"],
            "city": sample_document["city"]
        }]],
        "distances": [[0.123456]]
    }

    result = retrieve_documents(
        "Як пересуватися Парижем?"
    )

    assert len(result) == 1
    assert result[0]["id"] == "test_001"
    assert result[0]["city"] == "paris"
    assert result[0]["category"] == "transport"
    assert result[0]["distance"] == 0.1235

    mock_embeddings.embed_query.assert_called_once_with(
        "Як пересуватися Парижем?"
    )

    mock_collection.query.assert_called_once()


def test_retrieve_top_k(
    monkeypatch,
    mock_collection,
    mock_embeddings
):
    """Перевіряє передачу top_k до ChromaDB."""

    monkeypatch.setattr(
        knowledge,
        "index_documents",
        lambda: 0
    )

    mock_collection.count.return_value = 12

    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

    retrieve_documents(
        "Транспорт Парижа",
        top_k=3
    )

    call_args = mock_collection.query.call_args.kwargs

    assert call_args["n_results"] == 3


def test_retrieve_fewer_documents_than_top_k(
    monkeypatch,
    mock_collection,
    mock_embeddings
):
    """Перевіряє обмеження за розміром колекції."""

    monkeypatch.setattr(
        knowledge,
        "index_documents",
        lambda: 0
    )

    mock_collection.count.return_value = 2

    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

    retrieve_documents(
        "Транспорт Парижа",
        top_k=3
    )

    call_args = mock_collection.query.call_args.kwargs

    assert call_args["n_results"] == 2

@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k):
    """Перевіряє валідацію кількості результатів."""

    with pytest.raises(ValueError):
        retrieve_documents(
            "Транспорт Парижа",
            top_k=top_k
        )

def test_search_knowledge_tool(
    monkeypatch,
    sample_document
):
    """Перевіряє результат RAG-інструмента."""

    documents = [{
        **sample_document,
        "distance": 0.15
    }]

    mock_retrieve = MagicMock(
        return_value=documents
    )

    monkeypatch.setattr(
        knowledge,
        "retrieve_documents",
        mock_retrieve
    )

    result = search_knowledge.invoke({
        "query": "Транспорт Парижа"
    })

    assert result["query"] == "Транспорт Парижа"
    assert result["total_found"] == 1
    assert result["documents"] == documents
    assert result["source"] == "travel_knowledge"
    assert result["data_type"] == "educational_knowledge"

    mock_retrieve.assert_called_once()


@pytest.mark.parametrize(
    "query",
    ["", " ", "ab", "a" * 501]
)
def test_search_knowledge_invalid_query(query):
    """Перевіряє валідацію пошукового запиту."""

    with pytest.raises(ValidationError):
        search_knowledge.invoke({
            "query": query
        })