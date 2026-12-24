import json
import chromadb

from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ConfigDict


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_PATH = BASE_DIR / "data" / "knowledge.json"
CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "travel_knowledge"

EMBEDDING_MODEL = "text-embedding-3-small"

TOP_K = 3


def load_documents() -> list[dict]:
    """Завантажує документи з локальної бази знань."""

    with KNOWLEDGE_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:
        documents = json.load(file)

    if not isinstance(documents, list):
        raise ValueError(
            "База знань повинна містити список документів"
        )

    if not documents:
        raise ValueError("База знань порожня")

    return documents

@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """Створює та кешує клієнт embedding-моделі."""

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )

@lru_cache(maxsize=1)
def get_collection():
    """Створює або відкриває колекцію ChromaDB."""

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

def index_documents() -> int:
    """Індексує нові або змінені документи."""

    documents = load_documents()
    collection = get_collection()

    existing = collection.get(
        include=["documents", "metadatas"]
    )

    existing_documents = {
        document_id: {
            "content": content,
            "metadata": metadata
        }
        for document_id, content, metadata in zip(
            existing["ids"],
            existing["documents"],
            existing["metadatas"]
        )
    }

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        document_id = document["id"]
        content = document["content"]

        metadata = {
            "title": document["title"],
            "category": document["category"],
            "city": document["city"]
        }

        previous = existing_documents.get(document_id)

        if previous == {
            "content": content,
            "metadata": metadata
        }:
            continue

        ids.append(document_id)
        texts.append(content)
        metadatas.append(metadata)

    if not ids:
        return 0

    embeddings = get_embeddings().embed_documents(texts)

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(ids)

def retrieve_documents(
    query: str,
    top_k: int = TOP_K
) -> list[dict]:
    """Повертає найбільш релевантні документи."""

    query = query.strip()

    if not query:
        raise ValueError("Пошуковий запит не може бути порожнім")

    if top_k < 1:
        raise ValueError("top_k повинен бути більше 0")

    index_documents()

    collection = get_collection()
    total_documents = collection.count()

    if total_documents == 0:
        return []

    query_embedding = get_embeddings().embed_query(query)

    search_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_documents),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = []

    for document_id, content, metadata, distance in zip(
        search_results["ids"][0],
        search_results["documents"][0],
        search_results["metadatas"][0],
        search_results["distances"][0]
    ):
        documents.append({
            "id": document_id,
            "title": metadata["title"],
            "category": metadata["category"],
            "city": metadata["city"],
            "content": content,
            "distance": round(float(distance), 4)
        })

    return documents

class SearchKnowledgeInput(BaseModel):
    """Вхідні параметри пошуку в базі знань."""

    model_config = ConfigDict(
        str_strip_whitespace=True
    )

    query: str = Field(
        min_length=3,
        max_length=500,
        description=(
            "Пошуковий запит для отримання інформації "
            "з туристичної бази знань"
        )
    )

@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str) -> dict:
    """
    Шукає інформацію в туристичній базі знань.

    Використовуй для отримання інформації про:
    громадський транспорт, туристичні пам'ятки,
    планування подорожей, вибір готелів,
    правила бронювання, підготовку до перельоту
    та безпеку під час подорожей.

    Не використовуй для пошуку актуальних цін,
    конкретних готелів або авіарейсів.
    """

    documents = retrieve_documents(
        query=query,
        top_k=TOP_K
    )

    return {
        "query": query,
        "documents": documents,
        "total_found": len(documents),
        "source": "travel_knowledge",
        "data_type": "educational_knowledge"
    }

if __name__ == "__main__":

    documents = load_documents()

    print(f"Loaded documents: {len(documents)}")
    print(f"Indexed documents: {index_documents()}")

    collection = get_collection()

    print(f"Collection: {collection.name}")
    print(f"Total documents: {collection.count()}")

    query = "Як пересуватися громадським транспортом у Парижі?"

    result = search_knowledge.invoke({
        "query": query
    })

    print("\n" + "=" * 60)
    print("SEMANTIC SEARCH")
    print("=" * 60)

    print(f"\nQuery: {result['query']}")
    print(f"Total found: {result['total_found']}")

    for index, document in enumerate(
        result["documents"],
        start=1
    ):
        print(f"\nDocument {index}")
        print(f"ID: {document['id']}")
        print(f"Title: {document['title']}")
        print(f"Category: {document['category']}")
        print(f"City: {document['city']}")
        print(f"Distance: {document['distance']}")
        print(f"Content: {document['content']}")