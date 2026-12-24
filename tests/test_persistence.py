import pytest

from unittest.mock import MagicMock
from langchain_core.messages import AIMessage

import persistence
import plan_execute

from schemas import Plan, ReplanDecision
from persistence import persistent_graph
from plan_execute import create_initial_state

@pytest.fixture
def test_db(monkeypatch, tmp_path):
    """Створює ізольовану тестову базу даних."""

    db_path = tmp_path / "test_agent_state.db"

    monkeypatch.setattr(
        persistence,
        "DB_PATH",
        db_path
    )

    return db_path

@pytest.fixture
def mock_agent(monkeypatch):
    """Імітує відповіді моделей агента."""

    mock_planner = MagicMock()

    mock_planner.invoke.return_value = Plan(
        goal="Отримати інформацію про Париж",
        steps=[
            "Викликати get_destination_info для Парижа"
        ]
    )

    mock_executor = MagicMock()

    mock_executor.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "get_destination_info",
            "args": {"city": "paris"},
            "id": "call_persistence_001"
        }]
    )

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="finish",
        reasoning="Ціль досягнута"
    )

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="Париж — столиця Франції."
    )

    monkeypatch.setattr(
        plan_execute,
        "planner_llm",
        mock_planner
    )

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_executor
    )

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    monkeypatch.setattr(
        plan_execute,
        "llm",
        mock_llm
    )

    return {
        "planner": mock_planner,
        "executor": mock_executor,
        "replanner": mock_replanner,
        "llm": mock_llm
    }

def create_test_config(thread_id: str) -> dict:
    """Створює конфігурацію тестової сесії."""

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 50
    }

def test_database_created(test_db):
    """Перевіряє створення SQLite бази даних."""

    with persistent_graph() as graph:
        assert graph is not None

    assert test_db.exists()
    assert test_db.is_file()

def test_state_is_persisted(
    test_db,
    mock_agent
):
    """Перевіряє збереження стану після виконання."""

    config = create_test_config("test-001")

    with persistent_graph() as graph:
        graph.invoke(
            create_initial_state(
                "Розкажи про Париж"
            ),
            config=config
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["completed"] is True
        assert snapshot.values["current_step"] == 1
        assert snapshot.values["iteration_count"] == 1
        assert len(snapshot.values["results"]) == 1
        assert snapshot.next == ()

        assert (
            snapshot.values["final_answer"]
            == "Париж — столиця Франції."
        )

def test_state_survives_reconnection(
    test_db,
    mock_agent
):
    """Перевіряє збереження стану після закриття БД."""

    config = create_test_config("test-002")

    with persistent_graph() as graph:
        graph.invoke(
            create_initial_state(
                "Розкажи про Париж"
            ),
            config=config
        )

        original_state = graph.get_state(config).values

    # Попереднє SQLite-з'єднання вже закрито.
    # Створюємо новий граф та нове з'єднання.

    with persistent_graph() as graph:
        restored_state = graph.get_state(config).values

        assert restored_state == original_state
        assert restored_state["completed"] is True

def test_resume_interrupted_execution(
    test_db,
    mock_agent
):
    """Перевіряє продовження перерваного виконання."""

    config = create_test_config("test-003")

    with persistent_graph(
        interrupt_after=["executor"]
    ) as graph:

        graph.invoke(
            create_initial_state(
                "Розкажи про Париж"
            ),
            config=config
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["completed"] is False
        assert snapshot.values["current_step"] == 1
        assert snapshot.values["iteration_count"] == 1
        assert snapshot.next == ("replanner",)

        previous_results = snapshot.values["results"]

    # Відновлюємо граф із тієї самої бази даних.

    with persistent_graph() as graph:

        graph.invoke(
            None,
            config=config
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["completed"] is True
        assert snapshot.values["current_step"] == 1
        assert snapshot.values["iteration_count"] == 1
        assert snapshot.next == ()

        assert (
            snapshot.values["results"]
            == previous_results
        )

    mock_agent["planner"].invoke.assert_called_once()
    mock_agent["executor"].invoke.assert_called_once()
    mock_agent["replanner"].invoke.assert_called_once()

def test_thread_isolation(
    test_db,
    mock_agent
):
    """Перевіряє незалежність різних сесій."""

    config_a = create_test_config("thread-a")
    config_b = create_test_config("thread-b")

    with persistent_graph() as graph:

        graph.invoke(
            create_initial_state(
                "Запит користувача A"
            ),
            config=config_a
        )

        state_a_before = graph.get_state(
            config_a
        ).values

        graph.invoke(
            create_initial_state(
                "Запит користувача B"
            ),
            config=config_b
        )

        state_a_after = graph.get_state(
            config_a
        ).values

        state_b = graph.get_state(
            config_b
        ).values

        assert state_a_before == state_a_after

        assert (
            state_a_after["messages"][0].content
            == "Запит користувача A"
        )

        assert (
            state_b["messages"][0].content
            == "Запит користувача B"
        )

        assert state_a_after["completed"] is True
        assert state_b["completed"] is True

def test_unknown_thread(test_db):
    """Перевіряє отримання неіснуючої сесії."""

    config = create_test_config(
        "unknown-thread"
    )

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        assert not snapshot.values
        assert snapshot.next == ()

def test_checkpoint_history(
    test_db,
    mock_agent
):
    """Перевіряє збереження історії станів."""

    config = create_test_config("test-history")

    with persistent_graph() as graph:

        graph.invoke(
            create_initial_state(
                "Розкажи про Париж"
            ),
            config=config
        )

        history = list(
            graph.get_state_history(config)
        )

        assert len(history) > 1

        assert history[0].values["completed"] is True

        assert any(
            snapshot.values.get("completed") is False
            for snapshot in history
        )