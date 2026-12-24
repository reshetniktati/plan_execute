import pytest

from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
from langgraph.types import Command

import hitl
import persistence
import plan_execute

from schemas import Plan, ReplanDecision
from persistence import persistent_graph
from plan_execute import (
    create_initial_state,
    executor_node
)

from main import (
    resume_session,
    submit_human_decision
)

from schemas import HumanDecision

@pytest.fixture
def test_db(monkeypatch, tmp_path):
    """Створює ізольовану SQLite базу."""

    db_path = tmp_path / "test_hitl.db"

    monkeypatch.setattr(
        persistence,
        "DB_PATH",
        db_path
    )

    return db_path

@pytest.fixture
def config():
    """Створює конфігурацію тестової сесії."""

    return {
        "configurable": {
            "thread_id": "test-hitl"
        },
        "recursion_limit": 50
    }

@pytest.fixture
def mock_agent(monkeypatch):
    """Імітує відповіді LLM для бронювання."""

    mock_planner = MagicMock()

    mock_planner.invoke.return_value = Plan(
        goal="Забронювати Rome Inn на 3 ночі",
        steps=[
            "Викликати book_hotel для Rome Inn"
        ]
    )

    mock_executor = MagicMock()

    mock_executor.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "book_hotel",
            "args": {
                "city": "rome",
                "hotel_name": "Rome Inn",
                "nights": 3
            },
            "id": "call_booking_001"
        }]
    )

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="finish",
        reasoning="Виконання завершено"
    )

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="Тестова фінальна відповідь"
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

@pytest.fixture
def booking_spy(monkeypatch):
    """Відстежує фактичні виклики бронювання."""

    spy = MagicMock(
        wraps=hitl.book_hotel
    )

    monkeypatch.setattr(
        hitl,
        "book_hotel",
        spy
    )

    monkeypatch.setitem(
        plan_execute.tools_by_name,
        "book_hotel",
        spy
    )

    return spy

def start_booking(graph, config):
    """Запускає сценарій бронювання."""

    return graph.invoke(
        create_initial_state(
            "Забронюй Rome Inn у Римі на 3 ночі"
        ),
        config=config
    )


def test_booking_requires_approval(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє зупинку перед бронюванням."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        snapshot = graph.get_state(config)

        assert snapshot.next == ("human_approval",)

        assert snapshot.values["completed"] is False
        assert snapshot.values["booking_completed"] is False
        assert snapshot.values["current_step"] == 0
        assert snapshot.values["iteration_count"] == 0
        assert snapshot.values["results"] == []

        assert snapshot.values["pending_tool_call"] == {
            "name": "book_hotel",
            "args": {
                "city": "rome",
                "hotel_name": "Rome Inn",
                "nights": 3
            }
        }

        interrupts = [
            item
            for task in snapshot.tasks
            for item in task.interrupts
        ]

        assert len(interrupts) == 1

        payload = interrupts[0].value

        assert payload["type"] == "human_approval"
        assert payload["tool"] == "book_hotel"

        assert payload["allowed_actions"] == [
            "approve",
            "reject",
            "edit"
        ]

        booking_spy.invoke.assert_not_called()


def test_reject_booking(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє відхилення бронювання."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        graph.invoke(
            Command(resume={
                "action": "reject"
            }),
            config=config
        )

        snapshot = graph.get_state(config)
        state = snapshot.values

        assert state["completed"] is True
        assert state["booking_completed"] is False
        assert state["stop_reason"] == "human_rejected"
        assert state["pending_tool_call"] is None
        assert state["approved_booking_args"] is None
        assert snapshot.next == ()

        assert (
            "операцію відхилено"
            in state["results"][0]
        )

        booking_spy.invoke.assert_not_called()

        mock_agent["replanner"].invoke.assert_not_called()


def test_edit_booking(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє бронювання зі зміненими параметрами."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        graph.invoke(
            Command(resume={
                "action": "edit",
                "edited_args": {
                    "nights": 5
                }
            }),
            config=config
        )

        snapshot = graph.get_state(config)
        state = snapshot.values

        assert state["completed"] is True
        assert state["booking_completed"] is True
        assert state["stop_reason"] == "booking_completed"
        assert state["pending_tool_call"] is None
        assert state["replan_count"] == 0
        assert snapshot.next == ()

        assert state["approved_booking_args"] == {
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": 5
        }

        assert "confirmed" in state["results"][0]
        assert "350" in state["results"][0]

        booking_spy.invoke.assert_called_once_with({
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": 5
        })

        mock_agent["replanner"].invoke.assert_not_called()

@pytest.mark.parametrize(
    "nights",
    [0, -1, 31]
)
def test_edit_invalid_nights(
    test_db,
    config,
    mock_agent,
    booking_spy,
    nights
):
    """Перевіряє блокування невалідних параметрів."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        graph.invoke(
            Command(resume={
                "action": "edit",
                "edited_args": {
                    "nights": nights
                }
            }),
            config=config
        )

        snapshot = graph.get_state(config)
        state = snapshot.values

        assert state["completed"] is True
        assert state["booking_completed"] is False
        assert state["stop_reason"] == "human_approval_error"
        assert state["pending_tool_call"] is None
        assert state["approved_booking_args"] is None
        assert snapshot.next == ()

        assert "validation error" in state["results"][0]

        booking_spy.invoke.assert_not_called()


def test_edit_unknown_hotel(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє бізнес-валідацію готелю."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        graph.invoke(
            Command(resume={
                "action": "edit",
                "edited_args": {
                    "hotel_name": "Unknown Hotel"
                }
            }),
            config=config
        )

        snapshot = graph.get_state(config)
        state = snapshot.values

        assert state["completed"] is True
        assert state["booking_completed"] is False
        assert state["stop_reason"] == "human_approval_error"
        assert state["approved_booking_args"] is None
        assert snapshot.next == ()

        assert "не знайдено" in state["results"][0]

        booking_spy.invoke.assert_called_once()

def test_duplicate_booking_blocked(
    monkeypatch,
    mock_agent,
    booking_spy
):
    """Перевіряє блокування повторного бронювання."""

    state = create_initial_state(
        "Забронюй Rome Inn"
    )

    state["goal"] = "Забронювати Rome Inn"

    state["plan"] = [
        "Забронювати Rome Inn",
        "Повторно забронювати Rome Inn"
    ]

    state["current_step"] = 1
    state["iteration_count"] = 1
    state["booking_completed"] = True

    state["approved_booking_args"] = {
        "city": "rome",
        "hotel_name": "Rome Inn",
        "nights": 3
    }

    state["results"] = [
        "Крок 1: book_hotel: confirmed"
    ]

    result = executor_node(state)

    assert result["current_step"] == 2

    assert (
        "повторне бронювання заблоковано"
        in result["results"][-1]
    )

    assert result.get("pending_tool_call") is None

    booking_spy.invoke.assert_not_called()

def test_hitl_survives_reconnection(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє збереження HITL interrupt у SQLite."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        snapshot = graph.get_state(config)

        assert snapshot.next == ("human_approval",)

        pending_before = snapshot.values[
            "pending_tool_call"
        ]

        booking_spy.invoke.assert_not_called()

    # Закриваємо SQLite-з'єднання.
    # Створюємо новий граф із тією самою БД.

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        assert snapshot.next == ("human_approval",)

        assert (
            snapshot.values["pending_tool_call"]
            == pending_before
        )

        graph.invoke(
            Command(resume={
                "action": "approve"
            }),
            config=config
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["completed"] is True

        assert (
            snapshot.values["booking_completed"]
            is True
        )

        assert snapshot.next == ()

    booking_spy.invoke.assert_called_once()

    mock_agent["planner"].invoke.assert_called_once()
    mock_agent["executor"].invoke.assert_called_once()

def test_resume_cannot_bypass_hitl(
    test_db,
    config,
    mock_agent,
    booking_spy,
    capsys
):
    """Перевіряє неможливість обходу підтвердження."""

    with persistent_graph() as graph:

        start_booking(graph, config)

    resume_session("test-hitl")

    output = capsys.readouterr().out

    assert "Сесія очікує рішення користувача" in output

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        assert snapshot.next == ("human_approval",)

        assert snapshot.values["completed"] is False

    booking_spy.invoke.assert_not_called()

def test_repeated_approval_blocked(
    test_db,
    config,
    mock_agent,
    booking_spy,
    capsys
):
    """Перевіряє блокування повторного підтвердження."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        graph.invoke(
            Command(resume={
                "action": "approve"
            }),
            config=config
        )

        original_results = graph.get_state(
            config
        ).values["results"]

    submit_human_decision(
        "test-hitl",
        HumanDecision(action="approve")
    )

    output = capsys.readouterr().out

    assert (
        "Сесія не очікує підтвердження користувача"
        in output
    )

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        assert snapshot.values["completed"] is True

        assert (
            snapshot.values["results"]
            == original_results
        )

    booking_spy.invoke.assert_called_once()

def test_approve_booking(
    test_db,
    config,
    mock_agent,
    booking_spy
):
    """Перевіряє успішне підтвердження бронювання."""

    with persistent_graph() as graph:

        start_booking(graph, config)

        booking_spy.invoke.assert_not_called()

        graph.invoke(
            Command(resume={"action": "approve"}),
            config=config
        )

        snapshot = graph.get_state(config)
        state = snapshot.values

        assert state["completed"] is True
        assert state["booking_completed"] is True
        assert state["stop_reason"] == "booking_completed"
        assert state["pending_tool_call"] is None
        assert state["current_step"] == 1
        assert state["iteration_count"] == 1
        assert snapshot.next == ()

        assert state["approved_booking_args"] == {
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": 3
        }

        assert "confirmed" in state["results"][0]
        assert "210" in state["results"][0]

        booking_spy.invoke.assert_called_once_with({
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": 3
        })