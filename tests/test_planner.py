import pytest

from unittest.mock import MagicMock
from langchain_core.messages import AIMessage

import plan_execute

from schemas import Plan, ReplanDecision

from plan_execute import (
    create_initial_state,
    planner_node,
    executor_node,
    replanner_node,
    route_after_executor,
    route_after_replanner
)

@pytest.fixture
def agent_state():
    """Створює початковий стан агента."""

    state = create_initial_state(
        "Сплануй подорож до Парижа"
    )

    state["goal"] = "Спланувати подорож до Парижа"

    state["plan"] = [
        "Отримати інформацію про Париж",
        "Знайти готелі у Парижі"
    ]

    return state


@pytest.fixture
def mock_finalizer(monkeypatch):
    """Імітує формування фінальної відповіді."""

    def finalize(state, stop_reason):
        return {
            "completed": True,
            "stop_reason": stop_reason,
            "final_answer": "Тестова фінальна відповідь",
            "messages": [
                AIMessage(
                    content="Тестова фінальна відповідь"
                )
            ]
        }

    mock = MagicMock(side_effect=finalize)

    monkeypatch.setattr(
        plan_execute,
        "finalize_response",
        mock
    )

    return mock

def test_create_initial_state():
    """Перевіряє початкові значення стану."""

    state = create_initial_state(
        "Подорож до Парижа",
        max_iterations=10
    )

    assert state["goal"] == ""
    assert state["plan"] == []
    assert state["results"] == []
    assert state["current_step"] == 0
    assert state["iteration_count"] == 0
    assert state["replan_count"] == 0
    assert state["rag_call_count"] == 0
    assert state["max_iterations"] == 10
    assert state["completed"] is False
    assert state["final_answer"] is None
    assert state["stop_reason"] is None
    assert state["pending_tool_call"] is None
    assert state["booking_completed"] is False
    assert state["approved_booking_args"] is None

    assert len(state["messages"]) == 1

    assert (
        state["messages"][0].content
        == "Подорож до Парижа"
    )


def test_planner_node(monkeypatch):
    """Перевіряє формування плану."""

    state = create_initial_state(
        "Знайди готелі у Парижі"
    )

    mock_planner = MagicMock()

    mock_planner.invoke.return_value = Plan(
        goal="Знайти готелі у Парижі",
        steps=[
            "Отримати інформацію про Париж",
            "Викликати search_hotels"
        ]
    )

    monkeypatch.setattr(
        plan_execute,
        "planner_llm",
        mock_planner
    )

    result = planner_node(state)

    assert result["goal"] == "Знайти готелі у Парижі"

    assert result["plan"] == [
        "Отримати інформацію про Париж",
        "Викликати search_hotels"
    ]

    assert result["current_step"] == 0
    assert result["results"] == []
    assert result["completed"] is False
    assert result["iteration_count"] == 0
    assert result["replan_count"] == 0
    assert result["rag_call_count"] == 0

    mock_planner.invoke.assert_called_once()

def test_executor_success(
    monkeypatch,
    agent_state
):
    """Перевіряє виконання одного кроку плану."""

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "get_destination_info",
            "args": {"city": "paris"},
            "id": "call_001"
        }]
    )

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    result = executor_node(agent_state)

    assert result["current_step"] == 1
    assert result["iteration_count"] == 1
    assert len(result["results"]) == 1

    assert "get_destination_info" in result["results"][0]
    assert "Paris" in result["results"][0]
    assert "France" in result["results"][0]

    mock_llm.invoke.assert_called_once()


def test_executor_preserves_results(
    monkeypatch,
    agent_state
):
    """Перевіряє збереження попередніх результатів."""

    agent_state["current_step"] = 1

    agent_state["results"] = [
        "Крок 1: інформацію про Париж отримано"
    ]

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "search_hotels",
            "args": {"city": "paris"},
            "id": "call_002"
        }]
    )

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    result = executor_node(agent_state)

    assert result["current_step"] == 2
    assert len(result["results"]) == 2

    assert (
        result["results"][0]
        == agent_state["results"][0]
    )

    assert "search_hotels" in result["results"][1]

def test_executor_max_iterations(
    monkeypatch,
    agent_state
):
    """Перевіряє обмеження кількості ітерацій."""

    agent_state["max_iterations"] = 3
    agent_state["iteration_count"] = 3

    mock_llm = MagicMock()

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    result = executor_node(agent_state)

    assert result["completed"] is True
    assert result["stop_reason"] == "max_iterations"

    mock_llm.invoke.assert_not_called()

def test_executor_no_remaining_steps(
    monkeypatch,
    agent_state
):
    """Перевіряє завершення виконання плану."""

    agent_state["current_step"] = len(
        agent_state["plan"]
    )

    mock_llm = MagicMock()

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    result = executor_node(agent_state)

    assert result["completed"] is True

    mock_llm.invoke.assert_not_called()

def test_executor_unknown_tool(
    monkeypatch,
    agent_state
):
    """Перевіряє обробку невідомого інструмента."""

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "unknown_tool",
            "args": {},
            "id": "call_unknown"
        }]
    )

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    result = executor_node(agent_state)

    assert result["current_step"] == 1

    assert (
        "Невідомий інструмент"
        in result["results"][0]
    )


def test_executor_rag_call(
    monkeypatch,
    agent_state
):
    """Перевіряє дозволений виклик RAG."""

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "search_knowledge",
            "args": {
                "query": "Транспорт Парижа"
            },
            "id": "call_rag_001"
        }]
    )

    mock_tool = MagicMock()

    mock_tool.invoke.return_value = {
        "documents": [],
        "total_found": 0
    }

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    monkeypatch.setitem(
        plan_execute.tools_by_name,
        "search_knowledge",
        mock_tool
    )

    monkeypatch.setattr(
        plan_execute,
        "MAX_RAG_CALLS",
        2
    )

    result = executor_node(agent_state)

    assert result["rag_call_count"] == 1

    mock_tool.invoke.assert_called_once_with({
        "query": "Транспорт Парижа"
    })


def test_executor_rag_limit(
    monkeypatch,
    agent_state
):
    """Перевіряє блокування надлишкового RAG-виклику."""

    monkeypatch.setattr(
        plan_execute,
        "MAX_RAG_CALLS",
        2
    )

    agent_state["rag_call_count"] = 2

    mock_llm = MagicMock()

    mock_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            "name": "search_knowledge",
            "args": {
                "query": "Транспорт Парижа"
            },
            "id": "call_rag_003"
        }]
    )

    mock_tool = MagicMock()

    monkeypatch.setattr(
        plan_execute,
        "llm_with_tools",
        mock_llm
    )

    monkeypatch.setitem(
        plan_execute.tools_by_name,
        "search_knowledge",
        mock_tool
    )

    result = executor_node(agent_state)

    assert result["rag_call_count"] == 2

    assert (
        "RAG guardrail"
        in result["results"][-1]
    )

    mock_tool.invoke.assert_not_called()

def test_replanner_continue(
    monkeypatch,
    agent_state
):
    """Перевіряє продовження виконання плану."""

    agent_state["current_step"] = 1

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="continue",
        reasoning="Потрібно знайти готелі"
    )

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert "plan" not in result
    assert "completed" not in result
    assert "messages" in result

    mock_replanner.invoke.assert_called_once()

def test_replanner_updates_remaining_steps(
    monkeypatch,
    agent_state
):
    """Перевіряє оновлення залишкових кроків."""

    agent_state["current_step"] = 1

    agent_state["results"] = [
        "Крок 1: інформацію отримано"
    ]

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="replan",
        updated_steps=[
            "Знайти бюджетні готелі",
            "Розрахувати бюджет"
        ],
        reasoning="Необхідно уточнити бюджет"
    )

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert result["plan"] == [
        "Отримати інформацію про Париж",
        "Знайти бюджетні готелі",
        "Розрахувати бюджет"
    ]

    assert result["replan_count"] == 1

    assert "results" not in result
    assert "current_step" not in result

def test_replanner_finish(
    monkeypatch,
    agent_state,
    mock_finalizer
):
    """Перевіряє завершення виконання."""

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="finish",
        reasoning="Ціль досягнута"
    )

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert result["completed"] is True

    assert (
        result["stop_reason"]
        == "replanner_finish"
    )

    mock_finalizer.assert_called_once_with(
        agent_state,
        "replanner_finish"
    )

def test_replanner_max_replans(
    monkeypatch,
    agent_state,
    mock_finalizer
):
    """Перевіряє обмеження перепланувань."""

    monkeypatch.setattr(
        plan_execute,
        "MAX_REPLANS",
        3
    )

    agent_state["replan_count"] = 3

    mock_replanner = MagicMock()

    mock_replanner.invoke.return_value = ReplanDecision(
        action="replan",
        updated_steps=["Повторити пошук"],
        reasoning="Потрібні додаткові дані"
    )

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert result["completed"] is True
    assert result["stop_reason"] == "max_replans"

    mock_finalizer.assert_called_once_with(
        agent_state,
        "max_replans"
    )

def test_replanner_after_human_rejection(
    monkeypatch,
    agent_state,
    mock_finalizer
):
    """Перевіряє завершення після відмови користувача."""

    agent_state["completed"] = True
    agent_state["stop_reason"] = "human_rejected"

    mock_replanner = MagicMock()

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert result["completed"] is True
    assert result["stop_reason"] == "human_rejected"

    mock_replanner.invoke.assert_not_called()

    mock_finalizer.assert_called_once_with(
        agent_state,
        "human_rejected"
    )

def test_replanner_after_successful_booking(
    monkeypatch,
    agent_state,
    mock_finalizer
):
    """Перевіряє завершення без повторного бронювання."""

    agent_state["booking_completed"] = True

    agent_state["approved_booking_args"] = {
        "city": "rome",
        "hotel_name": "Rome Inn",
        "nights": 5
    }

    agent_state["current_step"] = len(
        agent_state["plan"]
    )

    mock_replanner = MagicMock()

    monkeypatch.setattr(
        plan_execute,
        "replanner_llm",
        mock_replanner
    )

    result = replanner_node(agent_state)

    assert result["completed"] is True
    assert result["stop_reason"] == "booking_completed"

    mock_replanner.invoke.assert_not_called()


@pytest.mark.parametrize(
    "completed, expected_route",
    [
        (True, "end"),
        (False, "executor")
    ]
)
def test_route_after_replanner(
    agent_state,
    completed,
    expected_route
):
    """Перевіряє маршрутизацію після Replanner."""

    agent_state["completed"] = completed

    assert (
        route_after_replanner(agent_state)
        == expected_route
    )


def test_route_after_executor_safe_tool(agent_state):
    """Перевіряє маршрут для безпечної операції."""

    agent_state["pending_tool_call"] = None

    assert (
        route_after_executor(agent_state)
        == "replanner"
    )


def test_route_after_executor_risky_tool(agent_state):
    """Перевіряє маршрут до Human Approval."""

    agent_state["pending_tool_call"] = {
        "name": "book_hotel",
        "args": {
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": 3
        }
    }

    assert (
        route_after_executor(agent_state)
        == "human_approval"
    )

    