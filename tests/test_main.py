import sys
import pytest

from unittest.mock import MagicMock

import main as cli

from schemas import HumanDecision

@pytest.fixture
def mock_commands(monkeypatch):
    """Ізолює CLI-команди від реального виконання агента."""

    commands = {
        "start_session": MagicMock(),
        "run_session": MagicMock(),
        "resume_session": MagicMock(),
        "inspect_session": MagicMock(),
        "submit_human_decision": MagicMock()
    }

    for name, mock in commands.items():
        monkeypatch.setattr(cli, name, mock)

    return commands

@pytest.fixture
def mock_graph(monkeypatch):
    """Імітує граф із SQLite checkpointer."""

    graph = MagicMock()

    context_manager = MagicMock()

    context_manager.__enter__.return_value = graph
    context_manager.__exit__.return_value = False

    factory = MagicMock(
        return_value=context_manager
    )

    monkeypatch.setattr(
        cli,
        "persistent_graph",
        factory
    )

    return graph

def create_snapshot(
    values=None,
    next_nodes=(),
    tasks=()
):
    """Створює тестовий snapshot стану агента."""

    snapshot = MagicMock()

    snapshot.values = (
        values if values is not None else {}
    )

    snapshot.next = next_nodes
    snapshot.tasks = tasks

    return snapshot

@pytest.mark.parametrize(
    "action, expected_command",
    [
        ("start", "start_session"),
        ("run", "run_session")
    ]
)
def test_query_commands(
    monkeypatch,
    mock_commands,
    action,
    expected_command
):
    """Перевіряє маршрутизацію start та run."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            action,
            "--thread-id",
            "test-001",
            "--query",
            "Розкажи про Париж"
        ]
    )

    cli.main()

    mock_commands[
        expected_command
    ].assert_called_once_with(
        "test-001",
        "Розкажи про Париж"
    )

@pytest.mark.parametrize(
    "action, expected_command",
    [
        ("resume", "resume_session"),
        ("inspect", "inspect_session")
    ]
)
def test_session_commands(
    monkeypatch,
    mock_commands,
    action,
    expected_command
):
    """Перевіряє маршрутизацію resume та inspect."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            action,
            "--thread-id",
            "test-001"
        ]
    )

    cli.main()

    mock_commands[
        expected_command
    ].assert_called_once_with("test-001")


@pytest.mark.parametrize(
    "action",
    ["approve", "reject"]
)
def test_human_decision_commands(
    monkeypatch,
    mock_commands,
    action
):
    """Перевіряє маршрутизацію HITL-команд."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            action,
            "--thread-id",
            "test-001"
        ]
    )

    cli.main()

    mock_commands[
        "submit_human_decision"
    ].assert_called_once_with(
        "test-001",
        HumanDecision(action=action)
    )

def test_edit_command(
    monkeypatch,
    mock_commands
):
    """Перевіряє обробку JSON-параметрів."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "edit",
            "--thread-id",
            "test-001",
            "--args",
            '{"nights": 5}'
        ]
    )

    cli.main()

    mock_commands[
        "submit_human_decision"
    ].assert_called_once_with(
        "test-001",
        HumanDecision(
            action="edit",
            edited_args={"nights": 5}
        )
    )

@pytest.mark.parametrize(
    "action",
    ["start", "run"]
)
def test_missing_query(
    monkeypatch,
    mock_commands,
    capsys,
    action
):
    """Перевіряє обов'язковий параметр query."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            action,
            "--thread-id",
            "test-001"
        ]
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2

    output = capsys.readouterr().err

    assert "--query is required" in output

def test_empty_query(
    monkeypatch,
    mock_commands
):
    """Перевіряє запит із пробілів."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "run",
            "--thread-id",
            "test-001",
            "--query",
            "   "
        ]
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2

    mock_commands[
        "run_session"
    ].assert_not_called()

def test_edit_missing_args(
    monkeypatch,
    mock_commands,
    capsys
):
    """Перевіряє обов'язковий параметр args."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "edit",
            "--thread-id",
            "test-001"
        ]
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2

    assert (
        "--args is required"
        in capsys.readouterr().err
    )

@pytest.mark.parametrize(
    "edited_args",
    [
        "invalid-json",
        "{",
        "{}",
        "null",
        "[]"
    ]
)
def test_invalid_edit_args(
    monkeypatch,
    mock_commands,
    edited_args
):
    """Перевіряє JSON та Pydantic-валідацію."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "edit",
            "--thread-id",
            "test-001",
            "--args",
            edited_args
        ]
    )

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2

    mock_commands[
        "submit_human_decision"
    ].assert_not_called()


def test_run_new_session(
    monkeypatch,
    mock_graph
):
    """Перевіряє запуск нової сесії."""

    mock_graph.get_state.return_value = (
        create_snapshot()
    )

    mock_print = MagicMock()

    monkeypatch.setattr(
        cli,
        "print_state",
        mock_print
    )

    cli.run_session(
        "test-001",
        "Розкажи про Париж"
    )

    mock_graph.invoke.assert_called_once()

    args = mock_graph.invoke.call_args

    initial_state = args.args[0]
    config = args.kwargs["config"]

    assert (
        initial_state["messages"][0].content
        == "Розкажи про Париж"
    )

    assert (
        config["configurable"]["thread_id"]
        == "test-001"
    )

    mock_print.assert_called_once()

def test_start_new_session(
    monkeypatch,
    mock_graph
):
    """Перевіряє запуск із checkpoint-паузою."""

    mock_graph.get_state.return_value = (
        create_snapshot()
    )

    monkeypatch.setattr(
        cli,
        "print_state",
        MagicMock()
    )

    cli.start_session(
        "test-001",
        "Розкажи про Париж"
    )

    cli.persistent_graph.assert_called_once_with(
        interrupt_after=["executor"]
    )

    mock_graph.invoke.assert_called_once()

@pytest.mark.parametrize(
    "action",
    ["start_session", "run_session"]
)
def test_existing_session(
    mock_graph,
    capsys,
    action
):
    """Перевіряє захист існуючої сесії."""

    mock_graph.get_state.return_value = (
        create_snapshot(
            values={"completed": False}
        )
    )

    command = getattr(cli, action)

    command(
        "test-001",
        "Новий запит"
    )

    assert (
        "Сесія вже існує"
        in capsys.readouterr().out
    )

    mock_graph.invoke.assert_not_called()

def test_resume_unknown_session(
    mock_graph,
    capsys
):
    """Перевіряє відсутню сесію."""

    mock_graph.get_state.return_value = (
        create_snapshot()
    )

    cli.resume_session("unknown")

    assert (
        "Сесію не знайдено"
        in capsys.readouterr().out
    )

    mock_graph.invoke.assert_not_called()

def test_resume_completed_session(
    monkeypatch,
    mock_graph,
    capsys
):
    """Перевіряє завершену сесію."""

    mock_graph.get_state.return_value = (
        create_snapshot(
            values={"completed": True},
            next_nodes=()
        )
    )

    monkeypatch.setattr(
        cli,
        "print_state",
        MagicMock()
    )

    cli.resume_session("test-001")

    assert (
        "Сесія вже завершена"
        in capsys.readouterr().out
    )

    mock_graph.invoke.assert_not_called()

def test_resume_pending_session(
    monkeypatch,
    mock_graph
):
    """Перевіряє продовження виконання."""

    mock_graph.get_state.return_value = (
        create_snapshot(
            values={"completed": False},
            next_nodes=("replanner",)
        )
    )

    monkeypatch.setattr(
        cli,
        "print_state",
        MagicMock()
    )

    cli.resume_session("test-001")

    mock_graph.invoke.assert_called_once_with(
        None,
        config=cli.create_config("test-001")
    )

def test_inspect_session(
    monkeypatch,
    mock_graph
):
    """Перевіряє перегляд стану сесії."""

    mock_print = MagicMock()

    monkeypatch.setattr(
        cli,
        "print_state",
        mock_print
    )

    cli.inspect_session("test-001")

    mock_print.assert_called_once_with(
        mock_graph,
        cli.create_config("test-001")
    )

    mock_graph.invoke.assert_not_called()