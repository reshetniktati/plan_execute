import sqlite3

from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from plan_execute import build_graph


DB_PATH = Path(__file__).resolve().parent / "agent_state.db"


@contextmanager
def persistent_graph(
    interrupt_after: list[str] | None = None
):
    """Створює граф зі збереженням стану в SQLite."""

    connection = sqlite3.connect(
        str(DB_PATH),
        check_same_thread=False
    )

    try:
        checkpointer = SqliteSaver(connection)

        graph = build_graph(
            checkpointer=checkpointer,
            interrupt_after=interrupt_after
        )

        yield graph

    finally:
        connection.close()


if __name__ == "__main__":

    with persistent_graph() as graph:
        print("Persistent graph: OK")
        print(f"Database path: {DB_PATH}")