import argparse
from config import MAX_ITERATIONS
from persistence import persistent_graph
from plan_execute import create_initial_state
import json
from langgraph.types import Command
from schemas import HumanDecision


def create_config(thread_id: str) -> dict:
    """Створює конфігурацію окремої сесії."""

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": MAX_ITERATIONS * 2 + 5
    }


def print_state(graph, config: dict) -> None:
    """Виводить поточний збережений стан агента."""

    snapshot = graph.get_state(config)
    state = snapshot.values

    if not state:
        print("Сесію не знайдено.")
        return

    interrupts = get_pending_interrupts(snapshot)

    print("\n" + "=" * 60)
    print("AGENT STATE")
    print("=" * 60)

    print(f"Goal: {state.get('goal')}")
    print(f"Current step: {state.get('current_step')}")
    print(f"Iterations: {state.get('iteration_count')}")
    print(f"Replans: {state.get('replan_count')}")
    print(f"Completed: {state.get('completed')}")
    print(f"Stop reason: {state.get('stop_reason')}")
    print(f"Next nodes: {snapshot.next}")
    print(f"RAG calls: {state.get('rag_call_count', 0)}")

    print("\nResults:")

    for result in state.get("results", []):
        print(result)

    if state.get("final_answer"):
        print("\nFinal answer:")
        print(state["final_answer"])

    for item in interrupts:
        print("\n" + "=" * 60)
        print("HUMAN APPROVAL REQUIRED")
        print("=" * 60)

        print(
            json.dumps(
                item.value,
                ensure_ascii=False,
                indent=2
            )
        )

        print("\nAvailable actions:")
        print("approve / reject / edit")
        

def start_session(thread_id: str, query: str) -> None:
    """Запускає нову сесію та призупиняє після Executor."""

    config = create_config(thread_id)

    with persistent_graph(
        interrupt_after=["executor"]
    ) as graph:

        if graph.get_state(config).values:
            print("Сесія вже існує. Використайте resume.")
            return

        graph.invoke(
            create_initial_state(query),
            config=config
        )

        print("\nSession paused.")
        print_state(graph, config)


def resume_session(thread_id: str) -> None:
    """Відновлює виконання зі звичайного checkpoint."""

    config = create_config(thread_id)

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        if not snapshot.values:
            print("Сесію не знайдено.")
            return

        if not snapshot.next:
            print("Сесія вже завершена.")
            print_state(graph, config)
            return

        if get_pending_interrupts(snapshot):
            print(
                "Сесія очікує рішення користувача. "
                "Використайте approve, reject або edit."
            )

            print_state(graph, config)
            return

        graph.invoke(None, config=config)

        print("\nSession resumed.")
        print_state(graph, config)


def inspect_session(thread_id: str) -> None:
    """Переглядає стан без продовження виконання."""

    config = create_config(thread_id)

    with persistent_graph() as graph:
        print_state(graph, config)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plan-and-Execute Travel Assistant"
        )
    )

    parser.add_argument(
        "action",
        choices=[
            "start",
            "run",
            "resume",
            "inspect",
            "approve",
            "reject",
            "edit"
        ]
    )

    parser.add_argument(
        "--thread-id",
        required=True
    )

    parser.add_argument(
        "--query",
        type=str
    )

    parser.add_argument(
        "--args",
        type=str,
        help="Оновлені параметри у форматі JSON"
    )

    args = parser.parse_args()

    if args.action in {"start", "run"}:

        if not args.query or not args.query.strip():
            parser.error(
                "--query is required for start/run"
            )

        if args.action == "start":
            start_session(
                args.thread_id,
                args.query
            )

        else:
            run_session(
                args.thread_id,
                args.query
            )

    elif args.action == "resume":
        resume_session(args.thread_id)

    elif args.action == "inspect":
        inspect_session(args.thread_id)

    elif args.action in {"approve", "reject"}:

        decision = HumanDecision(
            action=args.action
        )

        submit_human_decision(
            args.thread_id,
            decision
        )

    elif args.action == "edit":

        if not args.args:
            parser.error(
                "--args is required for edit"
            )

        try:
            edited_args = json.loads(args.args)

            decision = HumanDecision(
                action="edit",
                edited_args=edited_args
            )

        except ValueError as error:
            parser.error(str(error))

        submit_human_decision(
            args.thread_id,
            decision
        )

def get_pending_interrupts(snapshot) -> list:
    """Повертає активні динамічні interrupts."""

    return [
        item
        for task in snapshot.tasks
        for item in task.interrupts
    ]

def run_session(
    thread_id: str,
    query: str
) -> None:
    """Запускає агента до завершення або HITL interrupt."""

    config = create_config(thread_id)

    with persistent_graph() as graph:

        if graph.get_state(config).values:
            print(
                "Сесія вже існує. "
                "Використайте inspect або resume."
            )
            return

        graph.invoke(
            create_initial_state(query),
            config=config
        )

        print_state(graph, config)

def submit_human_decision(
    thread_id: str,
    decision: HumanDecision
) -> None:
    """Передає рішення користувача призупиненому графу."""

    config = create_config(thread_id)

    with persistent_graph() as graph:

        snapshot = graph.get_state(config)

        if not snapshot.values:
            print("Сесію не знайдено.")
            return

        interrupts = get_pending_interrupts(snapshot)

        if not interrupts:
            print(
                "Сесія не очікує "
                "підтвердження користувача."
            )
            return

        if not snapshot.values.get("pending_tool_call"):
            print(
                "Відсутня операція "
                "для підтвердження."
            )
            return

        graph.invoke(
            Command(
                resume=decision.model_dump(
                    exclude_none=True
                )
            ),
            config=config
        )

        print("\nHuman decision submitted.")
        print_state(graph, config)


if __name__ == "__main__":
    main()