from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)
from langgraph.graph import StateGraph, START, END

from schemas import PlanExecuteState
import json

from config import (
    llm,
    planner_llm,
    replanner_llm,
    PLANNER_PROMPT,
    EXECUTOR_PROMPT,
    REPLANNER_PROMPT,
    MAX_ITERATIONS,
    MAX_REPLANS,
    SYSTEM_PROMPT,
    MAX_RAG_CALLS
)

from tools import (
    TOOLS,
    BookHotelInput
)
from typing import Literal
from hitl import (
    RISKY_TOOLS,
    human_approval_node
)

llm_with_tools = llm.bind_tools(
    TOOLS,
    parallel_tool_calls=False,
    tool_choice="required"
)

tools_by_name = {
    tool.name: tool for tool in TOOLS
}

tools_description = json.dumps(
    [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.args
        }
        for tool in TOOLS
    ],
    ensure_ascii=False,
    indent=2
)

def planner_node(state: PlanExecuteState) -> dict:
    """Генерує структурований план виконання задачі."""

    prompt = (
        f"{PLANNER_PROMPT}\n\n"
        f"Доступні інструменти та їх параметри:\n"
        f"{tools_description}"
    )

    response = planner_llm.invoke([
        SystemMessage(content=prompt),
        *state["messages"]
    ])

    return {
        "goal": response.goal,
        "plan": response.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "iteration_count": 0,
        "replan_count": 0,
        "messages": [
            AIMessage(
                content=f"Сформовано план: {response.steps}"
            )
        ],
        "rag_call_count": 0,
        "pending_tool_call": None,
        "booking_completed": False,
        "approved_booking_args": None,
    }

def create_initial_state(
    query: str,
    max_iterations: int = MAX_ITERATIONS
) -> PlanExecuteState:
    """Створює початковий стан агента."""

    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "replan_count": 0,
        "final_answer": None,
        "stop_reason": None,
        "rag_call_count": 0,
        "pending_tool_call": None,
        "booking_completed": False,
        "approved_booking_args": None,
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує один поточний крок плану."""

    step_index = state["current_step"]
    plan = state["plan"]
    rag_call_count = state.get("rag_call_count", 0)

    if state["iteration_count"] >= state["max_iterations"]:
        return {
            "completed": True,
            "stop_reason": "max_iterations"
        }

    if step_index >= len(plan):
        return {"completed": True}

    current_step = plan[step_index]

    prompt = (
        f"Головна ціль: {state['goal']}\n"
        f"Поточний крок: {current_step}\n"
        f"Попередні результати: {state['results']}\n"
        f"RAG-виклики: {rag_call_count}/{MAX_RAG_CALLS}"
    )

    response = llm_with_tools.invoke([
        SystemMessage(content=EXECUTOR_PROMPT),
        HumanMessage(content=prompt)
    ])

    result = response.text

    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        tool = tools_by_name.get(tool_name)

        if tool is None:
            result = f"Невідомий інструмент: {tool_name}"

        elif (
            tool_name == "book_hotel"
            and state.get("booking_completed", False)
        ):
            result = (
                "Booking guardrail: "
                "повторне бронювання заблоковано. "
                "Готель вже заброньовано."
            )

        elif tool_name in RISKY_TOOLS:

            try:
                validated_args = BookHotelInput.model_validate(
                    tool_args
                )

                return {
                    "pending_tool_call": {
                        "name": tool_name,
                        "args": validated_args.model_dump()
                    },
                    "messages": [
                        AIMessage(
                            content=(
                                f"Інструмент {tool_name} "
                                "очікує підтвердження"
                            )
                        )
                    ]
                }

            except Exception as error:
                result = (
                    f"Некоректні параметри "
                    f"{tool_name}: {error}"
                )

        elif (
            tool_name == "search_knowledge"
            and rag_call_count >= MAX_RAG_CALLS
        ):
            result = (
                "RAG guardrail: досягнуто ліміт "
                "викликів search_knowledge. "
                "Використай вже отримані документи."
            )

        else:

            if tool_name == "search_knowledge":
                rag_call_count += 1

            try:
                tool_result = tool.invoke(tool_args)
                result = f"{tool_name}: {tool_result}"

            except Exception as error:
                result = f"Помилка {tool_name}: {error}"

    step_result = f"Крок {step_index + 1}: {result}"

    return {
        "current_step": step_index + 1,
        "iteration_count": state["iteration_count"] + 1,
        "rag_call_count": rag_call_count,
        "results": [
            *state["results"],
            step_result
        ],
        "messages": [
            AIMessage(content=step_result)
        ]
    }


def finalize_response(
    state: PlanExecuteState,
    stop_reason: str
) -> dict:
    """Формує фінальну відповідь агента."""

    prompt = (
        f"Головна ціль: {state['goal']}\n"
        f"Отримані результати: {state['results']}\n"
        f"Причина завершення: {stop_reason}\n\n"
        "Сформуй структуровану фінальну відповідь.\n"
        "Використовуй лише отримані дані.\n"
        "Не вигадуй відсутню інформацію.\n"
        "Якщо ціль не досягнута, поясни причину.\n"
        "Якщо бюджет розраховано, покажи його складові.\n"
        "Повідом, що дані є навчальними mock-даними."
        f"Підтверджені параметри бронювання: "
        f"{state.get('approved_booking_args')}\n"
        "Якщо користувач змінив параметри через HITL, "
        "вважай підтверджені параметри актуальними. "
        "Вони мають пріоритет над початковою ціллю.\n"
        f"Бронювання успішно виконано: "

        f"{state.get('booking_completed', False)}\n"
        "Якщо користувач змінив параметри через HITL, "
        "ці зміни є новими вимогами користувача, "
        "а не відхиленням від цілі.\n"
        "Якщо бронювання успішно виконано "
        "з підтвердженими параметрами, "
        "вважай операцію бронювання повністю виконаною.\n"
        "Не вважай зміну параметрів через HITL "
        "причиною часткового досягнення цілі.\n"
        "Якщо залишилися інші невиконані вимоги, "
        "зазнач їх окремо.\n"
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ])

    return {
        "completed": True,
        "stop_reason": stop_reason,
        "final_answer": response.text,
        "messages": [
            AIMessage(content=response.text)
        ]
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """Аналізує результати та визначає подальші дії."""

    if state["completed"]:
        return finalize_response(
            state,
            state["stop_reason"] or "completed"
        )

    if state["iteration_count"] >= state["max_iterations"]:
        return finalize_response(
            state,
            "max_iterations"
        )

    if (
    state.get("booking_completed", False)
        and state["current_step"] >= len(state["plan"])
    ):
        return finalize_response(
            state,
            "booking_completed"
        )

    current_step = state["current_step"]

    completed_steps = state["plan"][:current_step]
    remaining_steps = state["plan"][current_step:]

    prompt = (
        f"Головна ціль: {state['goal']}\n"
        f"Виконані кроки: {completed_steps}\n"
        f"Залишкові кроки: {remaining_steps}\n"
        f"Результати: {state['results']}\n"
        f"Кількість перепланувань: {state['replan_count']}\n"
        f"Максимум перепланувань: {MAX_REPLANS}\n"
        f"Доступні інструменти: {tools_description}"
        f"RAG-виклики: "
        f"{state.get('rag_call_count', 0)}/{MAX_RAG_CALLS}\n"
        f"Бронювання виконано: "
        f"{state.get('booking_completed', False)}\n"

        f"Підтверджені параметри бронювання: "
        f"{state.get('approved_booking_args')}\n"
    )

    decision = replanner_llm.invoke([
        SystemMessage(content=REPLANNER_PROMPT),
        HumanMessage(content=prompt)
    ])

    message = AIMessage(
        content=(
            f"Replanner: {decision.action}. "
            f"Причина: {decision.reasoning}"
        )
    )

    if decision.action == "finish":
        result = finalize_response(
            state,
            "replanner_finish"
        )

        return {
            **result,
            "messages": [
                message,
                *result["messages"]
            ]
        }

    if decision.action == "replan":

        if state["replan_count"] >= MAX_REPLANS:
            result = finalize_response(
                state,
                "max_replans"
            )

            return {
                **result,
                "messages": [
                    message,
                    *result["messages"]
                ]
            }

        return {
            "plan": [
                *completed_steps,
                *decision.updated_steps
            ],
            "replan_count": state["replan_count"] + 1,
            "messages": [message]
        }

    if not remaining_steps:
        result = finalize_response(
            state,
            "no_remaining_steps"
        )

        return {
            **result,
            "messages": [
                message,
                *result["messages"]
            ]
        }

    return {
        "messages": [message]
    }

def route_after_replanner(
    state: PlanExecuteState
) -> Literal["executor", "end"]:
    """Визначає наступний вузол графа."""

    if state["completed"]:
        return "end"

    return "executor"


def route_after_executor(
    state: PlanExecuteState
) -> Literal["human_approval", "replanner"]:
    """Визначає маршрут після Executor."""

    if state.get("pending_tool_call") is not None:
        return "human_approval"

    return "replanner"


def build_graph(
    checkpointer=None,
    interrupt_after: list[str] | None = None
):
    """Створює Plan-and-Execute граф із HITL."""

    workflow = StateGraph(PlanExecuteState)

    # Реєстрація вузлів
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("replanner", replanner_node)

    workflow.add_node(
        "human_approval",
        human_approval_node
    )

    # Основний маршрут
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")

    # Перевірка необхідності підтвердження
    workflow.add_conditional_edges(
        "executor",
        route_after_executor,
        {
            "human_approval": "human_approval",
            "replanner": "replanner"
        }
    )

    # Після рішення користувача
    workflow.add_edge(
        "human_approval",
        "replanner"
    )

    # Продовження або завершення плану
    workflow.add_conditional_edges(
        "replanner",
        route_after_replanner,
        {
            "executor": "executor",
            "end": END
        }
    )

    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_after=interrupt_after
    )


if __name__ == "__main__":

    graph = build_graph()

    initial_state = create_initial_state(
        "Сплануй подорож зі Стамбула до Парижа "
        "на 5 днів та 4 ночі. "
        "Бюджет 1500 USD, включаючи переліт "
        "в обидва боки."
    )

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": MAX_ITERATIONS * 2 + 5
        }
    )

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    print(f"\nGoal: {result['goal']}")
    print(f"Completed: {result['completed']}")
    print(f"Iterations: {result['iteration_count']}")
    print(f"Replans: {result['replan_count']}")
    print(f"Stop reason: {result['stop_reason']}")

    print("\nExecuted steps:")

    for step_result in result["results"]:
        print(step_result)

    print("\nFinal answer:")
    print(result["final_answer"])