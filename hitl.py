from langgraph.types import interrupt

from langchain_core.messages import AIMessage

from schemas import (
    PlanExecuteState,
    HumanDecision
)

from tools import (
    book_hotel,
    BookHotelInput
)


RISKY_TOOLS = {
    "book_hotel"
}


def human_approval_node(state: PlanExecuteState) -> dict:
    """Отримує підтвердження ризикованої операції."""

    pending = state.get("pending_tool_call")

    if pending is None:
        raise ValueError(
            "Відсутній інструмент для підтвердження"
        )

    tool_name = pending["name"]
    tool_args = pending["args"]

    booking_completed = state.get(
        "booking_completed", False
    )

    approved_booking_args = state.get(
        "approved_booking_args"
    )

    human_response = interrupt({
        "type": "human_approval",
        "message": "Підтвердіть виконання операції",
        "tool": tool_name,
        "args": tool_args,
        "allowed_actions": [
            "approve",
            "reject",
            "edit"
        ]
    })

    completed = False
    stop_reason = None

    try:
        decision = HumanDecision.model_validate(
            human_response
        )

        if decision.action == "reject":
            result = (
                f"{tool_name}: "
                "операцію відхилено користувачем"
            )

            completed = True
            stop_reason = "human_rejected"

        elif booking_completed:
            result = (
                f"{tool_name}: повторне бронювання "
                "заблоковано"
            )

            completed = True
            stop_reason = "duplicate_booking_blocked"

        else:
            approved_args = dict(tool_args)

            if decision.action == "edit":
                approved_args.update(
                    decision.edited_args or {}
                )

            if tool_name != "book_hotel":
                raise ValueError(
                    f"Непідтримуваний інструмент: "
                    f"{tool_name}"
                )

            validated_args = BookHotelInput.model_validate(
                approved_args
            )

            tool_result = book_hotel.invoke(
                validated_args.model_dump()
            )

            result = f"{tool_name}: {tool_result}"

            if tool_result.get("status") == "confirmed":
                booking_completed = True

                approved_booking_args = (
                    validated_args.model_dump()
                )

    except Exception as error:
        result = (
            f"Помилка підтвердження "
            f"{tool_name}: {error}"
        )

        completed = True
        stop_reason = "human_approval_error"

    step_index = state["current_step"]
    step_result = f"Крок {step_index + 1}: {result}"

    return {
        "pending_tool_call": None,
        "booking_completed": booking_completed,
        "approved_booking_args": approved_booking_args,
        "completed": completed,
        "stop_reason": stop_reason,
        "current_step": step_index + 1,
        "iteration_count": state["iteration_count"] + 1,
        "results": [
            *state["results"],
            step_result
        ],
        "messages": [
            AIMessage(content=step_result)
        ]
    }