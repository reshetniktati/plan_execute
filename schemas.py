from typing import Annotated, TypedDict, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator
from typing import Any


class PendingToolCall(TypedDict):
    """Інструмент, який очікує підтвердження."""

    name: str
    args: dict[str, Any]


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(
        description="Головна ціль користувача"
    )

    steps: list[str] = Field(
        min_length=1,
        description="Послідовність конкретних кроків виконання задачі"
    )


class ReplanDecision(BaseModel):
    """Рішення щодо подальшого виконання плану."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue — продовжити виконання, "
            "replan — змінити залишкові кроки, "
            "finish — завершити виконання"
        )
    )

    updated_steps: list[str] | None = Field(
        default=None,
        description="Нові кроки, якщо action дорівнює replan"
    )

    reasoning: str = Field(
        description="Коротке пояснення прийнятого рішення"
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "ReplanDecision":

        if self.action == "replan" and not self.updated_steps:
            raise ValueError(
                "Для replan необхідно надати оновлені кроки"
            )

        return self


class PlanExecuteState(TypedDict):
    """Спільний стан Plan-and-Execute агента."""

    messages: Annotated[list[BaseMessage], add_messages]

    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool

    iteration_count: int
    max_iterations: int
    replan_count: int

    final_answer: str | None
    stop_reason: str | None

    rag_call_count: int
    pending_tool_call: PendingToolCall | None
    booking_completed: bool
    approved_booking_args: dict[str, Any] | None


class HumanDecision(BaseModel):
    """Рішення користувача щодо ризикованої операції."""

    action: Literal["approve", "reject", "edit"]

    edited_args: dict[str, Any] | None = Field(
        default=None,
        description="Оновлені параметри інструмента"
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "HumanDecision":

        if self.action == "edit" and not self.edited_args:
            raise ValueError(
                "Для edit необхідно надати нові параметри"
            )

        return self