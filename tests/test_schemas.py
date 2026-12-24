import pytest

from pydantic import ValidationError

from schemas import Plan, ReplanDecision, HumanDecision

def test_valid_plan():
    plan = Plan(
        goal="Спланувати подорож до Парижа",
        steps=[
            "Знайти готелі",
            "Знайти авіарейси",
            "Розрахувати бюджет"
        ]
    )

    assert len(plan.steps) == 3


def test_empty_plan():

    with pytest.raises(ValidationError):
        Plan(goal="Travel", steps=[])


@pytest.mark.parametrize("action", ["continue", "finish"])
def test_valid_decision(action):
    decision = ReplanDecision(
        action=action,
        reasoning="Valid decision"
    )

    assert decision.action == action


def test_valid_replan():
    decision = ReplanDecision(
        action="replan",
        updated_steps=["Знайти дешевший готель"],
        reasoning="Перевищено бюджет"
    )

    assert decision.updated_steps == ["Знайти дешевший готель"]


@pytest.mark.parametrize("steps", [None, []])
def test_replan_without_steps(steps):

    with pytest.raises(ValidationError):
        ReplanDecision(
            action="replan",
            updated_steps=steps,
            reasoning="Invalid replan"
        )


def test_invalid_action():

    with pytest.raises(ValidationError):
        ReplanDecision(
            action="restart",
            reasoning="Invalid action"
        )

@pytest.mark.parametrize(
    "action",
    ["approve", "reject"]
)
def test_valid_human_decision(action):
    """Перевіряє допустимі рішення користувача."""

    decision = HumanDecision(action=action)

    assert decision.action == action
    assert decision.edited_args is None

def test_valid_edit_decision():
    """Перевіряє редагування параметрів."""

    decision = HumanDecision(
        action="edit",
        edited_args={"nights": 5}
    )

    assert decision.action == "edit"
    assert decision.edited_args == {"nights": 5}


@pytest.mark.parametrize(
    "edited_args",
    [None, {}]
)
def test_edit_requires_arguments(edited_args):
    """Перевіряє обов'язковість параметрів для edit."""

    with pytest.raises(ValidationError):
        HumanDecision(
            action="edit",
            edited_args=edited_args
        )

def test_invalid_human_action():
    """Перевіряє відхилення невідомої дії."""

    with pytest.raises(ValidationError):
        HumanDecision(action="cancel")