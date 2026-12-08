from typing import Any, Callable
from copy import deepcopy

MAX_AGENT_STEPS = 15


class ApprovalRequired(Exception):
    """Raised when an agent tool requires human approval."""

    def __init__(
        self,
        approval_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
    ):
        super().__init__(
            f"Human approval required for tool: {tool_name}"
        )
        self.approval_id = approval_id
        self.tool_name = tool_name
        self.tool_input = tool_input


def create_agent_state(user_query: str) -> dict[str, Any]:
    return {
        "user_query": user_query,
        "history": [],
        "step_count": 0,
        "finished": False,
        "final_answer": None,
        "status": "RUNNING",
        "approval_id": None,
        "pending_tool": None,
    }


def run_agent(
    user_query: str,
    reason_fn: Callable,
    tool_executor: Callable,
    max_steps: int = MAX_AGENT_STEPS,
    initial_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run or resume the reasoning-action-observation loop.

    When initial_state is provided, continue from that state.
    """

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("user_query must not be empty")

    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer")

    if initial_state is None:
        state = create_agent_state(user_query)
    else:
        if not isinstance(initial_state, dict):
            raise ValueError("initial_state must be a dictionary")

        state = deepcopy(initial_state)

        required_keys = {
            "user_query",
            "history",
            "step_count",
            "finished",
            "final_answer",
            "status",
            "approval_id",
            "pending_tool",
        }

        if not required_keys.issubset(state):
            raise ValueError("Saved agent state is incomplete")

        if state["user_query"] != user_query:
            raise ValueError("Saved agent state query mismatch")

        if not isinstance(state["history"], list):
            raise ValueError("Saved agent history must be a list")

        if (
            not isinstance(state["step_count"], int)
            or isinstance(state["step_count"], bool)
            or state["step_count"] < 0
        ):
            raise ValueError("Saved agent step_count is invalid")

        if state["finished"]:
            raise ValueError("Cannot resume an already finished agent")

        if state["status"] != "AWAITING_APPROVAL":
            raise ValueError("Agent is not awaiting approval")

        state["status"] = "RUNNING"
        state["approval_id"] = None
        state["pending_tool"] = None

    while not state["finished"]:

        if state["step_count"] >= max_steps:
            state["status"] = "MAX_STEPS_REACHED"
            break

        try:
            decision = reason_fn(state)

            if not isinstance(decision, dict):
                raise ValueError(
                    "Agent decision must be a dictionary"
                )

            action = decision.get("action")

            if action == "finish":
                answer = decision.get("answer")

                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Final answer must not be empty")

                state["final_answer"] = answer.strip()
                state["finished"] = True
                state["status"] = "COMPLETED"
                break

            if action != "tool":
                raise ValueError(
                    f"Unsupported agent action: {action}"
                )

            tool_name = decision.get("tool")

            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("A valid tool name is required")

            tool_input = decision.get("input", {})

            if not isinstance(tool_input, dict):
                raise ValueError("Tool input must be a dictionary")

            observation = tool_executor(tool_name, tool_input)

            state["history"].append({
                "step": state["step_count"] + 1,
                "tool": tool_name,
                "input": tool_input,
                "observation": observation,
            })

            state["step_count"] += 1

        except ApprovalRequired as exc:
            state["status"] = "AWAITING_APPROVAL"
            state["approval_id"] = exc.approval_id
            state["pending_tool"] = {
                "tool": exc.tool_name,
                "input": exc.tool_input,
            }
            break

        except Exception as exc:
            state["status"] = "FAILED"
            state["error"] = str(exc)
            break

    return state
