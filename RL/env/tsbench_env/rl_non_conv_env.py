"""
Non-conversational RL environment for TSBench.

Mirrors the pattern of EnvScalerNonConvRLEnv:
- is_action_terminated: True when the model explicitly signals "Task Completed"
- is_observation_terminated: always False (termination is driven by action agent)
"""
from __future__ import annotations

from typing import Any, Dict

from .base_env import TSBenchBaseEnv


class TSBenchNonConvRLEnv(TSBenchBaseEnv):
    """Non-conversational RL environment where termination is driven by the action agent.

    The tested model signals completion by outputting the plain text "Task Completed"
    (without a tool call), which the base parse_action converts into a chat_with_user
    action carrying that text.  is_action_terminated catches this sentinel and ends
    the episode without simulating a user reply.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env_name = "tsbench_non_conversation_rl"

    def get_initial_observation(self, task_item: Dict[str, Any]) -> str:
        """Return the task description as initial observation."""
        return str(task_item.get("task", "")).strip()

    def is_action_terminated(self, action: Dict[str, Any]) -> bool:
        """Terminate when the action agent signals task completion via the sentinel text."""
        if action.get("name") == "chat_with_user":
            content = str(action.get("arguments", {}).get("content", "")).strip()
            if "Task Completed" in content:
                return True
        return False

    def is_observation_terminated(self, action: Dict[str, Any], observation: Dict[str, Any]) -> bool:
        """Non-conversational mode never terminates via observation."""
        return False
