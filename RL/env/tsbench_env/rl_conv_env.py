"""
Conversational RL environment for TSBench.

Mirrors the pattern of EnvScalerConvRLEnv:
- is_action_terminated: always False (conversation terminates via observation)
- is_observation_terminated: True when user replies with ###STOP###
"""
from __future__ import annotations

from typing import Any, Dict

from .base_env import TSBenchBaseEnv


class TSBenchConvRLEnv(TSBenchBaseEnv):
    """Conversational RL environment that uses the user simulator for multi-turn dialogue."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env_name = "tsbench_conversation_rl"

    def get_initial_observation(self, task_item: Dict[str, Any]) -> str:
        """Return the user query as the initial observation to start the conversation."""
        return str(task_item.get("task", "")).strip()

    def is_action_terminated(self, action: Dict[str, Any]) -> bool:
        """Conversation mode does not terminate via action; termination is driven by the user."""
        return False

    def is_observation_terminated(self, action: Dict[str, Any], observation: Dict[str, Any]) -> bool:
        """Terminate when the user simulator sends the ###STOP### completion signal."""
        return (
            action.get("name") == "chat_with_user"
            and "###STOP###" in str(observation.get("content", ""))
        )
