"""Runtime helpers for executing generated environment code."""

from __future__ import annotations

import traceback
import types
from copy import deepcopy


def get_state_diff(old_state: dict, new_state: dict) -> dict:
    diff_result = {}
    all_keys = set(old_state.keys()) | set(new_state.keys())
    for key in all_keys:
        old_val = old_state.get(key)
        new_val = new_state.get(key)
        if key not in old_state:
            diff_result[key] = {"added": new_val}
        elif key not in new_state:
            diff_result[key] = {"removed": old_val}
        elif isinstance(old_val, dict) and isinstance(new_val, dict):
            sub_diff = get_state_diff(old_val, new_val)
            if sub_diff:
                diff_result[key] = sub_diff
        elif old_val != new_val:
            diff_result[key] = {"changed": {"old": old_val, "new": new_val}}
    return diff_result


class InteractiveEnv:
    def __init__(self, env_class, max_steps):
        self.env_class = env_class
        self.env_instance = None
        self.current_step = 0
        self.max_steps = max_steps
        self.trajectory = []

    def env_init(self, init_config=None):
        self.current_step = 0
        try:
            self.env_instance = self.env_class({})
        except Exception:
            self.env_instance = self.env_class()
        if init_config:
            self._apply_init_config(self.env_instance, init_config)
        self.trajectory = [{"step": 0, "state_snapshot": deepcopy(self.get_state_info())}]

    def env_step(self, action: dict):
        self.current_step += 1
        terminated = False
        truncated = False
        info = {}
        if self.current_step > self.max_steps:
            self._record_step(action, {}, 0, terminated, truncated, info)
            return {"error": "Max steps reached"}, 0, True, True, info

        try:
            method = getattr(self.env_instance, action["name"])
            if "params" not in action:
                return {"error": "No params in action"}, 0, terminated, truncated, info

            observation = method(**action.get("params", {}))
            if self.current_step == self.max_steps:
                truncated = True
                terminated = True
            reward = self.calculate_reward() if terminated else 0.0
            self._record_step(action, observation, reward, terminated, truncated, info)
            return observation, reward, terminated, truncated, info
        except Exception:
            observation = {"error": "<Exception>\n" + traceback.format_exc()}
            reward = 0.0
            terminated = True
            truncated = True
            self._record_step(action, observation, reward, terminated, truncated, info)
            return observation, reward, terminated, truncated, info

    def _record_step(self, action, observation, reward, terminated, truncated, info):
        last_state = self.trajectory[-1]["state_snapshot"]
        current_state = deepcopy(self.get_state_info())
        self.trajectory.append(
            {
                "step": self.current_step,
                "action": action,
                "observation": observation,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
                "state_snapshot": current_state,
                "state_diff": get_state_diff(last_state, current_state),
            }
        )

    def _apply_init_config(self, env, init_config):
        for key, value in init_config.items():
            setattr(env, key, value)

    def get_state_info(self):
        return {
            key: value
            for key, value in vars(self.env_instance).items()
            if not (key.startswith("__") and key.endswith("__"))
        }

    def calculate_reward(self):
        return 0


def build_env_from_str(env_str: str, class_name: str, max_steps: int) -> InteractiveEnv:
    module = types.ModuleType("dynamic_env")
    exec(env_str, module.__dict__)
    env_class = getattr(module, class_name)
    return InteractiveEnv(env_class, max_steps)
