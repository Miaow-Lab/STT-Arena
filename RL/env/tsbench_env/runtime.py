from __future__ import annotations

import json
import traceback
import types
from copy import deepcopy
from datetime import date, datetime
from typing import Any, Dict, List


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    return str(obj)


def _to_json_safe(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False, default=_json_default))


def _coerce_action_params(params: Any) -> Dict[str, Any]:
    normalized = params
    while isinstance(normalized, str):
        normalized = json.loads(normalized)
    return normalized if isinstance(normalized, dict) else {}


def get_state_diff(old_state: dict, new_state: dict) -> dict:
    diff: Dict[str, Any] = {}
    for key in set(old_state) | set(new_state):
        old_val = old_state.get(key)
        new_val = new_state.get(key)
        if key not in old_state:
            diff[key] = {"added": new_val}
        elif key not in new_state:
            diff[key] = {"removed": old_val}
        elif isinstance(old_val, dict) and isinstance(new_val, dict):
            sub = get_state_diff(old_val, new_val)
            if sub:
                diff[key] = sub
        elif old_val != new_val:
            diff[key] = {"changed": {"old": old_val, "new": new_val}}
    return diff


class InteractiveEnv:
    def __init__(self, env_class: type, max_steps: int):
        self.env_class = env_class
        self.env_instance: Any = None
        self.current_step = 0
        self.max_steps = max_steps
        self.trajectory: List[Dict[str, Any]] = []

    def env_init(self, init_config: dict | None = None) -> None:
        self.current_step = 0
        cfg = init_config if isinstance(init_config, dict) and init_config else {}
        safe_cfg = _to_json_safe(cfg)
        try:
            self.env_instance = self.env_class(safe_cfg)
        except TypeError:
            self.env_instance = self.env_class()
            for key, value in safe_cfg.items():
                setattr(self.env_instance, key, value)
        self.trajectory = [{"step": 0, "state_snapshot": deepcopy(self.get_state_info())}]

    def env_step(self, action: dict):
        self.current_step += 1
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}

        if self.current_step > self.max_steps:
            self._record_step(action, {}, 0, terminated, truncated, info)
            return {"error": "Max steps reached"}, 0, True, True, info

        try:
            method = getattr(self.env_instance, action["name"])
        except AttributeError:
            error_log = traceback.format_exc()
            obs = {"error": "<Exception>\n" + error_log}
            self._record_step(action, obs, 0, True, True, info)
            return obs, 0, True, True, info

        try:
            if "params" not in action:
                return {"error": "No params in action"}, 0, terminated, truncated, info

            action_params = _coerce_action_params(action.get("params", {}))
            if action_params is not action.get("params"):
                action = {**action, "params": action_params}

            observation = method(**action_params)

            if self.current_step == self.max_steps:
                truncated = True
                terminated = True
            reward = self.calculate_reward() if terminated else 0.0

            self._record_step(action, observation, reward, terminated, truncated, info)
            return observation, reward, terminated, truncated, info
        except Exception:
            error_log = traceback.format_exc()
            obs = {"error": "<Exception>\n" + error_log}
            self._record_step(action, obs, 0, terminated, truncated, info)
            return obs, 0, terminated, truncated, info

    def _record_step(self, action: dict, observation: Any, reward: float, terminated: bool, truncated: bool, info: dict) -> None:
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

    def get_state_info(self) -> Dict[str, Any]:
        obj = self.env_instance
        raw = {k: v for k, v in vars(obj).items() if not (k.startswith("__") and k.endswith("__"))}
        return _to_json_safe(raw)

    def calculate_reward(self) -> float:
        return 0.0


def build_env_from_str(env_str: str, class_name: str, max_steps: int) -> InteractiveEnv:
    module = types.ModuleType("dynamic_env")
    exec(env_str, module.__dict__)
    env_class = getattr(module, class_name)
    return InteractiveEnv(env_class, max_steps)