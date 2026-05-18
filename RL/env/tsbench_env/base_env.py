from __future__ import annotations

import json
import random
import re
import traceback
from importlib import import_module
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    gem = import_module("gem")
except Exception:  # pragma: no cover - optional dependency in this repo
    gem = None

from .check_utils import run_config_check
from .data_utils import load_benchmark_items, read_json, write_json
from .llm_tools import (
    CHAT_WITH_USER_TOOL,
    TESTED_MODEL_SYSTEM_PROMPT_WITH_USER,
    judge_impossible_task,
    simulate_user_reply,
)
from .runtime import build_env_from_str


class _CompatEnv:
    @staticmethod
    def reset(_env: Any, _seed: int | None = None) -> None:
        return None


GemEnvBase = getattr(gem, "Env", _CompatEnv) if gem is not None else _CompatEnv


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _read_json(path: str) -> Any:
    return read_json(path)


def _write_json(path: str, payload: Any) -> None:
    write_json(path, payload)


def _normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
    if isinstance(tool_calls, list):
        return [tool_call for tool_call in tool_calls if isinstance(tool_call, dict)]
    return []


def parse_response(text: str):
    parse_success = True
    result = {"reasoning_content": None, "tool_calls": [], "content": None}
    text = text.strip()

    think_match = re.search(
        r"(?:<|@)think(?:>|@)\s*(.*?)(?:<|@)/think(?:>|@)",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if think_match:
        result["reasoning_content"] = think_match.group(1).strip()
    elif re.search(r"(?:<|@)think(?:>|@)", text, re.IGNORECASE):
        parse_success = False
        result["reasoning_content"] = {"error": "Missing </think> or malformed think block"}

    tool_calls = list(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL))
    tool_call_content = None

    if tool_calls:
        tool_call_match = tool_calls[0]
        tool_call_content = tool_call_match.group(1)
    elif "<tool_call>" in text and "</tool_call>" not in text:
        parse_success = False
        result["tool_calls"] = [{"error": "Unclosed <tool_call> tag"}]

    if think_match and tool_call_content:
        result["content"] = text[think_match.end() : tool_call_match.start()].strip()
    elif think_match and not tool_call_content:
        result["content"] = text[think_match.end() :].strip()
    elif not think_match and tool_call_content:
        result["content"] = text[: tool_call_match.start()].strip()
    else:
        result["content"] = text.strip()

    if tool_call_content:
        try:
            tool_call_dict = json.loads(tool_call_content)
            missing = [field for field in ["name", "arguments"] if field not in tool_call_dict]
            if missing:
                parse_success = False
                result["tool_calls"] = [{"error": f"Missing required field(s): {missing}", "raw": tool_call_dict}]
            else:
                result["tool_calls"] = [{"function": tool_call_dict}]
        except json.JSONDecodeError as exc:
            parse_success = False
            result["tool_calls"] = [{"error": f"Failed to parse tool_call JSON: {exc}", "raw": tool_call_content}]

    result["tool_calls"] = _normalize_tool_calls(result.get("tool_calls"))
    return parse_success, result


def parse_action(struct_response: Dict[str, Any]):
    try:
        tool_calls = _normalize_tool_calls(struct_response.get("tool_calls"))
        if not struct_response.get("content") and tool_calls:
            action = deepcopy(tool_calls[0]["function"])
            if isinstance(action["arguments"], str):
                action["arguments"] = json.loads(action["arguments"])
        elif struct_response.get("content") and not tool_calls:
            action = {"name": "chat_with_user", "arguments": {"content": struct_response.get("content")}}
        elif struct_response.get("content") and tool_calls:
            action = deepcopy(tool_calls[0]["function"])
            if isinstance(action["arguments"], str):
                action["arguments"] = json.loads(action["arguments"])
        else:
            print("[parse_action] No valid content:", struct_response)
            return False, {}
        return True, action
    except Exception as exc:
        print(f"[parse_action] Parse error: {exc}, raw data: {struct_response}")
        return False, {}


class TSBenchBaseEnv(GemEnvBase):
    """TSBench RL environment that follows EnvScaler's env/task data contract."""

    def __init__(
        self,
        mode: str = "train",
        benchmark_path: str = "benchmark/benchmark_flat.json",
        env_items_path: str | None = None,
        task_items_path: str | None = None,
        user_model: str | None = None,
        judge_model: str | None = None,
        user_model_kwargs: Dict[str, Any] | None = None,
        judge_model_kwargs: Dict[str, Any] | None = None,
        max_steps: int = 50,
        tested_model_system_prompt: str = TESTED_MODEL_SYSTEM_PROMPT_WITH_USER,
        provider: str = "openai",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.benchmark_path = str(Path(benchmark_path))
        self.user_model = user_model or ""
        self.judge_model = judge_model or ""
        self.provider = str(provider or "openai").strip() or "openai"
        self.user_model_kwargs = deepcopy(user_model_kwargs or {})
        self.judge_model_kwargs = deepcopy(judge_model_kwargs or {})
        self.max_steps = max(1, int(max_steps or 1))
        self.tested_model_system_prompt = str(tested_model_system_prompt or TESTED_MODEL_SYSTEM_PROMPT_WITH_USER).strip()
        self.env_name = "tsbench_full_user_rl"

        self.data_dir = Path(__file__).resolve().parent / "data"
        self.default_env_items_path = str(self.data_dir / "tsbench_env_metadata.json")
        self.default_task_items_path = str(self.data_dir / "tsbench_rl_task_metadata.json")
        self._ensure_default_data_files()

        if task_items_path is not None:
            self.task_items = _read_json(task_items_path)
            print(f"Ignore the mode {self.mode}.\nLoad task_items from {task_items_path}, total {len(self.task_items)} tasks!")
        else:
            self.task_items = self.load_task_items()

        if env_items_path is not None:
            self.env_items = _read_json(env_items_path)
            print(f"Load env_items from {env_items_path}, total {len(self.env_items)} envs!")
        else:
            self.env_items = self.load_env_items()

        self.reset_attributes()

    def _ensure_default_data_files(self) -> None:
        env_path = Path(self.default_env_items_path)
        task_path = Path(self.default_task_items_path)
        if env_path.exists() and task_path.exists():
            return
        self.materialize_data_from_benchmark(
            benchmark_path=self.benchmark_path,
            env_items_path=str(env_path),
            task_items_path=str(task_path),
        )

    @classmethod
    def materialize_data_from_benchmark(
        cls,
        benchmark_path: str,
        env_items_path: str,
        task_items_path: str,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        benchmark_items = load_benchmark_items(benchmark_path)
        env_items: Dict[str, Dict[str, Any]] = {}
        task_items: List[Dict[str, Any]] = []

        for index, item in enumerate(benchmark_items, 1):
            sample_id = str(item.get("sample_id") or f"task_{index:03d}").strip() or f"task_{index:03d}"
            metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
            environment = item.get("environment", {}) if isinstance(item.get("environment"), dict) else {}
            agent_input = item.get("agent_input", {}) if isinstance(item.get("agent_input"), dict) else {}
            user_model_block = item.get("user_model", {}) if isinstance(item.get("user_model"), dict) else {}
            check_config = item.get("check_config", {}) if isinstance(item.get("check_config"), dict) else {}

            env_id = str(environment.get("env_id") or sample_id).strip() or sample_id
            env_class_name = str(environment.get("class_name", "")).strip() or str(metadata.get("env_class_name", "")).strip()
            env_class_code = str(environment.get("class_code", "")).strip()
            user_query = str(agent_input.get("user_query", "")).strip()
            raw_tools = deepcopy(agent_input.get("tools", [])) if isinstance(agent_input.get("tools"), list) else []
            task_solvable = bool(metadata.get("task_solvable", True))
            difficulty = str(metadata.get("difficulty", "")).strip().lower()
            conflict_type = str(metadata.get("conflict_type", "")).strip().upper()
            check_type = str(check_config.get("type", "check_functions")).strip() or "check_functions"

            env_items[env_id] = {
                "env_id": env_id,
                "env_class_name": env_class_name,
                "env_class_code": env_class_code,
                "environment_introduction": cls._build_environment_introduction(metadata, env_class_name),
                "tools": deepcopy(raw_tools),
                "metadata": {
                    "difficulty": difficulty,
                    "conflict_type": conflict_type,
                    "task_solvable": task_solvable,
                    **({"env_class_name": env_class_name} if env_class_name else {}),
                },
            }

            task_items.append(
                {
                    "task_id": sample_id,
                    "env_id": env_id,
                    "env_class_name": env_class_name,
                    "task": user_query,
                    "user_query": user_query,
                    "init_config": deepcopy(environment.get("init_config", {})) if isinstance(environment.get("init_config"), dict) else {},
                    "check_config": deepcopy(check_config),
                    "checklist_with_func": cls._build_checklist_with_func(check_config),
                    "user_model": deepcopy(user_model_block),
                    "metadata": {
                        "difficulty": difficulty,
                        "conflict_type": conflict_type,
                        "task_solvable": task_solvable,
                        **({"env_class_name": env_class_name} if env_class_name else {}),
                    },
                    "system_prompt": TESTED_MODEL_SYSTEM_PROMPT_WITH_USER,
                    "check_type": check_type,
                }
            )

        _write_json(env_items_path, env_items)
        _write_json(task_items_path, task_items)
        return env_items, task_items

    @staticmethod
    def _build_environment_introduction(metadata: Dict[str, Any], env_class_name: str) -> str:
        difficulty = str(metadata.get("difficulty", "")).strip().lower() or "unknown"
        conflict_type = str(metadata.get("conflict_type", "")).strip().upper() or "unknown"
        return "\n".join(
            [
                "# Environment Information",
                "",
                f"- env_class_name: {env_class_name or 'unknown'}",
                f"- difficulty: {difficulty}",
                f"- conflict_type: {conflict_type}",
            ]
        )

    @staticmethod
    def _build_checklist_with_func(check_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        checklist = check_config.get("checklist", []) if isinstance(check_config.get("checklist"), list) else []
        check_functions = check_config.get("check_functions", []) if isinstance(check_config.get("check_functions"), list) else []
        checklist_with_func: List[Dict[str, Any]] = []
        for index, check_item in enumerate(checklist):
            function_code = ""
            if index < len(check_functions) and isinstance(check_functions[index], dict):
                function_code = str(check_functions[index].get("function_code", "")).strip()
            checklist_with_func.append(
                {
                    "check_item": str(check_item).strip(),
                    "check_func": function_code,
                }
            )
        return checklist_with_func

    def load_env_items(self):
        with open(self.default_env_items_path, encoding="utf-8") as handle:
            env_items = json.load(handle)
        print(f"Load {len(env_items)} envs from {self.default_env_items_path}!")
        return env_items

    def load_task_items(self):
        if self.mode != "train":
            raise ValueError("mode must be train")
        with open(self.default_task_items_path, encoding="utf-8") as handle:
            task_items = json.load(handle)
        print(f"Load {len(task_items)} tasks from {self.default_task_items_path}!")
        return task_items

    def reset_attributes(self) -> None:
        self.current_step = 0
        self.trajectory: List[Dict[str, Any]] = []
        self.chatml_trajectory: List[Dict[str, Any]] = []
        self.user_chat_history: List[Dict[str, str]] = []

        self.env_item: Dict[str, Any] | None = None
        self.env_class: Any = None
        self.env_instance: Any = None
        self.env: Any = None

        self.init_config: Dict[str, Any] | None = None
        self.init_state: Dict[str, Any] | None = None
        self.pred_final_state: Dict[str, Any] | None = None
        self.task_item: Dict[str, Any] | None = None
        self.checklist_with_func: List[Dict[str, Any]] | None = None
        self.raw_tools: List[Dict[str, Any]] = []
        self.tools: List[Dict[str, Any]] = []
        self.user_query = ""
        self.user_config: Dict[str, Any] = {}
        self.check_config: Dict[str, Any] = {}
        self.last_eval_result: Dict[str, Any] = {}
        self.task_completed = False
        self.system_prompt = self.tested_model_system_prompt

    def reset(self, seed: int | None = None, task_index: int | None = None):
        GemEnvBase.reset(self, seed)
        self.reset_attributes()

        if seed is not None:
            random.seed(seed)

        if task_index is None:
            if len(self.task_items) == 0:
                raise ValueError(f"No tasks available for mode '{self.mode}'")
            task_index = random.randrange(0, len(self.task_items))
        elif task_index < 0 or task_index >= len(self.task_items):
            raise ValueError(f"Invalid task_index {task_index}, expected range [0, {len(self.task_items)})")

        self.task_item = deepcopy(self.task_items[task_index])
        self.checklist_with_func = deepcopy(self.task_item.get("checklist_with_func", []))
        self.task_id = str(self.task_item.get("task_id", "")).strip()
        self.env_id = str(self.task_item.get("env_id", "")).strip()
        self.init_config = deepcopy(self.task_item.get("init_config", {})) if isinstance(self.task_item.get("init_config"), dict) else {}
        self.user_query = str(self.task_item.get("task", "")).strip() or str(self.task_item.get("user_query", "")).strip()
        self.user_config = deepcopy(self.task_item.get("user_model", {}).get("config", {}))
        self.check_config = deepcopy(self.task_item.get("check_config", {}))

        self.load_env_and_instance(env_id=self.env_id, init_config=self.init_config)
        self.env_introduction = self.construct_env_introduction(env_item=self.env_item)
        self.raw_tools = deepcopy(self.env_item.get("tools", []))
        self.tools = deepcopy(self.raw_tools) + [deepcopy(CHAT_WITH_USER_TOOL)]
        init_observation = self.get_initial_observation(task_item=self.task_item)
        init_observation = {"type": "user", "content": init_observation}
        self.chatml_trajectory = [{"role": "user", "content": self.user_query}]

        info = deepcopy(
            {
                "env_name": self.env_name,
                "env_introduction": self.env_introduction,
                "tools": self.tools,
                "task": self.task_item,
                "system_prompt": self.system_prompt,
            }
        )
        return init_observation, info

    def load_env_and_instance(self, env_id: str, init_config: Dict[str, Any]):
        if env_id not in self.env_items:
            raise ValueError(f"Invalid env_id '{env_id}', not found in env_items")

        self.env_item = deepcopy(self.env_items[env_id])
        env_class_code = str(self.env_item.get("env_class_code", "")).strip()
        env_class_name = str(self.task_item.get("env_class_name", "")).strip() or str(self.env_item.get("env_class_name", "")).strip()
        self.env = build_env_from_str(env_class_code, env_class_name, max(self.max_steps * 2, 80))
        self.env.env_init(init_config=init_config)
        self.env_instance = self.env.env_instance
        self.init_state = self.get_state_info()
        self.trajectory.append({"step": 0, "state_snapshot": deepcopy(self.init_state)})

    def step(self, action: str | dict):
        raw_response = deepcopy(action)
        observation = None
        reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {"action": raw_response}

        if self.current_step >= self.max_steps:
            observation = {"type": "tool", "content": json.dumps({"error": "Max steps reached"}, ensure_ascii=False)}
            self._record_step(raw_response, observation, terminated, reward)
            return observation, 0.0, True, True, info

        assistant_message: Dict[str, Any] | None = None
        parsed_action: Dict[str, Any] | None = None

        if isinstance(raw_response, str):
            parse_success, struct_response = parse_response(raw_response)
            content = str(struct_response.get("content", "")).strip() if parse_success else str(raw_response).strip()
            tool_calls = _normalize_tool_calls(struct_response.get("tool_calls")) if parse_success else []
            assistant_message = self._build_assistant_message(content, tool_calls)
            self.chatml_trajectory.append(assistant_message)

            if not parse_success:
                observation = {"type": "tool", "content": json.dumps({"error": "Failed to parse assistant response"}, ensure_ascii=False)}
                self._record_step(raw_response, observation, terminated, reward)
                return observation, reward, terminated, truncated, info

            action_success, parsed_action = parse_action(struct_response)
            if not action_success:
                observation = {"type": "tool", "content": json.dumps({"error": "Failed to parse action"}, ensure_ascii=False)}
                self._record_step(raw_response, observation, terminated, reward)
                return observation, reward, terminated, truncated, info
        elif isinstance(raw_response, dict):
            parsed_action = deepcopy(raw_response)
        else:
            observation = {"type": "tool", "content": json.dumps({"error": "Unsupported action type"}, ensure_ascii=False)}
            self._record_step(raw_response, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

        info.update({"action": parsed_action})

        if not self.check_valid_action(parsed_action):
            observation = {"type": "tool", "content": json.dumps({"error": "Invalid action"}, ensure_ascii=False)}
            self._record_step(parsed_action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

        if assistant_message is None:
            self.chatml_trajectory.append(self._build_assistant_message_from_action(parsed_action))

        # Check action-level termination (implemented in subclasses)
        if self.is_action_terminated(parsed_action):
            terminated = True
            self.task_completed = True
            self.pred_final_state = self.get_state_info()
            reward, self.last_eval_result = self.calculate_reward()
            observation = {
                "type": "tool",
                "content": json.dumps({"status": "task_completed", "evaluation": self.last_eval_result}, ensure_ascii=False, default=_json_default),
            }
            info["evaluation"] = deepcopy(self.last_eval_result)
            self._record_step(parsed_action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

        try:
            if parsed_action["name"] == "chat_with_user":
                question = str(parsed_action.get("arguments", {}).get("content", "")).strip()
                reply = simulate_user_reply(
                    user_model=self.user_model,
                    user_config=self.user_config,
                    question=question,
                    chat_history=self.user_chat_history,
                    provider=self.provider,
                    **self.user_model_kwargs,
                )
                self.user_chat_history.append({"question": question, "reply": reply})
                observation = {"type": "user", "content": reply}
                self.chatml_trajectory.append({"role": "tool", "name": "chat_with_user", "content": reply})
            else:
                tool_observation, _tool_reward, inner_terminated, inner_truncated, inner_info = self.env.env_step(
                    {"name": parsed_action["name"], "params": parsed_action.get("arguments", {})}
                )
                info.update(inner_info or {})
                observation = {"type": "tool", "content": json.dumps(tool_observation, ensure_ascii=False, default=_json_default)}
                self.chatml_trajectory.append({"role": "tool", "name": parsed_action["name"], "content": observation["content"]})
                terminated = bool(inner_terminated)
                truncated = bool(inner_truncated)

            next_step = self.current_step + 1
            if next_step >= self.max_steps and not terminated:
                terminated = True
                truncated = True

            # Check observation-level termination (implemented in subclasses)
            if not terminated and self.is_observation_terminated(parsed_action, observation):
                terminated = True

            if terminated:
                self.pred_final_state = self.get_state_info()
                reward, self.last_eval_result = self.calculate_reward()
                info["evaluation"] = deepcopy(self.last_eval_result)

            self._record_step(parsed_action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

        except Exception:
            error_log = traceback.format_exc()
            observation = {"type": "tool", "content": json.dumps({"error": "<Exception>\n" + error_log}, ensure_ascii=False)}
            terminated = True
            self._record_step(parsed_action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

    def _record_step(
        self,
        action: Any,
        observation: Dict[str, Any],
        terminated: bool,
        reward: float,
    ) -> None:
        last_state = self.trajectory[-1]["state_snapshot"]
        current_state = deepcopy(self.get_state_info())
        self.current_step += 1
        self.trajectory.append(
            {
                "step": self.current_step,
                "action": deepcopy(action),
                "observation": deepcopy(observation),
                "terminated": terminated,
                "reward": reward,
                "state_snapshot": current_state,
                "state_diff": self._get_state_diff(last_state, current_state),
            }
        )

    def _build_assistant_message(self, content: str, tool_calls: List[Dict[str, Any]] | None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"role": "assistant", "content": content or ""}
        normalized_calls: List[Dict[str, Any]] = []
        for index, tool_call in enumerate(tool_calls or [], 1):
            function_payload = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
            if not isinstance(function_payload, dict):
                continue
            name = str(function_payload.get("name", "")).strip()
            if not name:
                continue
            arguments = function_payload.get("arguments", {})
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            normalized_calls.append(
                {
                    "id": f"tool_call_{index}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                }
            )
        if normalized_calls:
            payload["tool_calls"] = normalized_calls
        return payload

    def _build_assistant_message_from_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool_call_1",
                    "type": "function",
                    "function": {
                        "name": str(action.get("name", "")).strip(),
                        "arguments": json.dumps(action.get("arguments", {}), ensure_ascii=False, default=_json_default),
                    },
                }
            ],
        }

    def check_valid_action(self, action: Dict[str, Any]) -> bool:
        method_name = str(action.get("name", "")).strip()
        if not method_name:
            return False
        if method_name != "chat_with_user" and not hasattr(self.env.env_instance, method_name):
            return False
        params = action.get("arguments", {})
        if not isinstance(params, dict):
            return False
        if method_name == "chat_with_user" and "content" not in params:
            return False
        return True

    def calculate_reward(self) -> Tuple[float, Dict[str, Any]]:
        final_state = self.get_state_info()
        check_type = str(self.check_config.get("type", "check_functions")).strip() or "check_functions"

        if check_type == "impossible_task_judge":
            if not self.judge_model:
                return 0.0, {"type": check_type, "error": "judge_model is required for impossible_task_judge"}
            try:
                judge_result = judge_impossible_task(
                    check_config=self.check_config,
                    chatml_trajectory=self.chatml_trajectory,
                    judge_model=self.judge_model,
                    judge_model_kwargs={"provider": self.provider, **self.judge_model_kwargs},
                )
            except ImportError as exc:
                return 0.0, {"type": check_type, "error": str(exc)}
            return (1.0 if judge_result.get("passed") else 0.0), judge_result

        passed, details = run_config_check(self.check_config, final_state)
        score = float(details.get("score", 1.0 if passed else 0.0))
        details = {**details, "passed": passed}
        return score, details

    def get_state_info(self) -> Dict[str, Any]:
        if self.env is None:
            return {}
        return self.env.get_state_info()

    def get_chatml_trajectory(self) -> List[Dict[str, Any]]:
        return deepcopy(self.chatml_trajectory)

    def get_last_eval_result(self) -> Dict[str, Any]:
        return deepcopy(self.last_eval_result)

    def construct_env_introduction(self, env_item: Dict[str, Any]) -> str:
        return str(env_item.get("environment_introduction", "")).strip()

    # ==============================
    # Abstract methods (to be implemented by subclasses)
    # ==============================

    def get_initial_observation(self, task_item: Dict[str, Any]) -> str:
        """Return initial observation for the task. Must be implemented by subclasses."""
        raise NotImplementedError

    def is_action_terminated(self, action: Dict[str, Any]) -> bool:
        """Return True if the action signals task completion. Must be implemented by subclasses."""
        raise NotImplementedError

    def is_observation_terminated(self, action: Dict[str, Any], observation: Dict[str, Any]) -> bool:
        """Return True if the observation signals task completion. Must be implemented by subclasses."""
        raise NotImplementedError

    def _get_state_diff(self, old_state: Dict[str, Any], new_state: Dict[str, Any]) -> Dict[str, Any]:
        diff: Dict[str, Any] = {}
        for key in set(old_state) | set(new_state):
            old_val = old_state.get(key)
            new_val = new_state.get(key)
            if key not in old_state:
                diff[key] = {"added": new_val}
            elif key not in new_state:
                diff[key] = {"removed": old_val}
            elif isinstance(old_val, dict) and isinstance(new_val, dict):
                nested = self._get_state_diff(old_val, new_val)
                if nested:
                    diff[key] = nested
            elif old_val != new_val:
                diff[key] = {"changed": {"old": old_val, "new": new_val}}
        return diff