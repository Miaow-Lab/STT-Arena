"""Environment registration for local TSBench adapters."""

from __future__ import annotations

try:
	import gem
except Exception:  # pragma: no cover - optional dependency in this repo
	gem = None


def _safe_register(env_id: str, entry_point: str) -> None:
	if gem is None:
		return
	try:
		gem.register(env_id=env_id, entry_point=entry_point)
	except Exception:
		return

_safe_register("tsbench_full_user_rl_env", "env.tsbench_env:TSBenchUserJudgeRLEnv")