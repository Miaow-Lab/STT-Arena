from __future__ import annotations

from .rl_conv_env import TSBenchConvRLEnv


# TSBenchUserJudgeRLEnv is kept for backward compatibility.
# It is equivalent to TSBenchConvRLEnv (the full conversational mode with
# user simulator and judge-model reward), which is the primary training env.
TSBenchUserJudgeRLEnv = TSBenchConvRLEnv