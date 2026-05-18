from __future__ import annotations

import argparse
from pathlib import Path

from .base_env import TSBenchBaseEnv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize TSBench benchmark data into EnvScaler-style env/task metadata JSON files."
    )
    parser.add_argument(
        "--benchmark-path",
        default="benchmark/benchmark_flat.json",
        help="Input benchmark JSON path.",
    )
    parser.add_argument(
        "--env-items-path",
        default="env/tsbench_env/data/tsbench_env_metadata.json",
        help="Output env metadata JSON path.",
    )
    parser.add_argument(
        "--task-items-path",
        default="env/tsbench_env/data/tsbench_rl_task_metadata.json",
        help="Output task metadata JSON path.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    benchmark_path = str(Path(args.benchmark_path))
    env_items_path = str(Path(args.env_items_path))
    task_items_path = str(Path(args.task_items_path))

    env_items, task_items = TSBenchBaseEnv.materialize_data_from_benchmark(
        benchmark_path=benchmark_path,
        env_items_path=env_items_path,
        task_items_path=task_items_path,
    )
    print(f"Wrote {len(env_items)} env items to {env_items_path}")
    print(f"Wrote {len(task_items)} task items to {task_items_path}")


if __name__ == "__main__":
    main()