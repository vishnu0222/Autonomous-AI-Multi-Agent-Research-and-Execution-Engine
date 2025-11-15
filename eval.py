from __future__ import annotations

import argparse
import json
from typing import Any

import httpx


DEFAULT_TASKS = [
    {
        "task": "Read the repository README and project files, identify the current architecture, and produce a recommendation memo for the next MVP milestone.",
        "context_files": ["README.md"],
    },
    {
        "task": "Inspect the workspace for implementation files, summarize the major components, and call out the biggest operational risks in the current design.",
        "context_files": ["app/main.py", "app/orchestrator.py", "app/tools.py"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sample benchmark tasks against the API.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="FastAPI base URL")
    parser.add_argument("--task", help="Execute a single ad hoc task instead of the default set")
    parser.add_argument(
        "--task-file",
        help="Load a JSON file containing a list of RunCreateRequest-like objects",
    )
    return parser.parse_args()


def load_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.task:
        return [{"task": args.task}]
    if args.task_file:
        with open(args.task_file, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return DEFAULT_TASKS


def main() -> None:
    args = parse_args()
    tasks = load_tasks(args)
    with httpx.Client(base_url=args.api_base, timeout=120.0) as client:
        for index, task in enumerate(tasks, start=1):
            response = client.post("/runs", json=task)
            response.raise_for_status()
            payload = response.json()
            print(f"\n[{index}] status={payload['status']} run_id={payload['id']}")
            print(f"task: {payload['task']}")
            print(f"steps: {len(payload['steps'])}")
            report = payload.get("final_report") or ""
            print(report[:700] if report else "No final report returned.")


if __name__ == "__main__":
    main()
