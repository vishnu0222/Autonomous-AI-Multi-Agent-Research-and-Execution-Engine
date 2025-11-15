from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import RunCreateRequest, RunDetail, RunSummary


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def initialize(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    workspace_root TEXT NOT NULL,
                    max_revision_rounds INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    current_stage TEXT,
                    final_report TEXT,
                    critic_verdict TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    output_text TEXT,
                    structured_output_json TEXT,
                    metadata_json TEXT,
                    error TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY(run_id) REFERENCES runs(id)
                );

                CREATE TABLE IF NOT EXISTS tool_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_id INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    result_preview TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(id),
                    FOREIGN KEY(step_id) REFERENCES steps(id)
                );
                """
            )
            self._conn.commit()

    def create_run(self, request: RunCreateRequest, workspace_root: str) -> str:
        run_id = str(uuid.uuid4())
        now = utc_now()
        payload = request.model_dump(mode="json")
        payload["workspace_root"] = workspace_root
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (
                    id, task, request_json, workspace_root, max_revision_rounds,
                    status, current_stage, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    request.task,
                    json.dumps(payload),
                    workspace_root,
                    request.max_revision_rounds,
                    "pending",
                    None,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return run_id

    def get_run_request(self, run_id: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT request_json FROM runs WHERE id = ?", (run_id,))
        if row is None:
            return None
        return json.loads(row["request_json"])

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        final_report: str | None = None,
        critic_verdict: str | None = None,
        error: str | None = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now()]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if current_stage is not None:
            fields.append("current_stage = ?")
            values.append(current_stage)
        if final_report is not None:
            fields.append("final_report = ?")
            values.append(final_report)
        if critic_verdict is not None:
            fields.append("critic_verdict = ?")
            values.append(critic_verdict)
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        values.append(run_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE runs SET {', '.join(fields)} WHERE id = ?",
                values,
            )
            self._conn.commit()

    def start_step(
        self,
        run_id: str,
        *,
        stage: str,
        agent_name: str,
        input_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 AS next_sequence FROM steps WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            sequence = int(row["next_sequence"])
            cursor = self._conn.execute(
                """
                INSERT INTO steps (
                    run_id, sequence, stage, agent_name, status, input_text, metadata_json, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    sequence,
                    stage,
                    agent_name,
                    "running",
                    input_text,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def complete_step(
        self,
        step_id: int,
        *,
        status: str,
        output_text: str | None = None,
        structured_output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE steps
                SET status = ?, output_text = ?, structured_output_json = ?, metadata_json = ?, error = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    output_text,
                    json.dumps(structured_output) if structured_output is not None else None,
                    json.dumps(metadata or {}),
                    error,
                    utc_now(),
                    step_id,
                ),
            )
            self._conn.commit()

    def log_tool_event(
        self,
        *,
        run_id: str,
        step_id: int,
        tool_name: str,
        arguments: dict[str, Any],
        result_preview: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tool_events (run_id, step_id, tool_name, arguments_json, result_preview, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_id,
                    tool_name,
                    json.dumps(arguments),
                    result_preview,
                    utc_now(),
                ),
            )
            self._conn.commit()

    def get_latest_successful_step(
        self,
        run_id: str,
        stages: tuple[str, ...] | str,
    ) -> dict[str, Any] | None:
        if isinstance(stages, str):
            stages = (stages,)
        placeholders = ",".join("?" for _ in stages)
        row = self._fetchone(
            f"""
            SELECT *
            FROM steps
            WHERE run_id = ? AND stage IN ({placeholders}) AND status = 'completed'
            ORDER BY sequence DESC
            LIMIT 1
            """,
            (run_id, *stages),
        )
        return self._hydrate_step(row) if row else None

    def count_successful_steps(self, run_id: str, stage: str) -> int:
        row = self._fetchone(
            "SELECT COUNT(*) AS count FROM steps WHERE run_id = ? AND stage = ? AND status = 'completed'",
            (run_id, stage),
        )
        return int(row["count"]) if row else 0

    def list_runs(self) -> list[RunSummary]:
        rows = self._fetchall(
            "SELECT id, task, status, current_stage, created_at, updated_at FROM runs ORDER BY created_at DESC"
        )
        return [RunSummary(**dict(row)) for row in rows]

    def get_run_detail(self, run_id: str) -> RunDetail | None:
        run_row = self._fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run_row is None:
            return None
        step_rows = self._fetchall(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY sequence ASC",
            (run_id,),
        )
        steps = [self._hydrate_step(row) for row in step_rows]
        return RunDetail(
            id=run_row["id"],
            task=run_row["task"],
            status=run_row["status"],
            current_stage=run_row["current_stage"],
            created_at=run_row["created_at"],
            updated_at=run_row["updated_at"],
            workspace_root=run_row["workspace_root"],
            max_revision_rounds=run_row["max_revision_rounds"],
            final_report=run_row["final_report"],
            critic_verdict=run_row["critic_verdict"],
            error=run_row["error"],
            request=json.loads(run_row["request_json"]),
            steps=steps,
        )

    def _hydrate_step(self, row: sqlite3.Row) -> dict[str, Any]:
        tool_rows = self._fetchall(
            "SELECT * FROM tool_events WHERE step_id = ? ORDER BY id ASC",
            (row["id"],),
        )
        return {
            "id": row["id"],
            "sequence": row["sequence"],
            "stage": row["stage"],
            "agent_name": row["agent_name"],
            "status": row["status"],
            "input_text": row["input_text"],
            "output_text": row["output_text"],
            "structured_output": json.loads(row["structured_output_json"])
            if row["structured_output_json"]
            else None,
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else None,
            "error": row["error"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "tool_events": [
                {
                    "id": tool_row["id"],
                    "tool_name": tool_row["tool_name"],
                    "arguments": json.loads(tool_row["arguments_json"]),
                    "result_preview": tool_row["result_preview"],
                    "created_at": tool_row["created_at"],
                }
                for tool_row in tool_rows
            ],
        }

    def _fetchone(self, query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(query, params).fetchone()

    def _fetchall(self, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(query, params).fetchall())
