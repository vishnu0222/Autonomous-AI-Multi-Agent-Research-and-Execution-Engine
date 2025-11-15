from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, status

from .db import Database
from .models import (
    ResumeRunRequest,
    RunCreateRequest,
    RunDetail,
    RunExecutionResponse,
    RunSummary,
    StepSummaryRecord,
)
from .orchestrator import AgentRunner, WorkflowOrchestrator


def _final_report_preview(report: str | None, max_chars: int = 800) -> str | None:
    if report is None:
        return None
    compact = report.strip()
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars].rstrip()}..."


def _to_execution_response(run: RunDetail) -> RunExecutionResponse:
    return RunExecutionResponse(
        id=run.id,
        task=run.task,
        status=run.status,
        current_stage=run.current_stage,
        created_at=run.created_at,
        updated_at=run.updated_at,
        workspace_root=run.workspace_root,
        max_revision_rounds=run.max_revision_rounds,
        critic_verdict=run.critic_verdict,
        error=run.error,
        final_report_preview=_final_report_preview(run.final_report),
        step_count=len(run.steps),
        detail_endpoint=f"/runs/{run.id}",
        steps=[
            StepSummaryRecord(
                sequence=step.sequence,
                stage=step.stage,
                agent_name=step.agent_name,
                status=step.status,
                tool_event_count=len(step.tool_events),
                started_at=step.started_at,
                completed_at=step.completed_at,
            )
            for step in run.steps
        ],
    )


def create_app(
    *,
    db_path: str | None = None,
    runner: AgentRunner | None = None,
    workspace_root: str | None = None,
) -> FastAPI:
    database_path = db_path or os.getenv("DATABASE_PATH", "data/agent_runs.db")
    database = Database(database_path)
    database.initialize()

    orchestrator = WorkflowOrchestrator(
        database,
        runner=runner,
        workspace_root=workspace_root or os.getenv("WORKSPACE_ROOT", str(Path.cwd())),
    )
    app = FastAPI(
        title="Autonomous AI Multi-Agent Research and Execution Engine",
        version="0.1.0",
    )
    app.state.db = database
    app.state.orchestrator = orchestrator

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "name": "Autonomous AI Multi-Agent Research and Execution Engine",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/runs", response_model=list[RunSummary])
    async def list_runs() -> list[RunSummary]:
        return database.list_runs()

    @app.get("/runs/{run_id}", response_model=RunDetail)
    async def get_run(run_id: str) -> RunDetail:
        run = database.get_run_detail(run_id)
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        return run

    @app.post("/runs", response_model=RunExecutionResponse, status_code=status.HTTP_201_CREATED)
    async def create_run(request: RunCreateRequest) -> RunExecutionResponse:
        workspace = str(Path(request.workspace_root or orchestrator.default_workspace_root).resolve())
        run_id = database.create_run(request, workspace)
        if not request.execute_immediately:
            run = database.get_run_detail(run_id)
            if run is None:
                raise HTTPException(status_code=500, detail="Run creation failed")
            return _to_execution_response(run)
        try:
            return _to_execution_response(await orchestrator.execute_run(run_id))
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"message": str(exc), "run_id": run_id},
            ) from exc

    @app.post("/runs/{run_id}/resume", response_model=RunExecutionResponse)
    async def resume_run(run_id: str, request: ResumeRunRequest) -> RunExecutionResponse:
        existing = database.get_run_detail(run_id)
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        if not request.execute_immediately:
            return _to_execution_response(existing)
        try:
            return _to_execution_response(await orchestrator.execute_run(run_id))
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"message": str(exc), "run_id": run_id},
            ) from exc

    return app


app = create_app()
