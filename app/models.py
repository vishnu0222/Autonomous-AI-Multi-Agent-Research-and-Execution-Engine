from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"


class StageName(str, Enum):
    PLAN = "plan"
    RESEARCH = "research"
    EXECUTE = "execute"
    CRITIQUE = "critique"
    REVISE = "revise"


class CriticVerdict(str, Enum):
    APPROVED = "approved"
    REVISE = "revise"


class Subtask(BaseModel):
    title: str
    goal: str
    success_criteria: str
    owner: str = Field(description="The most suitable agent role for this subtask.")


class PlanOutput(BaseModel):
    problem_statement: str
    execution_strategy: str
    subtasks: list[Subtask]
    completion_definition: str


class ResearchFinding(BaseModel):
    claim: str
    evidence: str
    source: str


class ResearchOutput(BaseModel):
    summary: str
    findings: list[ResearchFinding]
    open_questions: list[str]
    recommended_focus: list[str]


class ExecutionOutput(BaseModel):
    report_markdown: str
    completed_subtasks: list[str]
    deliverables: list[str]
    residual_risks: list[str]


class CriticOutput(BaseModel):
    verdict: CriticVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    strengths: list[str]
    issues: list[str]
    required_fixes: list[str]
    final_report_markdown: str

#RunCreateRequest defines the expected structure of the request body when creating a new run, including validation for the task field to ensure it contains sufficient detail.
class RunCreateRequest(BaseModel):
    task: str = Field(min_length=10, description="The long-form task to execute.")
    context_files: list[str] = Field(default_factory=list)
    reference_urls: list[str] = Field(default_factory=list)
    workspace_root: str | None = Field(
        default=None,
        description="Optional workspace root to constrain file and command tools.",
    )
    max_revision_rounds: int = Field(default=1, ge=0, le=3)
    execute_immediately: bool = True

    @field_validator("task")
    @classmethod
    def validate_task(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("task must contain at least 10 non-whitespace characters")
        return cleaned


class ResumeRunRequest(BaseModel):
    execute_immediately: bool = True


class ToolEventRecord(BaseModel):
    id: int
    tool_name: str
    arguments: dict[str, Any]
    result_preview: str
    created_at: str


class StepRecord(BaseModel):
    id: int
    sequence: int
    stage: StageName
    agent_name: str
    status: str
    input_text: str
    output_text: str | None = None
    structured_output: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    error: str | None = None
    started_at: str
    completed_at: str | None = None
    tool_events: list[ToolEventRecord] = Field(default_factory=list)


class RunSummary(BaseModel):
    id: str
    task: str
    status: RunStatus
    current_stage: str | None = None
    created_at: str
    updated_at: str


class RunDetail(RunSummary):
    workspace_root: str
    max_revision_rounds: int
    final_report: str | None = None
    critic_verdict: CriticVerdict | None = None
    error: str | None = None
    request: dict[str, Any]
    steps: list[StepRecord] = Field(default_factory=list)


class StepSummaryRecord(BaseModel):
    sequence: int
    stage: StageName
    agent_name: str
    status: str
    tool_event_count: int = 0
    started_at: str
    completed_at: str | None = None


class RunExecutionResponse(RunSummary):
    workspace_root: str
    max_revision_rounds: int
    critic_verdict: CriticVerdict | None = None
    error: str | None = None
    final_report_preview: str | None = None
    step_count: int
    detail_endpoint: str
    steps: list[StepSummaryRecord] = Field(default_factory=list)
