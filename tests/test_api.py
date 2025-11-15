from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.models import CriticOutput, CriticVerdict, ExecutionOutput, PlanOutput, ResearchFinding, ResearchOutput, Subtask


class FakeResult:
    def __init__(self, final_output) -> None:
        self.final_output = final_output
        self.new_items = []
        self.raw_responses = []

    def final_output_as(self, cls, raise_if_incorrect_type: bool = False):
        if raise_if_incorrect_type and not isinstance(self.final_output, cls):
            raise TypeError(f"Expected {cls}, got {type(self.final_output)}")
        return self.final_output


class FakeRunner:
    requires_api_key = False

    def __init__(self) -> None:
        self.critic_calls = 0

    async def run(self, starting_agent, input, *, context, run_config):
        if starting_agent.name == "Planner":
            return FakeResult(
                PlanOutput(
                    problem_statement="Deliver a structured summary.",
                    execution_strategy="Plan, research, synthesize, critique.",
                    subtasks=[
                        Subtask(
                            title="Inspect inputs",
                            goal="Understand the task and available files.",
                            success_criteria="Relevant sources are identified.",
                            owner="Planner",
                        ),
                        Subtask(
                            title="Produce summary",
                            goal="Create a user-facing memo.",
                            success_criteria="Memo is complete and grounded.",
                            owner="Executor",
                        ),
                    ],
                    completion_definition="A final report with clear rationale is returned.",
                )
            )
        if starting_agent.name == "Researcher":
            return FakeResult(
                ResearchOutput(
                    summary="The workspace contains the required application modules.",
                    findings=[
                        ResearchFinding(
                            claim="The app exposes FastAPI endpoints.",
                            evidence="app/main.py defines /health, /runs, and /runs/{id}.",
                            source="app/main.py",
                        )
                    ],
                    open_questions=[],
                    recommended_focus=["Return a concise MVP summary."],
                )
            )
        if starting_agent.name == "Executor":
            return FakeResult(
                ExecutionOutput(
                    report_markdown="# Report\n\nThe service orchestrates planner, researcher, executor, and critic stages.",
                    completed_subtasks=["Inspect inputs", "Produce summary"],
                    deliverables=["Recommendation memo"],
                    residual_risks=["Live model quality depends on prompt tuning."],
                )
            )
        self.critic_calls += 1
        verdict = CriticVerdict.REVISE if self.critic_calls == 1 else CriticVerdict.APPROVED
        return FakeResult(
            CriticOutput(
                verdict=verdict,
                confidence=0.91,
                strengths=["The report is grounded."],
                issues=[] if verdict == CriticVerdict.APPROVED else ["Add a stronger closing summary."],
                required_fixes=[] if verdict == CriticVerdict.APPROVED else ["Tighten the conclusion."],
                final_report_markdown="# Final Report\n\nThe workflow is complete and ready for review.",
            )
        )


def test_run_creation_and_execution(tmp_path: Path) -> None:
    app = create_app(
        db_path=str(tmp_path / "runs.db"),
        runner=FakeRunner(),
        workspace_root=str(tmp_path),
    )
    client = TestClient(app)

    response = client.post(
        "/runs",
        json={
            "task": "Inspect the project and produce a recommendation summary for the MVP.",
            "max_revision_rounds": 1,
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["critic_verdict"] == "approved"
    assert payload["step_count"] == 6
    assert payload["steps"][0]["stage"] == "plan"
    assert payload["steps"][-1]["stage"] == "critique"
    assert payload["detail_endpoint"].startswith("/runs/")
    assert "final_report_preview" in payload


def test_resume_existing_run(tmp_path: Path) -> None:
    app = create_app(
        db_path=str(tmp_path / "runs.db"),
        runner=FakeRunner(),
        workspace_root=str(tmp_path),
    )
    client = TestClient(app)

    created = client.post(
        "/runs",
        json={
            "task": "Create a persisted run without executing it yet.",
            "execute_immediately": False,
        },
    )
    assert created.status_code == 201
    run_id = created.json()["id"]

    resumed = client.post(f"/runs/{run_id}/resume", json={"execute_immediately": True})
    assert resumed.status_code == 200
    payload = resumed.json()
    assert payload["id"] == run_id
    assert payload["status"] == "completed"

    detail = client.get(f"/runs/{run_id}")
    assert detail.status_code == 200
    assert "request" in detail.json()
