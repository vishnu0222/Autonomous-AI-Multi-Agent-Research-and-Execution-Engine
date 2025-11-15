from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

from agents import Agent, RunConfig, Runner

from .agents import AgentSuite, build_agents
from .db import Database
from .models import (
    CriticOutput,
    CriticVerdict,
    ExecutionOutput,
    PlanOutput,
    ResearchOutput,
    RunDetail,
    RunStatus,
    StageName,
)
from .tools import ToolRuntimeContext


class AgentRunner(Protocol):
    requires_api_key: bool

    async def run(
        self,
        starting_agent: Agent[ToolRuntimeContext],
        input: str,
        *,
        context: ToolRuntimeContext,
        run_config: RunConfig,
    ) -> Any: ...


class OpenAIRunnerAdapter:
    requires_api_key = True

    async def run(
        self,
        starting_agent: Agent[ToolRuntimeContext],
        input: str,
        *,
        context: ToolRuntimeContext,
        run_config: RunConfig,
    ) -> Any:
        return await Runner.run(
            starting_agent,
            input,
            context=context,
            run_config=run_config,
            max_turns=12,
        )


class WorkflowOrchestrator:
    def __init__(
        self,
        db: Database,
        *,
        runner: AgentRunner | None = None,
        workspace_root: str | None = None,
        model: str | None = None,
    ) -> None:
        self.db = db
        self.runner = runner or OpenAIRunnerAdapter()
        self.default_workspace_root = Path(workspace_root or os.getenv("WORKSPACE_ROOT", ".")).resolve()
        self.agents: AgentSuite = build_agents(model=model)

    def ensure_runtime_ready(self) -> None:
        if self.runner.requires_api_key and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required to execute agent runs")

    def _make_trace_id(self, run_id: str, stage: str, step_id: int) -> str:
        return f"{run_id}-{stage}-{step_id}"

    async def execute_run(self, run_id: str) -> RunDetail:
        run = self.db.get_run_detail(run_id)
        if run is None:
            raise ValueError(f"Run '{run_id}' was not found")
        if run.status == RunStatus.COMPLETED:
            return run

        request = self.db.get_run_request(run_id)
        if request is None:
            raise ValueError(f"Run request for '{run_id}' is missing")

        self.ensure_runtime_ready()
        self.db.update_run(run_id, status=RunStatus.RUNNING.value, error="")

        try:
            plan = self._restore_output(run_id, StageName.PLAN.value, PlanOutput)
            if plan is None:
                plan = await self._run_stage(
                    run_id=run_id,
                    stage=StageName.PLAN.value,
                    agent=self.agents.planner,
                    prompt=self._planner_prompt(request),
                    output_model=PlanOutput,
                    workspace_root=self._workspace_root_from_request(request),
                )

            research = self._restore_output(run_id, StageName.RESEARCH.value, ResearchOutput)
            if research is None:
                research = await self._run_stage(
                    run_id=run_id,
                    stage=StageName.RESEARCH.value,
                    agent=self.agents.researcher,
                    prompt=self._research_prompt(request, plan),
                    output_model=ResearchOutput,
                    workspace_root=self._workspace_root_from_request(request),
                )

            execution = self._restore_output(
                run_id,
                (StageName.REVISE.value, StageName.EXECUTE.value),
                ExecutionOutput,
            )
            if execution is None:
                execution = await self._run_stage(
                    run_id=run_id,
                    stage=StageName.EXECUTE.value,
                    agent=self.agents.executor,
                    prompt=self._execution_prompt(request, plan, research),
                    output_model=ExecutionOutput,
                    workspace_root=self._workspace_root_from_request(request),
                )

            max_revision_rounds = int(request.get("max_revision_rounds", 1))
            revision_rounds = self.db.count_successful_steps(run_id, StageName.REVISE.value)

            while True:
                critique = await self._run_stage(
                    run_id=run_id,
                    stage=StageName.CRITIQUE.value,
                    agent=self.agents.critic,
                    prompt=self._critique_prompt(request, plan, research, execution),
                    output_model=CriticOutput,
                    workspace_root=self._workspace_root_from_request(request),
                )
                if critique.verdict == CriticVerdict.APPROVED:
                    self.db.update_run(
                        run_id,
                        status=RunStatus.COMPLETED.value,
                        current_stage=StageName.CRITIQUE.value,
                        final_report=critique.final_report_markdown,
                        critic_verdict=critique.verdict.value,
                        error="",
                    )
                    return self._get_run_or_raise(run_id)

                if revision_rounds >= max_revision_rounds:
                    self.db.update_run(
                        run_id,
                        status=RunStatus.NEEDS_REVIEW.value,
                        current_stage=StageName.CRITIQUE.value,
                        final_report=critique.final_report_markdown,
                        critic_verdict=critique.verdict.value,
                        error="Critic requested further revisions after the configured retry budget.",
                    )
                    return self._get_run_or_raise(run_id)

                revision_rounds += 1
                execution = await self._run_stage(
                    run_id=run_id,
                    stage=StageName.REVISE.value,
                    agent=self.agents.executor,
                    prompt=self._revision_prompt(request, plan, research, execution, critique),
                    output_model=ExecutionOutput,
                    workspace_root=self._workspace_root_from_request(request),
                )
        except Exception as exc:
            self.db.update_run(
                run_id,
                status=RunStatus.FAILED.value,
                error=str(exc),
            )
            raise

    async def _run_stage(
        self,
        *,
        run_id: str,
        stage: str,
        agent: Agent[ToolRuntimeContext],
        prompt: str,
        output_model: type[Any],
        workspace_root: Path,
    ) -> Any:
        self.db.update_run(run_id, current_stage=stage, status=RunStatus.RUNNING.value)
        step_id = self.db.start_step(
            run_id,
            stage=stage,
            agent_name=agent.name,
            input_text=prompt,
            metadata={"model": getattr(agent, "model", None)},
        )
        runtime = ToolRuntimeContext(
            run_id=run_id,
            step_id=step_id,
            workspace_root=workspace_root,
            db=self.db,
        )
        run_config = RunConfig(
            workflow_name="multi-agent-research-engine",
            trace_id=self._make_trace_id(run_id, stage, step_id),
            group_id=run_id,
            trace_metadata={"stage": stage, "agent": agent.name},
        )
        try:
            result = await self.runner.run(
                agent,
                prompt,
                context=runtime,
                run_config=run_config,
            )
            output = result.final_output_as(output_model, raise_if_incorrect_type=True)
            metadata = {
                "raw_response_count": len(getattr(result, "raw_responses", [])),
                "new_item_count": len(getattr(result, "new_items", [])),
            }
            self.db.complete_step(
                step_id,
                status="completed",
                output_text=self._summarize_output(output),
                structured_output=output.model_dump(mode="json"),
                metadata=metadata,
            )
            return output
        except Exception as exc:
            self.db.complete_step(
                step_id,
                status="failed",
                error=str(exc),
                metadata={"stage": stage, "agent": agent.name},
            )
            raise

    def _restore_output(self, run_id: str, stage: tuple[str, ...] | str, model_cls: type[Any]) -> Any | None:
        step = self.db.get_latest_successful_step(run_id, stage)
        if not step or not step["structured_output"]:
            return None
        return model_cls.model_validate(step["structured_output"])

    def _workspace_root_from_request(self, request: dict[str, Any]) -> Path:
        root = Path(request.get("workspace_root") or self.default_workspace_root).resolve()
        return root

    def _planner_prompt(self, request: dict[str, Any]) -> str:
        return self._json_prompt(
            "Create a concrete execution plan for the following task.",
            {
                "task": request["task"],
                "context_files": request.get("context_files", []),
                "reference_urls": request.get("reference_urls", []),
                "workspace_root": request.get("workspace_root"),
            },
        )

    def _research_prompt(self, request: dict[str, Any], plan: PlanOutput) -> str:
        return self._json_prompt(
            "Research the task and plan. Use tools where helpful and cite exact evidence sources.",
            {
                "task": request["task"],
                "plan": plan.model_dump(mode="json"),
                "context_files": request.get("context_files", []),
                "reference_urls": request.get("reference_urls", []),
            },
        )

    def _execution_prompt(
        self,
        request: dict[str, Any],
        plan: PlanOutput,
        research: ResearchOutput,
    ) -> str:
        return self._json_prompt(
            "Produce the best possible final report from the plan and research.",
            {
                "task": request["task"],
                "plan": plan.model_dump(mode="json"),
                "research": research.model_dump(mode="json"),
            },
        )

    def _critique_prompt(
        self,
        request: dict[str, Any],
        plan: PlanOutput,
        research: ResearchOutput,
        execution: ExecutionOutput,
    ) -> str:
        return self._json_prompt(
            "Evaluate the current draft and either approve it or require targeted revisions.",
            {
                "task": request["task"],
                "plan": plan.model_dump(mode="json"),
                "research": research.model_dump(mode="json"),
                "draft_report": execution.model_dump(mode="json"),
            },
        )

    def _revision_prompt(
        self,
        request: dict[str, Any],
        plan: PlanOutput,
        research: ResearchOutput,
        execution: ExecutionOutput,
        critique: CriticOutput,
    ) -> str:
        return self._json_prompt(
            "Revise the draft to resolve the critic's issues while keeping the output grounded.",
            {
                "task": request["task"],
                "plan": plan.model_dump(mode="json"),
                "research": research.model_dump(mode="json"),
                "current_report": execution.model_dump(mode="json"),
                "critic_feedback": critique.model_dump(mode="json"),
            },
        )

    def _json_prompt(self, instruction: str, payload: dict[str, Any]) -> str:
        return f"{instruction}\n\nPayload:\n{json.dumps(payload, indent=2, ensure_ascii=True)}"

    def _summarize_output(self, output: Any) -> str:
        if isinstance(output, ExecutionOutput):
            return output.report_markdown
        if isinstance(output, CriticOutput):
            return output.final_report_markdown
        if hasattr(output, "model_dump_json"):
            return output.model_dump_json(indent=2)
        return str(output)

    def _get_run_or_raise(self, run_id: str) -> RunDetail:
        run = self.db.get_run_detail(run_id)
        if run is None:
            raise ValueError(f"Run '{run_id}' was not found")
        return run
