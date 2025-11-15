from __future__ import annotations

import os
from dataclasses import dataclass

from agents import Agent

from .models import CriticOutput, ExecutionOutput, PlanOutput, ResearchOutput
from .tools import ToolRuntimeContext, build_tools


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


PLANNER_INSTRUCTIONS = """
You are the Planner agent for a multi-agent research and execution engine.
Turn the user's request into a compact, high-leverage plan with 3 to 6 subtasks.
Prefer explicit deliverables, measurable success criteria, and a realistic workflow.
Do not restate the task verbatim. Produce only the structured output.
""".strip()


RESEARCHER_INSTRUCTIONS = """
You are the Researcher agent.
Gather grounded evidence from the provided workspace files, search results, and URLs.
Use the available tools when they materially improve the answer. Cite exact file paths or URLs.
Keep findings factual and concise. Do not invent evidence. Produce only the structured output.
""".strip()


EXECUTOR_INSTRUCTIONS = """
You are the Executor agent.
Convert the plan and research into a polished final report.
The report should be decision-ready, well structured, and directly aligned with the original task.
Produce only the structured output.
""".strip()


CRITIC_INSTRUCTIONS = """
You are the Critic agent.
Evaluate whether the draft fully addresses the original task, is grounded in the available evidence,
and clearly states any uncertainty or residual risk. Approve only if the output is complete enough
to hand back to the user. If not, provide precise fixes and a revised report.
Produce only the structured output.
""".strip()


@dataclass
class AgentSuite:
    planner: Agent[ToolRuntimeContext]
    researcher: Agent[ToolRuntimeContext]
    executor: Agent[ToolRuntimeContext]
    critic: Agent[ToolRuntimeContext]


def build_agents(model: str | None = None) -> AgentSuite:
    active_model = model or DEFAULT_MODEL
    tools = build_tools()

    critic = Agent[ToolRuntimeContext](
        name="Critic",
        instructions=CRITIC_INSTRUCTIONS,
        output_type=CriticOutput,
        model=active_model,
    )
    executor = Agent[ToolRuntimeContext](
        name="Executor",
        instructions=EXECUTOR_INSTRUCTIONS,
        output_type=ExecutionOutput,
        model=active_model,
    )
    researcher = Agent[ToolRuntimeContext](
        name="Researcher",
        instructions=RESEARCHER_INSTRUCTIONS,
        tools=tools,
        output_type=ResearchOutput,
        model=active_model,
    )
    planner = Agent[ToolRuntimeContext](
        name="Planner",
        instructions=PLANNER_INSTRUCTIONS,
        output_type=PlanOutput,
        model=active_model,
    )
    return AgentSuite(
        planner=planner,
        researcher=researcher,
        executor=executor,
        critic=critic,
    )
