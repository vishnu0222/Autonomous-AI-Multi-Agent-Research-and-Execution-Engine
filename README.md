# Autonomous AI Multi-Agent Research and Execution Engine

Backend-only MVP for long-running task execution with:

- FastAPI for the API layer
- OpenAI Agents SDK for planner, researcher, executor, and critic agents
- SQLite for persistent run state, steps, and tool-call traces

## What It Does

Submit a long task and the service will:

1. Plan the work
2. Research the available files and URLs with tools
3. Execute a draft report
4. Critique the result and request a revision when needed
5. Persist every step in SQLite so the run can be resumed later

Each run stores:

- task input
- current status and stage
- agent-by-agent step outputs
- tool call trace
- final report

## Project Structure

```text
.
├── app
│   ├── agents.py
│   ├── db.py
│   ├── main.py
│   ├── models.py
│   ├── orchestrator.py
│   └── tools.py
├── eval.py
├── main.py
├── pyproject.toml
└── tests
    └── test_api.py
```

## Setup

1. Create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -e '.[dev]'
```

3. Create an environment file.

```bash
cp .env.example .env
```

4. Set your OpenAI API key in `.env`.

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini
DATABASE_PATH=data/agent_runs.db
WORKSPACE_ROOT=.
```

5. Load the environment variables.

```bash
set -a
source .env
set +a
```

## Run The Project

Use these commands from the project root:

```bash
cd "/Users/vishnu/Documents/Autonomous ai Multi-Agent Research and Execution Engine"
source .venv/bin/activate
set -a
source .env
set +a
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

## Quick Start Checks

Check that the server is up:

```bash
curl http://127.0.0.1:8000/
```

Expected response:

```json
{
  "name": "Autonomous AI Multi-Agent Research and Execution Engine",
  "docs": "/docs",
  "health": "/health"
}
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

Interactive API docs:

```bash
open http://127.0.0.1:8000/docs
```

## Main Endpoints

- `GET /`
- `GET /health`
- `GET /runs`
- `GET /runs/{run_id}`
- `POST /runs`
- `POST /runs/{run_id}/resume`

## Example Requests

### 1. Create and execute a run

```bash
curl -X POST http://127.0.0.1:8000/runs \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Read the repository files, summarize the current architecture, and produce an MVP recommendation memo.",
    "context_files": ["README.md", "app/orchestrator.py"],
    "reference_urls": [],
    "max_revision_rounds": 1
  }'
```

This returns a compact execution summary, not the full trace. Example shape:

```json
{
  "id": "0203b1dc-530f-4d6d-8b41-e1bc76c4b360",
  "task": "Read the repository files, summarize the current architecture, and produce an MVP recommendation memo.",
  "status": "completed",
  "current_stage": "critique",
  "workspace_root": "/absolute/path/to/project",
  "max_revision_rounds": 1,
  "critic_verdict": "approved",
  "final_report_preview": "# Project Summary Report ...",
  "step_count": 4,
  "detail_endpoint": "/runs/0203b1dc-530f-4d6d-8b41-e1bc76c4b360",
  "steps": [
    {
      "sequence": 1,
      "stage": "plan",
      "agent_name": "Planner",
      "status": "completed",
      "tool_event_count": 0,
      "started_at": "2026-01-01T00:00:00+00:00",
      "completed_at": "2026-01-01T00:00:03+00:00"
    }
  ]
}
```

### 2. Create a run without executing it yet

```bash
curl -X POST http://127.0.0.1:8000/runs \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Analyze the project and prepare a technical summary.",
    "execute_immediately": false
  }'
```

Use this when you want to persist the run first and resume it later.

### 3. List runs

```bash
curl http://127.0.0.1:8000/runs
```

This returns a list of saved runs with:

- `id`
- `task`
- `status`
- `current_stage`
- `created_at`
- `updated_at`

### 4. Get the full run detail and trace

```bash
curl http://127.0.0.1:8000/runs/<run_id>
```

Replace `<run_id>` with the `id` returned by `POST /runs`.

This is the detailed endpoint. It includes:

- original request
- full final report
- all steps
- step input and output text
- structured outputs
- tool events

### 5. Resume a saved run

```bash
curl -X POST http://127.0.0.1:8000/runs/<run_id>/resume \
  -H "Content-Type: application/json" \
  -d '{
    "execute_immediately": true
  }'
```

This resumes a previously created run and returns the same compact summary shape as `POST /runs`.

## Typical Usage Flow

1. Start the API with `uvicorn main:app --reload`
2. Call `POST /runs` with a task
3. Read the compact summary response
4. Copy the returned `id`
5. Call `GET /runs/{run_id}` if you want the full trace
6. Call `GET /runs` to see all saved runs
7. Call `POST /runs/{run_id}/resume` if you created the run with `execute_immediately: false`

## Postman Tips

- Set `Content-Type: application/json`
- Use `raw` request body mode
- Start with `GET /health`
- Use `POST /runs` for the main workflow
- Use `GET /runs/{run_id}` when you want the full detailed response, not the compact summary

## Eval Script

Run the built-in demo tasks against the live API:

```bash
python eval.py
```

Or point it at a custom task file:

```bash
python eval.py --task-file examples/tasks.json
```

## Test

The test suite uses a fake runner, so it does not require a live OpenAI key.

```bash
pytest
```

## Notes

- `POST /runs` returns a compact run summary.
- `GET /runs/{run_id}` returns the full run detail and trace.
- `fetch_url_text` depends on outbound network access from the machine running the API.
- `run_workspace_command` is intentionally restricted to a small allowlist of read-oriented commands.
- Resume behavior is stage-based: completed plan, research, and execution outputs are reused when a run is resumed.
