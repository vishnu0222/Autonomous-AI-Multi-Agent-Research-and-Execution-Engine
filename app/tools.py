from __future__ import annotations

import json
import shlex
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agents import RunContextWrapper, function_tool

if TYPE_CHECKING:
    from .db import Database


MAX_PREVIEW_CHARS = 800
BLOCKED_SHELL_TOKENS = {"|", "&", ";", ">", "<", "`", "$("}
ALLOWED_EXECUTABLES = {
    "python",
    "python3",
    "pytest",
    "ls",
    "pwd",
    "wc",
    "head",
    "tail",
    "sed",
    "cat",
    "rg",
}


@dataclass
class ToolRuntimeContext:
    run_id: str
    step_id: int
    workspace_root: Path
    db: Database


def _ensure_in_workspace(workspace_root: Path, candidate: str) -> Path:
    root = workspace_root.resolve()
    resolved = (root / candidate).resolve()
    resolved.relative_to(root)
    return resolved


def _preview(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, indent=2, ensure_ascii=True)
    return text[:MAX_PREVIEW_CHARS]


def _log_tool(ctx: RunContextWrapper[ToolRuntimeContext], name: str, args: dict[str, Any], result: Any) -> None:
    runtime = ctx.context
    runtime.db.log_tool_event(
        run_id=runtime.run_id,
        step_id=runtime.step_id,
        tool_name=name,
        arguments=args,
        result_preview=_preview(result),
    )


@function_tool
def list_workspace_files(
    ctx: RunContextWrapper[ToolRuntimeContext],
    directory: str = ".",
    pattern: str = "*",
    limit: int = 50,
) -> str:
    """List files inside the workspace so the agent can discover available context."""
    workspace_dir = _ensure_in_workspace(ctx.context.workspace_root, directory)
    files = [
        str(path.relative_to(ctx.context.workspace_root))
        for path in sorted(workspace_dir.glob(pattern))
        if path.is_file()
    ][:limit]
    result = "\n".join(files) if files else "No matching files found."
    _log_tool(
        ctx,
        "list_workspace_files",
        {"directory": directory, "pattern": pattern, "limit": limit},
        result,
    )
    return result


@function_tool
def read_text_file(
    ctx: RunContextWrapper[ToolRuntimeContext],
    path: str,
    max_chars: int = 6000,
) -> str:
    """Read a UTF-8 text file from the workspace."""
    target = _ensure_in_workspace(ctx.context.workspace_root, path)
    text = target.read_text(encoding="utf-8")[:max_chars]
    _log_tool(ctx, "read_text_file", {"path": path, "max_chars": max_chars}, text)
    return text


@function_tool
def search_workspace(
    ctx: RunContextWrapper[ToolRuntimeContext],
    query: str,
    limit: int = 10,
) -> str:
    """Search the workspace using ripgrep for relevant references."""
    rg_path = subprocess.run(
        ["which", "rg"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not rg_path:
        result = "ripgrep is not installed in the runtime environment."
        _log_tool(ctx, "search_workspace", {"query": query, "limit": limit}, result)
        return result
    completed = subprocess.run(
        [rg_path, "-n", "--hidden", "--glob", "!data/*", query, str(ctx.context.workspace_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = completed.stdout.splitlines()[:limit]
    result = "\n".join(lines) if lines else "No matches found."
    _log_tool(ctx, "search_workspace", {"query": query, "limit": limit}, result)
    return result


@function_tool
def fetch_url_text(
    ctx: RunContextWrapper[ToolRuntimeContext],
    url: str,
    max_chars: int = 4000,
) -> str:
    """Fetch the text body of a public URL for evidence gathering."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("Only http:// and https:// URLs are supported")
    with urllib.request.urlopen(url, timeout=15) as response:
        payload = response.read(max_chars)
    text = payload.decode("utf-8", errors="ignore")[:max_chars]
    _log_tool(ctx, "fetch_url_text", {"url": url, "max_chars": max_chars}, text)
    return text


@function_tool
def run_workspace_command(
    ctx: RunContextWrapper[ToolRuntimeContext],
    command: str,
    timeout_seconds: int = 15,
) -> str:
    """Run a restricted read-oriented command inside the workspace."""
    if any(token in command for token in BLOCKED_SHELL_TOKENS):
        raise ValueError("Shell control operators and substitutions are not allowed")
    parts = shlex.split(command)
    if not parts:
        raise ValueError("Command cannot be empty")
    executable_name = Path(parts[0]).name
    if executable_name not in ALLOWED_EXECUTABLES:
        raise ValueError(f"Executable '{executable_name}' is not allowed")
    if executable_name in {"python", "python3"} and len(parts) > 1 and parts[1].endswith(".py"):
        _ensure_in_workspace(ctx.context.workspace_root, parts[1])
    completed = subprocess.run(
        parts,
        cwd=ctx.context.workspace_root,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    output = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
    result = output.strip()[:4000] or f"Command exited with code {completed.returncode} and no output."
    _log_tool(
        ctx,
        "run_workspace_command",
        {"command": command, "timeout_seconds": timeout_seconds},
        result,
    )
    return result


def build_tools() -> list[Any]:
    return [
        list_workspace_files,
        read_text_file,
        search_workspace,
        fetch_url_text,
        run_workspace_command,
    ]
