# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one LLM request through the Claude Code CLI on the operator's subscription login.

The ``claude_cli`` provider never sends the subscription token to an API itself:
the token reaches the ``claude`` CLI only through ``CLAUDE_CODE_OAUTH_TOKEN`` in
its environment. Each request runs in a fresh, empty configuration directory
with no tools, settings, MCP servers or session persistence, so the operator's
own Claude Code setup (hooks, plugins, CLAUDE.md) never reaches the request.
The Harbor verifier template keeps a stdlib-only copy of :func:`claude_cli_argv`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from skillevaluator.inference.types import LLMClientError, LLMClientRefusedError, LLMClientTruncatedError

CLAUDE_CLI_PROVIDER = "claude_cli"
CLAUDE_CODE_OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
CLAUDE_CLI_DEFAULT_TIMEOUT_SECONDS = 300.0
# Host variables the CLI may need to reach Anthropic; everything else is withheld.
_PASSTHROUGH_ENV = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "NO_PROXY",
    "no_proxy",
)
_STDERR_LIMIT = 500


class ClaudeCliError(LLMClientError):
    """A failed Claude Code CLI request; ``status_code`` is the API status the CLI reported, if any."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def claude_cli_argv(
    executable: str,
    *,
    model: str,
    system_prompt: str | None,
    response_schema: dict[str, Any] | None,
) -> list[str]:
    """Return the ``claude -p`` command for one tool-less request; the prompt goes on stdin."""
    argv = [
        executable,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--disable-slash-commands",
    ]
    if system_prompt:
        argv.extend(["--system-prompt", system_prompt])
    if response_schema is not None:
        argv.extend(["--json-schema", json.dumps(response_schema, separators=(",", ":"), sort_keys=True)])
    return argv


def claude_cli_env(token: str, config_dir: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the CLI's whole environment: the subscription token and no Anthropic API credential."""
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in _PASSTHROUGH_ENV if source.get(name)}
    env.update(
        {
            "HOME": config_dir,
            "CLAUDE_CONFIG_DIR": config_dir,
            "TMPDIR": config_dir,
            CLAUDE_CODE_OAUTH_TOKEN_ENV: token,
            "DISABLE_TELEMETRY": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
    )
    return env


def find_claude_cli(environ: Mapping[str, str] | None = None) -> str:
    """Return the absolute path of the ``claude`` CLI on PATH."""
    source = os.environ if environ is None else environ
    found = shutil.which("claude", path=source.get("PATH") or os.defpath)
    if not found or not Path(found).is_absolute():
        raise LLMClientError(
            "SKILL_EVAL_LLM_PROVIDER=claude_cli needs the Claude Code CLI (`claude`) at an absolute PATH entry."
        )
    return found


def parse_claude_cli_output(stdout: str, *, model: str) -> str:
    """Return the reply text from ``claude -p --output-format json`` output, or raise ClaudeCliError."""
    try:
        result = json.loads(stdout)
    except ValueError:
        raise ClaudeCliError("Claude Code CLI returned output that is not JSON") from None
    if not isinstance(result, dict):
        raise ClaudeCliError("Claude Code CLI returned output that is not a JSON object")
    if result.get("is_error"):
        status = result.get("api_error_status")
        status = status if isinstance(status, int) and not isinstance(status, bool) else None
        detail = str(result.get("result") or result.get("subtype") or "request failed")[:_STDERR_LIMIT]
        if status == 404:
            # The shared fallback logic treats this wording as a missing model.
            detail = f"model not found: {model}: {detail}"
        prefix = f"HTTP {status}: " if status is not None else ""
        raise ClaudeCliError(f"Claude Code CLI request failed: {prefix}{detail}", status_code=status)
    structured = result.get("structured_output")
    text = json.dumps(structured) if structured is not None else result.get("result")
    text = text.strip() if isinstance(text, str) else ""
    stop_reason = result.get("stop_reason")
    if stop_reason == "refusal":
        raise LLMClientRefusedError("Claude Code CLI: the model declined the request (stop reason: refusal)")
    if stop_reason == "max_tokens":
        raise LLMClientTruncatedError("Claude Code CLI reply stopped at the output-token limit", text)
    return text


def run_claude_cli(
    prompt: str,
    *,
    model: str,
    token: str,
    system_prompt: str | None = None,
    response_schema: dict[str, Any] | None = None,
    timeout: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Send ``prompt`` to ``model`` through the Claude Code CLI and return the reply text."""
    if not token:
        raise LLMClientError(f"SKILL_EVAL_LLM_PROVIDER=claude_cli requires {CLAUDE_CODE_OAUTH_TOKEN_ENV}.")
    executable = find_claude_cli(environ)
    argv = claude_cli_argv(executable, model=model, system_prompt=system_prompt, response_schema=response_schema)
    with tempfile.TemporaryDirectory(prefix="skillevaluator-claude-cli-") as config_dir:
        try:
            completed = subprocess.run(  # nosec B603 - fixed argv, no shell
                argv,
                input=prompt,
                capture_output=True,
                text=True,
                cwd=config_dir,
                env=claude_cli_env(token, config_dir, environ),
                timeout=timeout or CLAUDE_CLI_DEFAULT_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ClaudeCliError("Claude Code CLI request timed out") from None
        except OSError as exc:
            raise ClaudeCliError(f"Claude Code CLI could not start: {exc.strerror or type(exc).__name__}") from None
    if completed.stdout.strip():
        return parse_claude_cli_output(completed.stdout, model=model)
    detail = completed.stderr.strip()[:_STDERR_LIMIT] or f"exit status {completed.returncode}"
    raise ClaudeCliError(f"Claude Code CLI request failed: {detail}")
