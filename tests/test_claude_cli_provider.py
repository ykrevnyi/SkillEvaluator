# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SKILL_EVAL_LLM_PROVIDER=claude_cli: LLM calls through the Claude Code CLI on a subscription login."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from skillevaluator import provider_config
from skillevaluator.inference import claude_cli
from skillevaluator.inference.client import LLMClient
from skillevaluator.inference.types import LLMClientError, LLMClientRefusedError
from skillevaluator.provider_config import ProviderConfig, ProviderConfigurationError
from skillevaluator.tier3 import commands
from skillevaluator.tier3.harbor import runner

_TOKEN = "sk-ant-oat01-judge-subscription-token"
_SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
_FAKE_CLI = """#!{python}
import json, os, sys
from pathlib import Path
here = Path(__file__).resolve().parent
record = {{"argv": sys.argv[1:], "env": dict(os.environ), "stdin": sys.stdin.read(), "cwd": os.getcwd()}}
calls = here / "calls.jsonl"
with calls.open("a") as handle:
    handle.write(json.dumps(record) + "\\n")
reply = json.loads((here / "reply.json").read_text())
print(json.dumps(reply))
sys.exit(1 if reply.get("is_error") else 0)
"""


class FakeCli:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def reply(self, **fields: object) -> None:
        payload = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", **fields}
        (self.directory / "reply.json").write_text(json.dumps(payload))

    @property
    def calls(self) -> list[dict]:
        path = self.directory / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeCli:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "claude"
    script.write_text(_FAKE_CLI.format(python=sys.executable))
    script.chmod(0o755)
    for name in ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "JENKINS_URL", "TF_BUILD", "BUILDKITE", "TEAMCITY_VERSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CODEBUILD_BUILD_ID", raising=False)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY", "SKILL_EVAL_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "claude_cli")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", _TOKEN)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://should-not-reach.example")
    cli = FakeCli(bin_dir)
    cli.reply(result="Done")
    return cli


# -- provider resolution ------------------------------------------------------


def test_claude_cli_resolves_with_the_token_and_the_claude_default() -> None:
    config = provider_config.resolve_llm_provider(
        {"SKILL_EVAL_LLM_PROVIDER": "claude_cli", "CLAUDE_CODE_OAUTH_TOKEN": _TOKEN}
    )

    assert config.provider == "claude_cli"
    assert config.model == provider_config.CHAT_DEFAULT_ANTHROPIC
    assert config.api_key == _TOKEN
    assert config.base_url is None
    assert config.credential_env == "CLAUDE_CODE_OAUTH_TOKEN"


def test_claude_cli_requires_the_token() -> None:
    with pytest.raises(ProviderConfigurationError, match="CLAUDE_CODE_OAUTH_TOKEN"):
        provider_config.resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "claude_cli"})


def test_claude_cli_is_never_selected_automatically() -> None:
    with pytest.raises(ProviderConfigurationError):
        provider_config.resolve_llm_provider({"CLAUDE_CODE_OAUTH_TOKEN": _TOKEN})


@pytest.mark.parametrize("ci_name", ["CI", "GITHUB_ACTIONS"])
def test_claude_cli_is_refused_in_ci(ci_name: str) -> None:
    with pytest.raises(ProviderConfigurationError, match=rf"refused in CI \({ci_name} is set\)"):
        provider_config.resolve_llm_provider(
            {"SKILL_EVAL_LLM_PROVIDER": "claude_cli", "CLAUDE_CODE_OAUTH_TOKEN": _TOKEN, ci_name: "true"}
        )


def test_claude_cli_provides_no_embeddings() -> None:
    with pytest.raises(ProviderConfigurationError, match="SKILL_EVAL_EMBEDDING_PROVIDER is required"):
        provider_config.resolve_embedding_provider(
            {"SKILL_EVAL_LLM_PROVIDER": "claude_cli", "CLAUDE_CODE_OAUTH_TOKEN": _TOKEN}
        )


# -- host client ----------------------------------------------------------------


def test_client_sends_the_prompt_to_an_isolated_tool_less_cli(fake_cli: FakeCli) -> None:
    reply = LLMClient(model="claude-haiku-5-5").completions("System text", "User prompt")

    assert reply == "Done"
    (call,) = fake_cli.calls
    assert call["stdin"] == "User prompt"
    assert call["argv"][:4] == ["-p", "--model", "claude-haiku-5-5", "--output-format"]
    assert call["argv"][call["argv"].index("--tools") + 1] == ""
    assert call["argv"][call["argv"].index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in call["argv"]
    assert "--no-session-persistence" in call["argv"]
    assert call["argv"][call["argv"].index("--system-prompt") + 1] == "System text"
    assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == _TOKEN
    assert call["env"]["CLAUDE_CONFIG_DIR"] == call["env"]["HOME"]
    assert Path(call["env"]["HOME"]).resolve() == Path(call["cwd"]).resolve()
    assert not any(name.startswith("ANTHROPIC_") for name in call["env"])
    assert _TOKEN not in " ".join(call["argv"])


def test_client_passes_the_schema_and_returns_the_structured_reply(fake_cli: FakeCli) -> None:
    fake_cli.reply(result="ignored", structured_output={"score": 1})

    reply = LLMClient().completions("System", "Prompt", response_schema=_SCHEMA)

    assert json.loads(reply) == {"score": 1}
    argv = fake_cli.calls[0]["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == _SCHEMA


def test_client_reports_a_missing_model_as_model_not_found(fake_cli: FakeCli) -> None:
    fake_cli.reply(is_error=True, api_error_status=404, result="There's an issue with the selected model")

    with pytest.raises(claude_cli.ClaudeCliError, match="model not found") as raised:
        LLMClient(model="claude-nope", max_retries=0).completions("System", "Prompt")

    assert raised.value.status_code == 404


def test_client_maps_a_refusal(fake_cli: FakeCli) -> None:
    fake_cli.reply(result="", stop_reason="refusal")

    with pytest.raises(LLMClientRefusedError):
        LLMClient(max_retries=0).completions("System", "Prompt")


def test_client_without_a_cli_on_path_fails_clearly(fake_cli: FakeCli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    with pytest.raises(LLMClientError, match="Claude Code CLI"):
        LLMClient(max_retries=0).completions("System", "Prompt")


def test_chat_history_is_quoted_as_a_transcript(fake_cli: FakeCli) -> None:
    LLMClient().chat(
        [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "follow-up"},
        ]
    )

    stdin = fake_cli.calls[0]["stdin"]
    assert "User: first question" in stdin
    assert "Assistant: first answer" in stdin
    assert stdin.endswith("follow-up")


# -- Tier 3 verifier judge -------------------------------------------------------


def test_verifier_judge_uses_the_cli(fake_cli: FakeCli, harbor_eval_template) -> None:
    fake_cli.reply(result="ignored", structured_output={"score": 1})

    content, error = harbor_eval_template.call_public_llm(
        "Judge this", model="claude-haiku-5-5", response_schema=_SCHEMA
    )

    assert error is None
    assert json.loads(content) == {"score": 1}
    (call,) = fake_cli.calls
    assert call["stdin"] == "Judge this"
    assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == _TOKEN
    assert not any(name.startswith("ANTHROPIC_") for name in call["env"])


def test_verifier_judge_falls_back_when_the_model_is_missing(
    fake_cli: FakeCli, harbor_eval_template, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cli.reply(is_error=True, api_error_status=404, result="no such model")
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_MODELS", "claude-second")

    content, error = harbor_eval_template.call_public_llm("Judge this", model="claude-first")

    assert content is None
    assert "claude-first: model not found" in error
    assert "claude-second: model not found" in error
    assert [call["argv"][2] for call in fake_cli.calls] == ["claude-first", "claude-second"]


def test_verifier_judge_without_a_token_fails_without_starting_the_cli(
    fake_cli: FakeCli, harbor_eval_template, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")

    content, error = harbor_eval_template.call_public_llm("Judge this")

    assert content is None
    assert "CLAUDE_CODE_OAUTH_TOKEN is required" in error
    assert fake_cli.calls == []


def test_verifier_and_host_build_the_same_command(harbor_eval_template) -> None:
    for system_prompt, schema in (("You are a precise evaluation judge.", _SCHEMA), (None, None)):
        assert harbor_eval_template._claude_cli_argv("/bin/claude", "m", system_prompt, schema) == (
            claude_cli.claude_cli_argv("/bin/claude", model="m", system_prompt=system_prompt, response_schema=schema)
        )
    assert harbor_eval_template._CLAUDE_CLI_PASSTHROUGH_ENV == claude_cli._PASSTHROUGH_ENV


def test_verifier_redacts_the_token(harbor_eval_template, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", _TOKEN)

    assert _TOKEN not in harbor_eval_template._redact_configured_credentials(f"failed with {_TOKEN}")


# -- Tier 3 runner ---------------------------------------------------------------


def _claude_cli_provider() -> ProviderConfig:
    return ProviderConfig(
        provider="claude_cli",
        model="claude-haiku-5-5",
        api_key=_TOKEN,
        base_url=None,
        litellm_model="anthropic/claude-haiku-5-5",
        credential_env="CLAUDE_CODE_OAUTH_TOKEN",
    )


def test_verifier_environment_carries_the_token_under_its_own_name_only() -> None:
    environment = runner._provider_environment(_claude_cli_provider())

    assert environment["CLAUDE_CODE_OAUTH_TOKEN"] == _TOKEN
    assert environment["SKILL_EVAL_LLM_PROVIDER"] == "claude_cli"
    assert "OPENAI_API_KEY" not in environment
    assert "ANTHROPIC_API_KEY" not in environment
    assert runner._local_agent_credentials(_claude_cli_provider()) == {}


def test_judge_record_names_the_subscription_route() -> None:
    config = runner._judge_model_config(_claude_cli_provider(), {}, "default")

    assert config["provider"] == "claude_cli"
    assert config["auth"] == "claude_subscription"


@pytest.mark.parametrize("env_mode", ["docker", "kata", "e2b"])
def test_claude_cli_judge_is_refused_where_the_verifier_has_no_cli(env_mode: str) -> None:
    error = runner._claude_cli_judge_route_error(_claude_cli_provider(), env_mode=env_mode, grading_mode="default")

    assert error is not None and "--env-mode local" in error


@pytest.mark.parametrize(("env_mode", "grading_mode"), [("local", "default"), ("docker", "custom_only")])
def test_claude_cli_judge_is_allowed_locally_or_without_a_judge(env_mode: str, grading_mode: str) -> None:
    assert (
        runner._claude_cli_judge_route_error(_claude_cli_provider(), env_mode=env_mode, grading_mode=grading_mode)
        is None
    )


def test_claude_code_needs_the_subscription_opt_in_with_a_claude_cli_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKILLEVALUATOR_CLAUDE_CODE_OAUTH", raising=False)

    errors = runner._validate_agent_provider_credentials(
        _claude_cli_provider(), ["claude-code"], {}, {"claude-code": "public provider default"}, env_mode="local"
    )

    assert errors and "SKILLEVALUATOR_CLAUDE_CODE_OAUTH=1" in errors[0]


def test_claude_code_on_the_subscription_accepts_the_claude_cli_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner.os,
        "environ",
        {"PATH": "/usr/bin", "CLAUDE_CODE_OAUTH_TOKEN": _TOKEN, "SKILLEVALUATOR_CLAUDE_CODE_OAUTH": "1"},
    )

    plan = runner._resolve_agent_runtime_plan(
        provider=_claude_cli_provider(),
        agents=["claude-code"],
        models={"claude-code": "claude-haiku-5-5"},
        configured_runtime_env={},
        env_mode="local",
        model_sources={"claude-code": "public provider default"},
    )["claude-code"]

    assert plan.staged_env == {
        "CLAUDE_CODE_OAUTH_TOKEN": "${CLAUDE_CODE_OAUTH_TOKEN}",
        "CLAUDE_FORCE_OAUTH": "${CLAUDE_FORCE_OAUTH}",
    }


@pytest.mark.parametrize("agent", ["codex", "opencode"])
def test_other_agents_are_unsupported_with_a_claude_cli_evaluator(agent: str) -> None:
    errors = runner._validate_agent_provider_credentials(
        _claude_cli_provider(), [agent], {}, {agent: "CLI"}, env_mode="local"
    )

    assert errors and "claude_cli does not support live agent(s)" in errors[0]


def test_claude_cli_defaults_to_the_claude_code_agent() -> None:
    assert commands.resolve_agents(None, provider="claude_cli") == ["claude-code"]


# -- other LLM stages ------------------------------------------------------------


def test_skillspector_stage_refuses_claude_cli_without_its_own_provider() -> None:
    from skillevaluator.validators.security import _claude_cli_bridge_refusal

    refusal = _claude_cli_bridge_refusal({"SKILL_EVAL_LLM_PROVIDER": "claude_cli"})

    assert refusal is not None and "SKILLSPECTOR_PROVIDER=claude_cli" in refusal
    assert (
        _claude_cli_bridge_refusal({"SKILL_EVAL_LLM_PROVIDER": "claude_cli", "SKILLSPECTOR_PROVIDER": "openai"}) is None
    )
    assert _claude_cli_bridge_refusal({"SKILL_EVAL_LLM_PROVIDER": "openai"}) is None


def test_console_names_the_missing_skillspector_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.reporting.console_ui import _skillspector_adapter_fix

    monkeypatch.delenv("SKILLSPECTOR_PROVIDER", raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "claude_cli")

    reason, actions = _skillspector_adapter_fix([])

    assert "not bridged to SkillSpector" in reason
    assert actions == ["export SKILLSPECTOR_PROVIDER=claude_cli to run it on your claude login"]
