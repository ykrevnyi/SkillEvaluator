# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Claude Code subscription login for the claude-code agent."""

from __future__ import annotations

import pytest

from skillevaluator.provider_config import ProviderConfig
from skillevaluator.tier3.harbor import runner

_TOKEN = "sk-ant-oat01-subscription-token-for-tests"


def _provider(name: str) -> ProviderConfig:
    base_url = {
        "anthropic": "https://api.anthropic.com",
        "nv_build": "https://integrate.api.nvidia.com/v1",
        "openai": "https://api.openai.com/v1",
        "openai-compatible": "https://gateway.example/v1",
    }[name]
    model = "claude-sonnet-5-5" if name == "anthropic" else "provider-model"
    return ProviderConfig(
        provider=name,
        model=model,
        api_key="provider-key",
        base_url=base_url,
        litellm_model=f"{'anthropic' if name == 'anthropic' else 'openai'}/{model}",
    )


@pytest.fixture
def host_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    environ = {
        "PATH": "/usr/bin",
        "CLAUDE_CODE_OAUTH_TOKEN": _TOKEN,
        "SKILLEVALUATOR_CLAUDE_CODE_OAUTH": "1",
    }
    monkeypatch.setattr(runner.os, "environ", environ)
    return environ


def _plan(provider: str, env_mode: str, **overrides):
    arguments = {
        "provider": _provider(provider),
        "agents": ["claude-code"],
        "models": {"claude-code": "claude-haiku-5-5"},
        "configured_runtime_env": {},
        "env_mode": env_mode,
        "model_sources": {"claude-code": "CLI"},
    }
    arguments.update(overrides)
    return runner._resolve_agent_runtime_plan(**arguments)["claude-code"]


@pytest.mark.parametrize("env_mode", ["local", "docker"])
@pytest.mark.parametrize("provider", ["openai", "openai-compatible", "nv_build", "anthropic"])
def test_subscription_route_gives_claude_code_only_the_oauth_token(
    host_env: dict[str, str], provider: str, env_mode: str
) -> None:
    host_env["ANTHROPIC_API_KEY"] = "sk-ant-api-host-key"

    plan = _plan(provider, env_mode)

    assert plan.staged_env == {
        "CLAUDE_CODE_OAUTH_TOKEN": "${CLAUDE_CODE_OAUTH_TOKEN}",
        "CLAUDE_FORCE_OAUTH": "${CLAUDE_FORCE_OAUTH}",
    }
    assert plan.subprocess_env["CLAUDE_CODE_OAUTH_TOKEN"] == _TOKEN
    assert plan.subprocess_env["CLAUDE_FORCE_OAUTH"] == "1"
    assert plan.provider.provider == "anthropic"
    assert plan.provider.model == "claude-haiku-5-5"
    assert plan.provider.api_key is None
    assert plan.provider.base_url is None
    assert plan.provider.credential_env == "CLAUDE_CODE_OAUTH_TOKEN"


@pytest.mark.parametrize("provider", ["openai-compatible", "nv_build"])
def test_subscription_route_skips_the_gateway_and_bridge_wrappers(host_env: dict[str, str], provider: str) -> None:
    _ = host_env
    assert runner._agent_import_path(_provider(provider), "claude-code", "local") is None
    assert runner._agent_import_path(_provider(provider), "claude-code", "docker") is None


@pytest.mark.parametrize("provider", ["openai-compatible", "nv_build"])
def test_local_subscription_route_keeps_no_bridge_or_gateway_credential(
    host_env: dict[str, str], provider: str
) -> None:
    _ = host_env
    plan = _plan(provider, "local")

    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        assert name not in plan.staged_env
        assert name not in plan.subprocess_env


def test_token_without_the_opt_in_changes_nothing(host_env: dict[str, str]) -> None:
    del host_env["SKILLEVALUATOR_CLAUDE_CODE_OAUTH"]

    with pytest.raises(ValueError, match="independent ANTHROPIC_API_KEY"):
        _plan("openai", "docker")


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_a_false_opt_in_value_is_not_an_opt_in(host_env: dict[str, str], value: str) -> None:
    host_env["SKILLEVALUATOR_CLAUDE_CODE_OAUTH"] = value

    with pytest.raises(ValueError, match="independent ANTHROPIC_API_KEY"):
        _plan("openai", "docker")


def test_opt_in_without_a_token_is_refused(host_env: dict[str, str]) -> None:
    del host_env["CLAUDE_CODE_OAUTH_TOKEN"]

    with pytest.raises(ValueError, match=r"CLAUDE_CODE_OAUTH_TOKEN.*claude setup-token"):
        _plan("openai", "docker")


@pytest.mark.parametrize("ci_name", ["CI", "GITHUB_ACTIONS", "GITLAB_CI"])
def test_subscription_route_is_refused_in_ci(host_env: dict[str, str], ci_name: str) -> None:
    host_env[ci_name] = "true"

    with pytest.raises(ValueError, match=rf"{ci_name}.*API-key provider"):
        _plan("openai", "docker")


def test_subscription_route_is_refused_outside_local_and_docker(host_env: dict[str, str]) -> None:
    _ = host_env
    with pytest.raises(ValueError, match="--env-mode local, docker, or kata"):
        _plan("openai", "e2b")


def test_subscription_route_conflicts_with_vertex(host_env: dict[str, str]) -> None:
    host_env["CLAUDE_CODE_USE_VERTEX"] = "1"

    with pytest.raises(ValueError, match="CLAUDE_CODE_USE_VERTEX"):
        _plan("openai", "docker")


def test_local_subscription_route_conflicts_with_inherited_agent_keys(host_env: dict[str, str]) -> None:
    host_env["SKILLEVALUATOR_LOCAL_INHERIT_AGENT_KEYS"] = "1"

    with pytest.raises(ValueError, match="SKILLEVALUATOR_LOCAL_INHERIT_AGENT_KEYS"):
        _plan("anthropic", "local")


def test_non_anthropic_evaluator_still_needs_an_explicit_claude_model(host_env: dict[str, str]) -> None:
    _ = host_env
    with pytest.raises(ValueError, match="explicit Anthropic model"):
        _plan("openai", "docker", model_sources={"claude-code": "public provider default"})


def test_anthropic_evaluator_default_model_is_accepted(host_env: dict[str, str]) -> None:
    _ = host_env
    plan = _plan(
        "anthropic",
        "docker",
        models={"claude-code": "claude-sonnet-5-5"},
        model_sources={"claude-code": "public provider default"},
    )

    assert plan.provider.model == "claude-sonnet-5-5"


@pytest.mark.parametrize("name", ["CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_FORCE_OAUTH"])
def test_skill_runtime_env_cannot_supply_the_subscription_login(host_env: dict[str, str], name: str) -> None:
    _ = host_env
    with pytest.raises(ValueError, match="operator-owned"):
        _plan("openai", "docker", configured_runtime_env={name: "skill-value"})


def test_other_agents_keep_their_own_routes(host_env: dict[str, str]) -> None:
    _ = host_env
    plans = runner._resolve_agent_runtime_plan(
        provider=_provider("openai"),
        agents=["codex", "claude-code"],
        models={"codex": "gpt-5.5", "claude-code": "claude-haiku-5-5"},
        configured_runtime_env={},
        env_mode="docker",
        model_sources={"codex": "public provider default", "claude-code": "CLI"},
    )

    assert "CLAUDE_CODE_OAUTH_TOKEN" not in plans["codex"].staged_env
    assert plans["codex"].staged_env["OPENAI_API_KEY"] == "${OPENAI_API_KEY}"


def test_the_token_is_collected_for_redaction(host_env: dict[str, str]) -> None:
    _ = host_env
    plan = _plan("openai", "local")

    assert _TOKEN in runner._collector_secret_values({}, plan.subprocess_env)
