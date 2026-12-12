# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential-name policy shared by MCP probes and Harbor staging."""

import os
from collections.abc import Mapping

from skillevaluator.provider_config import CREDENTIAL_EXPIRY_ENV, CREDENTIAL_SOURCE_ENV

GKE_ALLOW_WORKLOAD_IDENTITY_ENV = "SKILLEVALUATOR_GKE_ALLOW_WORKLOAD_IDENTITY"
# Opt-in that runs the claude-code agent on the operator's Claude subscription
# login (CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`) instead of an API key.
CLAUDE_CODE_OAUTH_OPT_IN_ENV = "SKILLEVALUATOR_CLAUDE_CODE_OAUTH"
CLAUDE_CODE_OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
CLAUDE_FORCE_OAUTH_ENV = "CLAUDE_FORCE_OAUTH"
VERIFIER_JUDGE_MODEL_ENV_VARS = frozenset({"LLM_JUDGE_MODEL", "SKILL_EVAL_JUDGE_MODEL"})
OPERATOR_OWNED_AGENT_ENV = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        CLAUDE_CODE_OAUTH_TOKEN_ENV,
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        CLAUDE_FORCE_OAUTH_ENV,
        "CLOUD_ML_REGION",
        "CODEX_API_KEY",
        "GCP_PROJECT",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "NVIDIA_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        CREDENTIAL_EXPIRY_ENV,
        CREDENTIAL_SOURCE_ENV,
        GKE_ALLOW_WORKLOAD_IDENTITY_ENV,
    }
)
_OPERATOR_SECRET_PREFIXES = (
    "AIMLAPI_",
    "ANTHROPIC_",
    "AWS_",
    "AZURE_OPENAI_",
    "CLAUDE_CODE_",
    "DAYTONA_",
    "E2B_",
    "GCLOUD_",
    "GCP_",
    "GEMINI_",
    "GOOGLE_",
    "MODAL_",
    "NVIDIA_",
    "OPENAI_",
    "OPENROUTER_",
    "RUNLOOP_",
    "SKILL_EVAL_",
    "SKILLEVALUATOR_",
)


def is_operator_owned_or_provider_secret(name: str) -> bool:
    """Return whether the name belongs to a protected operator or credential variable."""
    normalized = name.strip().upper()
    return (
        normalized in OPERATOR_OWNED_AGENT_ENV
        or normalized in VERIFIER_JUDGE_MODEL_ENV_VARS
        or normalized == "KUBECONFIG"
        or normalized.startswith(_OPERATOR_SECRET_PREFIXES)
    )


def claude_code_subscription_selected(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the operator opted claude-code into the subscription login.

    Only the explicit opt-in selects it; a CLAUDE_CODE_OAUTH_TOKEN alone never does.
    """
    source = os.environ if environ is None else environ
    return source.get(CLAUDE_CODE_OAUTH_OPT_IN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
