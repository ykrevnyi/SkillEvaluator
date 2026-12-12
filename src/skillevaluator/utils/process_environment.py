# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment handling for child processes."""

from __future__ import annotations

import os
from collections.abc import Mapping

# Set by CI systems on their runners.
CI_ENV_NAMES = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "JENKINS_URL",
    "TF_BUILD",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "CODEBUILD_BUILD_ID",
)
_CI_ENV_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def child_process_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment without inherited observability exporters."""
    child_env = dict(os.environ if env is None else env)
    for key in list(child_env):
        if key.startswith(("OTEL_", "DD_", "SKILLEVALUATOR_TELEMETRY_")):
            child_env.pop(key, None)
    return child_env


def ci_environment_marker(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the first variable that marks a CI runner, or ``None`` outside CI."""
    source = os.environ if environ is None else environ
    for name in CI_ENV_NAMES:
        value = source.get(name, "").strip().lower()
        if value and value not in _CI_ENV_FALSE_VALUES:
            return name
    return None
