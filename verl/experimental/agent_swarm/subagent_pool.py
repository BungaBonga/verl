# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Frozen-subagent pool for PARL.

The orchestrator is the only policy that receives gradient updates. Subagents
are instantiated from fixed intermediate checkpoints (or external endpoints)
and treated as part of the environment. This module gives the orchestrator a
typed handle to those frozen policies without ever routing gradients through
them.

Design notes:
    - Each named subagent type maps to a (LLMServerClient, system_prompt,
      sampling_params, allowed_tools) tuple.
    - The default trainable LLMServerClient is *not* an acceptable backend for
      a subagent: that would re-couple gradients with subagent rollouts and
      reintroduce the credit-assignment ambiguity the paper avoids. The pool
      enforces this invariant.
    - Sampling params for subagents are independent of the orchestrator's
      sampling params (subagents typically use lower temperature).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from verl.workers.rollout.llm_server import LLMServerClient


@dataclass
class SubagentSpec:
    """Static description of a frozen subagent type."""

    name: str
    """Identifier used by the orchestrator when calling spawn_subagents."""

    description: str
    """Free-text capability description shown to the orchestrator. Used by the
    orchestrator's policy to decide which subagent type to instantiate."""

    system_prompt: str
    """System prompt the subagent runs with. Defines its specialization."""

    sampling_params: dict[str, Any] = field(default_factory=dict)
    """Sampling kwargs forwarded to the frozen LLMServerClient.generate call.
    Independent of the orchestrator's sampling params."""

    allowed_tools: Optional[list[str]] = None
    """Subset of orchestrator-side tools this subagent type may invoke. None
    means all tools are allowed; an empty list means no tools."""

    max_steps: int = 16
    """Hard cap on the subagent's own step count. The orchestrator's
    critical-steps accounting uses the actual step count, but this prevents
    runaway subagents from blocking the cohort."""


class SubagentPool:
    """Holds frozen subagent backends.

    Construction parameters:
        clients: mapping from subagent name -> LLMServerClient that points at a
            *frozen* checkpoint or external endpoint. The orchestrator's
            trainable client must NOT appear here.
        specs:   mapping from subagent name -> SubagentSpec.
        trainable_client_id: opaque id of the orchestrator's trainable client,
            used only for the invariant check.
    """

    def __init__(
        self,
        clients: dict[str, LLMServerClient],
        specs: dict[str, SubagentSpec],
        trainable_client_id: Optional[int] = None,
    ):
        if set(clients.keys()) != set(specs.keys()):
            raise ValueError(
                f"Subagent client and spec keys must match. clients={set(clients.keys())} "
                f"specs={set(specs.keys())}"
            )
        if trainable_client_id is not None:
            for name, client in clients.items():
                if id(client) == trainable_client_id:
                    raise ValueError(
                        f"Subagent '{name}' is bound to the trainable orchestrator client. "
                        "PARL requires subagents to be frozen; bind a separate LLMServerClient."
                    )
        self._clients = clients
        self._specs = specs

    @property
    def names(self) -> list[str]:
        return list(self._specs.keys())

    def describe(self) -> str:
        """Render the subagent menu shown to the orchestrator."""
        lines = []
        for name, spec in self._specs.items():
            lines.append(f"  - {name}: {spec.description}")
        return "\n".join(lines)

    def spec(self, name: str) -> SubagentSpec:
        if name not in self._specs:
            raise KeyError(
                f"Unknown subagent type '{name}'. Available: {list(self._specs.keys())}"
            )
        return self._specs[name]

    def client(self, name: str) -> LLMServerClient:
        if name not in self._clients:
            raise KeyError(
                f"Unknown subagent type '{name}'. Available: {list(self._clients.keys())}"
            )
        return self._clients[name]
