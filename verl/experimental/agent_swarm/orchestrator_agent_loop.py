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
"""Orchestrator agent loop for PARL (Kimi K2.5 §3).

Subclasses :class:`ToolAgentLoop` and adds three things:

1. The two PARL spawn tools (``create_subagent``, ``assign_task``) backed by
   a :class:`SubagentPool` built from a YAML pool config.
2. Per-turn :class:`StageRecord` lifecycle around the existing
   ``_handle_processing_tools_state`` dispatch — every tool-invocation turn
   becomes one stage, sub-agent calls populate that stage's cohort.
3. ``parl_stages`` plus aggregate critical-steps statistics surfaced through
   ``output.extra_fields`` so the :class:`PARLRewardManager` can read them.

V1 backend policy
-----------------
For v1 we share the orchestrator's own :class:`LLMServerClient` between the
orchestrator and the frozen sub-agents. The PARL invariant (sub-agents are
*environment* observations, not differentiable decisions) is preserved at the
*loss-mask* level: sub-agent tokens enter the trajectory through tool-role
messages whose ``response_mask`` is ``0``, so no gradient flows through them
regardless of which inference cluster generated them. Production deployments
that want a separate frozen-checkpoint cluster can swap in their own
:class:`LLMServerClient` per pool entry.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import yaml

from verl.experimental.agent_loop.agent_loop import register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_swarm.critical_steps import (
    StageRecord,
    compute_critical_steps,
    count_finished_subagents,
    count_spawned_subagents,
)
from verl.experimental.agent_swarm.spawn_subagents_tool import make_spawn_tools
from verl.experimental.agent_swarm.subagent_pool import SubagentPool, SubagentSpec

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _load_pool_yaml(path: str) -> dict[str, SubagentSpec]:
    """Read a YAML pool config and produce a name -> SubagentSpec mapping.

    Expected schema::

        subagents:
          - name: researcher
            description: "domain researcher"
            system_prompt: "You are a domain researcher..."
            sampling_params: {temperature: 0.6, top_p: 0.95}
            allowed_tools: null              # null => inherit orchestrator tools
            max_steps: 16
    """
    with open(path, "r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}
    entries = raw.get("subagents", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"PARL subagent pool YAML at {path!r} must contain a non-empty 'subagents' list."
        )
    specs: dict[str, SubagentSpec] = {}
    for entry in entries:
        name = entry["name"]
        specs[name] = SubagentSpec(
            name=name,
            description=entry.get("description", ""),
            system_prompt=entry.get("system_prompt", ""),
            sampling_params=dict(entry.get("sampling_params", {}) or {}),
            allowed_tools=entry.get("allowed_tools"),
            max_steps=int(entry.get("max_steps", 16)),
        )
    return specs


@register("orchestrator_agent")
class OrchestratorAgentLoop(ToolAgentLoop):
    """PARL orchestrator. See module docstring for design notes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Resolve the PARL pool path from the trainer config. The full hydra
        # config is reachable via ``self.config`` set by ``AgentLoopBase``.
        try:
            algo_cfg = self.config.algorithm
        except Exception:
            algo_cfg = None
        parl_cfg = None
        if algo_cfg is not None:
            try:
                parl_cfg = algo_cfg.parl
            except Exception:
                parl_cfg = None
        if parl_cfg is None:
            raise ValueError(
                "OrchestratorAgentLoop requires `algorithm.parl` to be set. "
                "Activate via `algorithm.parl.subagent_pool_path=...` and friends."
            )
        pool_path = parl_cfg.get("subagent_pool_path") if hasattr(parl_cfg, "get") else getattr(
            parl_cfg, "subagent_pool_path", None
        )
        if not pool_path:
            raise ValueError("PARL: `algorithm.parl.subagent_pool_path` is required.")

        specs = _load_pool_yaml(pool_path)
        # v1: share the orchestrator's own LLMServerClient between the
        # orchestrator and sub-agents. ``trainable_client_id=None`` skips the
        # SubagentPool's anti-coupling invariant check, which is the right
        # call for v1 (no separate frozen cluster). Production deployments
        # should construct one ``LLMServerClient`` per frozen endpoint and
        # pass an actual id to re-enable the check.
        clients = {name: self.server_manager for name in specs.keys()}
        self.subagent_pool = SubagentPool(
            clients=clients,
            specs=specs,
            trainable_client_id=None,
        )

        # Inject PARL spawn tools into the existing tool registry.
        spawn_tools = make_spawn_tools(
            pool=self.subagent_pool,
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
            max_response_length=self.max_tool_response_length,
        )
        for name, tool in spawn_tools.items():
            if name in self.tools:
                logger.warning(
                    "OrchestratorAgentLoop: tool %r already registered; overriding with PARL spawn tool.",
                    name,
                )
            self.tools[name] = tool
        # Refresh schemas to include the spawn tools.
        self.tool_schemas = [
            tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)
            for tool in self.tools.values()
        ]
        logger.info(
            "OrchestratorAgentLoop ready: pool=%s, spawn_tools=%s",
            list(specs.keys()),
            list(spawn_tools.keys()),
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any):
        # Wrap the parent run() and finalise PARL stage statistics. We can't
        # easily call super().run() and then add fields, because the parent's
        # AgentLoopOutput has already been constructed. So we copy the parent
        # implementation minimally: rely on extra_fields["parl_stages"] being
        # populated by our overridden _handle_processing_tools_state, then
        # add aggregate stats post-hoc to the output.
        output = await super().run(sampling_params, **kwargs)
        stages: list[StageRecord] = output.extra_fields.get("parl_stages", [])  # type: ignore[assignment]
        # Aggregate stats are cheap; recomputing avoids drift if the loop
        # mutates ``parl_stages`` in flight.
        output.extra_fields["parl_critical_steps"] = compute_critical_steps(stages)
        output.extra_fields["parl_num_subagents_spawned"] = count_spawned_subagents(stages)
        output.extra_fields["parl_num_subagents_finished"] = count_finished_subagents(stages)
        output.extra_fields["parl_num_stages"] = len(stages)
        return output

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """Wrap the base dispatch with PARL stage bookkeeping.

        Each call to this method corresponds to one assistant turn that
        emitted at least one tool call (per the parent state machine, we only
        reach PROCESSING_TOOLS from GENERATING when ``agent_data.tool_calls``
        is non-empty). That's exactly the paper's notion of a "stage".
        """
        # 1. Open a fresh stage. ``main_steps = 1`` (paper convention: the
        #    orchestrator's own action that emitted this turn's tool calls).
        stage = StageRecord(main_steps=1)
        agent_data.extra_fields["_parl_current_stage"] = stage

        # 2. Run the parent's dispatcher (asyncio.gather over all tool calls,
        #    where each ``assign_task`` mutates ``stage`` atomically).
        next_state = await super()._handle_processing_tools_state(agent_data)

        # 3. Finalise: append the stage to the per-trajectory list and clear
        #    the in-flight slot so a stale reference can't be mutated later.
        stages: Optional[list[StageRecord]] = agent_data.extra_fields.get("parl_stages")
        if stages is None:
            stages = []
            agent_data.extra_fields["parl_stages"] = stages
        stages.append(stage)
        agent_data.extra_fields.pop("_parl_current_stage", None)
        return next_state


__all__ = ["OrchestratorAgentLoop"]
