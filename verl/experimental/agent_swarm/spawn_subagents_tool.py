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
"""Sub-agent spawning tools for the PARL orchestrator (Kimi K2.5 §3, §E.8).

The orchestrator interacts with the sub-agent system through *two* tools whose
schemas mirror the JSON in §E.8 of the paper:

- ``create_subagent``: register a new specialised sub-agent with a custom
  ``name`` and ``system_prompt``. The runtime backend is selected from the
  frozen :class:`~verl.experimental.agent_swarm.SubagentPool` (default
  backend, unless the pool exposes only one).
- ``assign_task``: dispatch a task ``prompt`` to a previously-created
  sub-agent (or to a name pre-registered in the static pool). When the
  orchestrator emits *multiple* ``assign_task`` calls in the same assistant
  turn, the existing :func:`asyncio.gather` plumbing inside
  :class:`ToolAgentLoop` runs them concurrently — that turn becomes one
  parallel cohort in the paper's terminology.

Each sub-agent runs as a single round-trip against its frozen LLM endpoint
(no recursive tool use, no nested sub-agent spawning). This matches the
v1 scope agreed upon in the implementation plan: the architecture, reward,
and training-side machinery are end-to-end runnable; multi-turn sub-agents
are a follow-up.

Both tools record their effect on the trajectory in
``agent_data.extra_fields``:

- ``"_parl_subagent_registry"``: per-trajectory ``dict[name, RegisteredSpec]``
  populated by ``create_subagent``.
- ``"_parl_current_stage"``: the :class:`StageRecord` for the *current*
  assistant turn. The orchestrator agent loop creates this before dispatching
  this turn's tool calls and finalises it afterwards. Each ``assign_task``
  appends one entry to it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from transformers import AutoTokenizer

from verl.experimental.agent_swarm.critical_steps import StageRecord
from verl.experimental.agent_swarm.subagent_pool import SubagentPool, SubagentSpec
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
    ToolResponse,
)
from verl.workers.rollout.llm_server import LLMServerClient

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class _RegisteredSubagent:
    """Per-trajectory record of an orchestrator-created sub-agent type."""

    name: str
    system_prompt: str
    backend_name: str
    """Key into the SubagentPool selecting the frozen LLM backend to use."""
    sampling_params: dict[str, Any] = field(default_factory=dict)
    max_steps: int = 16


def _ensure_registry(agent_data: Any) -> dict[str, _RegisteredSubagent]:
    """Return (creating if needed) the per-trajectory subagent registry."""
    reg = agent_data.extra_fields.get("_parl_subagent_registry")
    if reg is None:
        reg = {}
        agent_data.extra_fields["_parl_subagent_registry"] = reg
    return reg


def _ensure_current_stage(agent_data: Any) -> StageRecord:
    """Return the current cohort's ``StageRecord``.

    The orchestrator agent loop is expected to populate
    ``agent_data.extra_fields["_parl_current_stage"]`` before dispatching this
    turn's tool calls. As a defensive fallback (e.g. unit-testing the tool in
    isolation), we lazily create one if missing.
    """
    stage = agent_data.extra_fields.get("_parl_current_stage")
    if stage is None:
        stage = StageRecord()
        agent_data.extra_fields["_parl_current_stage"] = stage
    return stage


def _create_subagent_schema() -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="create_subagent",
            description=(
                "Create a custom subagent with specific system prompt and name "
                "for reuse within this task."
            ),
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={
                    "name": OpenAIFunctionPropertySchema(
                        type="string",
                        description="Unique name for this agent configuration.",
                    ),
                    "system_prompt": OpenAIFunctionPropertySchema(
                        type="string",
                        description=(
                            "System prompt defining the agent's role, "
                            "capabilities, and boundaries."
                        ),
                    ),
                },
                required=["name", "system_prompt"],
            ),
        ),
    )


def _assign_task_schema() -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="assign_task",
            description=(
                "Launch a new agent. You can launch multiple agents concurrently "
                "whenever possible, to maximize performance. When the agent is "
                "done, it will return a single message back to you."
            ),
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={
                    "agent": OpenAIFunctionPropertySchema(
                        type="string",
                        description="Specify which created agent to use.",
                    ),
                    "prompt": OpenAIFunctionPropertySchema(
                        type="string",
                        description="The task for the agent to perform.",
                    ),
                },
                required=["agent", "prompt"],
            ),
        ),
    )


class _PARLBaseTool(BaseTool):
    """Shared init for the two PARL spawn tools.

    ``BaseTool.__init__`` prints the schema as JSON to stdout for sanity. We
    keep that behaviour for parity with the rest of the tool ecosystem.
    """

    def __init__(
        self,
        config: Optional[dict],
        tool_schema: OpenAIFunctionToolSchema,
        *,
        pool: SubagentPool,
        tokenizer: AutoTokenizer,
        apply_chat_template_kwargs: Optional[dict[str, Any]] = None,
    ):
        super().__init__(config=config or {}, tool_schema=tool_schema)
        self.pool = pool
        self.tokenizer = tokenizer
        self.apply_chat_template_kwargs = apply_chat_template_kwargs or {}


class CreateSubagentTool(_PARLBaseTool):
    """Implements ``create_subagent``: register a runtime sub-agent type.

    Has no LLM-side cost; just appends to the per-trajectory registry. The
    bound backend is the FIRST backend in the pool (alphabetical by name) when
    the orchestrator does not supply one — for v1 we keep a single canonical
    frozen backend per pool.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        tool_schema: Optional[OpenAIFunctionToolSchema] = None,
        **kwargs: Any,
    ):
        super().__init__(
            config=config,
            tool_schema=tool_schema or _create_subagent_schema(),
            **kwargs,
        )

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if agent_data is None:
            return ToolResponse(text="create_subagent: missing agent_data context."), 0.0, {}

        name = (parameters or {}).get("name")
        system_prompt = (parameters or {}).get("system_prompt")
        if not name or not system_prompt:
            msg = "create_subagent requires both 'name' and 'system_prompt'."
            return ToolResponse(text=msg), 0.0, {"create_subagent_error": True}

        registry = _ensure_registry(agent_data)
        # Pick the default frozen backend. If the pool also pre-defined a
        # SubagentSpec for this name, inherit its sampling params and step cap;
        # otherwise use the first available backend with v1 defaults.
        if name in self.pool.names:
            spec: SubagentSpec = self.pool.spec(name)
            backend_name = name
            sampling_params = dict(spec.sampling_params)
            max_steps = spec.max_steps
        else:
            backend_name = self.pool.names[0]
            spec = self.pool.spec(backend_name)
            sampling_params = dict(spec.sampling_params)
            max_steps = spec.max_steps

        registry[name] = _RegisteredSubagent(
            name=name,
            system_prompt=system_prompt,
            backend_name=backend_name,
            sampling_params=sampling_params,
            max_steps=max_steps,
        )
        return (
            ToolResponse(text=f"success: subagent '{name}' registered."),
            0.0,
            {"create_subagent_name": name, "create_subagent_backend": backend_name},
        )


class AssignTaskTool(_PARLBaseTool):
    """Implements ``assign_task``: dispatch a task to a frozen sub-agent.

    Single-call sub-agents (v1): the registered frozen backend is called once
    with ``[system, user]`` messages, the response is decoded back to text,
    and that text is returned to the orchestrator as the tool response. The
    sub-agent's tokens never appear in the orchestrator's response stream
    (they enter via the ``tool``-role message which carries
    ``response_mask = 0``), so gradient never flows through sub-agent text.
    The cohort bookkeeping is updated atomically: ``sub_steps.append(1)`` and
    ``sub_finished.append(True/False)``.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        tool_schema: Optional[OpenAIFunctionToolSchema] = None,
        *,
        max_response_length: int = 4096,
        **kwargs: Any,
    ):
        super().__init__(
            config=config,
            tool_schema=tool_schema or _assign_task_schema(),
            **kwargs,
        )
        self.max_response_length = int(max_response_length)

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if agent_data is None:
            return ToolResponse(text="assign_task: missing agent_data context."), 0.0, {}

        agent = (parameters or {}).get("agent")
        prompt = (parameters or {}).get("prompt")
        if not agent or not prompt:
            msg = "assign_task requires both 'agent' and 'prompt'."
            return ToolResponse(text=msg), 0.0, {"assign_task_error": True}

        registry = _ensure_registry(agent_data)
        stage = _ensure_current_stage(agent_data)

        # Resolve the sub-agent: first the per-trajectory registry, then the
        # static pool, then bail.
        backend_name: Optional[str] = None
        system_prompt: Optional[str] = None
        sampling_params: dict[str, Any] = {}
        if agent in registry:
            entry = registry[agent]
            backend_name = entry.backend_name
            system_prompt = entry.system_prompt
            sampling_params = dict(entry.sampling_params)
        elif agent in self.pool.names:
            spec = self.pool.spec(agent)
            backend_name = agent
            system_prompt = spec.system_prompt
            sampling_params = dict(spec.sampling_params)
        else:
            stage.sub_steps.append(0)
            stage.sub_finished.append(False)
            return (
                ToolResponse(
                    text=(
                        f"assign_task error: agent '{agent}' is not registered. "
                        f"Call create_subagent first or use one of {self.pool.names}."
                    )
                ),
                0.0,
                {"assign_task_error": True},
            )

        client: LLMServerClient = self.pool.client(backend_name)
        # Build the prompt for the frozen sub-agent.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            prompt_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            )
        except Exception as exc:  # pragma: no cover - tokenizer-specific edges
            logger.warning("assign_task: chat template failed: %s", exc)
            stage.sub_steps.append(0)
            stage.sub_finished.append(False)
            return ToolResponse(text=f"assign_task error: {exc}"), 0.0, {"assign_task_error": True}

        finished = False
        text = ""
        try:
            output = await client.generate(
                request_id=uuid4().hex,
                prompt_ids=list(prompt_ids),
                sampling_params=sampling_params,
            )
            token_ids = list(getattr(output, "token_ids", []))
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            finished = bool(token_ids)  # treat non-empty output as a clean finish
            if self.max_response_length and len(text) > self.max_response_length:
                text = text[: self.max_response_length] + "...(truncated)"
                finished = False  # truncated answers don't count as cleanly finished
        except Exception as exc:  # pragma: no cover - infra-specific
            logger.warning("assign_task: subagent '%s' generate failed: %s", agent, exc)
            stage.sub_steps.append(0)
            stage.sub_finished.append(False)
            return ToolResponse(text=f"assign_task error: {exc}"), 0.0, {"assign_task_error": True}

        # v1: each sub-agent does exactly 1 LLM round-trip → 1 step.
        stage.sub_steps.append(1)
        stage.sub_finished.append(finished)
        return (
            ToolResponse(text=text),
            0.0,
            {
                "assign_task_agent": agent,
                "assign_task_backend": backend_name,
                "assign_task_finished": finished,
            },
        )


def make_spawn_tools(
    pool: SubagentPool,
    tokenizer: AutoTokenizer,
    apply_chat_template_kwargs: Optional[dict[str, Any]] = None,
    max_response_length: int = 4096,
) -> dict[str, BaseTool]:
    """Factory used by ``OrchestratorAgentLoop`` to build the spawn-tool pair.

    Returns a dict keyed by tool name (``create_subagent``, ``assign_task``)
    so it can be merged directly into ``ToolAgentLoop.tools``.
    """
    create = CreateSubagentTool(
        pool=pool,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    assign = AssignTaskTool(
        pool=pool,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
        max_response_length=max_response_length,
    )
    return {create.name: create, assign.name: assign}


# Public alias used by ``verl.experimental.agent_swarm.__init__``. The
# ``__init__`` re-exports it; we keep the class name simple and group both
# concrete tools under one umbrella export for ``from ... import
# SpawnSubagentsTool``.
SpawnSubagentsTool = AssignTaskTool
