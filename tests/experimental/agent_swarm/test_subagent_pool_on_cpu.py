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
"""SubagentPool invariants (Kimi K2.5 §3)."""

import pytest


pytest.importorskip(
    "verl.workers.rollout.llm_server",
    reason="Requires verl.workers.rollout.llm_server (Ray + inference deps)",
)

from verl.experimental.agent_swarm.subagent_pool import SubagentPool, SubagentSpec  # noqa: E402


class _StubClient:
    """Opaque stand-in for ``LLMServerClient`` — only used for ``id()``."""


def _make_pool(client_a=None, client_b=None, trainable=None):
    a = client_a or _StubClient()
    b = client_b or _StubClient()
    specs = {
        "researcher": SubagentSpec(
            name="researcher",
            description="domain researcher",
            system_prompt="you are a researcher",
        ),
        "verifier": SubagentSpec(
            name="verifier",
            description="fact verifier",
            system_prompt="you are a verifier",
            sampling_params={"temperature": 0.0},
            max_steps=4,
        ),
    }
    clients = {"researcher": a, "verifier": b}
    return SubagentPool(clients=clients, specs=specs, trainable_client_id=trainable), a, b


def test_basic_lookup_and_describe():
    pool, a, b = _make_pool()
    assert set(pool.names) == {"researcher", "verifier"}
    desc = pool.describe()
    assert "researcher" in desc and "verifier" in desc
    # client / spec round-trip
    assert pool.client("researcher") is a
    assert pool.client("verifier") is b
    assert pool.spec("verifier").max_steps == 4


def test_unknown_name_raises():
    pool, _, _ = _make_pool()
    with pytest.raises(KeyError):
        pool.spec("nonexistent")
    with pytest.raises(KeyError):
        pool.client("nonexistent")


def test_keys_must_match_between_clients_and_specs():
    a = _StubClient()
    specs = {
        "researcher": SubagentSpec(
            name="researcher", description="", system_prompt=""
        ),
        "verifier": SubagentSpec(name="verifier", description="", system_prompt=""),
    }
    clients = {"researcher": a}  # missing 'verifier'
    with pytest.raises(ValueError):
        SubagentPool(clients=clients, specs=specs)


def test_trainable_client_invariant_blocks_shared_backend():
    """The pool refuses to bind a sub-agent to the trainable orchestrator's
    client; that would re-couple gradients with sub-agent rollouts and
    reintroduce the credit-assignment ambiguity §3 explicitly avoids."""
    trainable = _StubClient()
    other = _StubClient()
    with pytest.raises(ValueError, match="frozen"):
        _make_pool(client_a=trainable, client_b=other, trainable=id(trainable))


def test_trainable_client_invariant_passes_when_distinct():
    trainable = _StubClient()
    a = _StubClient()
    b = _StubClient()
    pool, _, _ = _make_pool(client_a=a, client_b=b, trainable=id(trainable))
    # No exception → invariant satisfied.
    assert pool is not None
