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
"""Agent Swarm / Parallel-Agent RL (PARL).

Implements the rollout-side machinery from Kimi K2.5 Section 3:
    - a trainable orchestrator that dynamically decomposes a task,
    - frozen subagents executed concurrently as part of the environment,
    - critical-steps accounting for the parallel-cohort cost model.

The PARL reward (alpha_1 * r_parallel + alpha_2 * r_finish + r_perf, with the
auxiliary alphas annealed to zero) lives in verl.workers.reward_manager.parl.
"""

from .critical_steps import compute_critical_steps
from .orchestrator_agent_loop import OrchestratorAgentLoop
from .spawn_subagents_tool import SpawnSubagentsTool
from .subagent_pool import SubagentPool, SubagentSpec

__all__ = [
    "OrchestratorAgentLoop",
    "SpawnSubagentsTool",
    "SubagentPool",
    "SubagentSpec",
    "compute_critical_steps",
]
