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
"""Critical-steps cost model from Kimi K2.5 Section 3.

CriticalSteps = sum_t [ S_main^(t) + max_i S_sub,i^(t) ]

    - t indexes execution stages of an episode.
    - S_main^(t) is the orchestrator's own step count at stage t (typically 1).
    - S_sub,i^(t) is the i-th subagent's step count within the parallel cohort
      spawned at stage t. If no subagents are spawned, the max term is 0.

This cost replaces "total steps" as the resource constraint during training and
evaluation, so that the orchestrator is rewarded for shortening the longest
parallel branch rather than for spawning more total work.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StageRecord:
    """A single execution stage of an Agent Swarm episode."""

    main_steps: int = 1
    """Orchestrator steps consumed in this stage. The paper sets this to 1 for
    a single orchestrator action (a tool call or a subagent-cohort spawn)."""

    sub_steps: list[int] = field(default_factory=list)
    """Per-subagent step counts inside the parallel cohort spawned at this
    stage. Empty if the orchestrator did not spawn subagents in this stage."""

    sub_finished: list[bool] = field(default_factory=list)
    """Whether each subagent in the cohort terminated successfully (i.e.
    produced a final answer rather than being truncated). Used by r_finish."""

    def stage_cost(self) -> int:
        """Cost contribution of this stage to CriticalSteps."""
        if self.sub_steps:
            return int(self.main_steps) + int(max(self.sub_steps))
        return int(self.main_steps)


def compute_critical_steps(stages: list[StageRecord]) -> int:
    """Return the critical-steps cost of an episode.

    CriticalSteps = sum_t [ S_main^(t) + max_i S_sub,i^(t) ]
    """
    return sum(stage.stage_cost() for stage in stages)


def count_spawned_subagents(stages: list[StageRecord]) -> int:
    """Total number of subagents instantiated across all stages."""
    return sum(len(stage.sub_steps) for stage in stages)


def count_finished_subagents(stages: list[StageRecord]) -> int:
    """Total number of subagents that reported a successful finish."""
    return sum(int(b) for stage in stages for b in stage.sub_finished)
