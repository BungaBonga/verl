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
"""Critical-steps cost model unit tests (Kimi K2.5 §3)."""

import pytest

from verl.experimental.agent_swarm.critical_steps import (
    StageRecord,
    compute_critical_steps,
    count_finished_subagents,
    count_spawned_subagents,
)


def test_empty_episode_zero_cost():
    assert compute_critical_steps([]) == 0
    assert count_spawned_subagents([]) == 0
    assert count_finished_subagents([]) == 0


def test_no_subagent_stage_costs_main_only():
    stage = StageRecord(main_steps=1, sub_steps=[], sub_finished=[])
    assert stage.stage_cost() == 1
    assert compute_critical_steps([stage]) == 1


def test_parallel_cohort_uses_max_subagent():
    # paper formula: stage_cost = main_steps + max(sub_steps)
    stage = StageRecord(main_steps=1, sub_steps=[3, 7, 2], sub_finished=[True, True, False])
    assert stage.stage_cost() == 1 + 7
    assert count_spawned_subagents([stage]) == 3
    assert count_finished_subagents([stage]) == 2


def test_multi_stage_episode():
    stages = [
        StageRecord(main_steps=1, sub_steps=[], sub_finished=[]),
        StageRecord(main_steps=1, sub_steps=[5, 2], sub_finished=[True, True]),
        StageRecord(main_steps=2, sub_steps=[1], sub_finished=[True]),
    ]
    # 1 + (1 + 5) + (2 + 1) = 10
    assert compute_critical_steps(stages) == 10
    assert count_spawned_subagents(stages) == 3
    assert count_finished_subagents(stages) == 3


def test_max_picks_longest_branch_not_total():
    # If we mistakenly summed sub_steps the cost would be 1+10+5+1=17.
    # The critical-path semantics give 1 + max(10,5,1) = 11.
    stage = StageRecord(main_steps=1, sub_steps=[10, 5, 1], sub_finished=[True, True, False])
    assert stage.stage_cost() == 11


def test_finished_count_clipped_to_spawned():
    # Defensive: even if sub_finished has stale extra entries, count_finished
    # should match what was actually recorded as finished. (This test
    # documents the *current* behaviour: we count truthy entries directly
    # without cross-checking sub_steps length.)
    stage = StageRecord(
        main_steps=1, sub_steps=[1], sub_finished=[True, False]
    )
    assert count_finished_subagents([stage]) == 1


@pytest.mark.parametrize(
    "main_steps,sub_steps,expected",
    [
        (1, [], 1),
        (1, [0], 1),
        (3, [], 3),
        (1, [4], 5),
        (2, [10, 1, 1], 12),
    ],
)
def test_stage_cost_param(main_steps, sub_steps, expected):
    stage = StageRecord(
        main_steps=main_steps,
        sub_steps=list(sub_steps),
        sub_finished=[True] * len(sub_steps),
    )
    assert stage.stage_cost() == expected
