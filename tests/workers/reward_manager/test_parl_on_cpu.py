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
"""PARL reward decomposition unit tests (Kimi K2.5 §3).

We test the pure helpers (``_r_parallel``, ``_r_finish``, ``_coerce_stages``)
in isolation. End-to-end behaviour of ``PARLRewardManager.__call__`` requires
a tokenizer + DataProto and is covered by the example recipe's smoke run.
"""

import pytest

from verl.experimental.agent_swarm.critical_steps import StageRecord


pytest.importorskip(
    "verl.workers.reward_manager.parl",
    reason="Requires PARL reward manager module (and its transitive imports)",
)

from verl.workers.reward_manager.parl import (  # noqa: E402
    _coerce_stages,
    _r_finish,
    _r_parallel,
)


# ---------------------------------------------------------------------------
# r_parallel
# ---------------------------------------------------------------------------


def test_r_parallel_empty_episode_is_zero():
    for mode in ("fraction_of_stages", "count_normalised", "cohort_size_avg"):
        assert _r_parallel([], mode=mode, max_subagents_init=8) == 0.0


def test_r_parallel_fraction_of_stages():
    stages = [
        StageRecord(main_steps=1, sub_steps=[]),
        StageRecord(main_steps=1, sub_steps=[1, 1]),
        StageRecord(main_steps=1, sub_steps=[]),
        StageRecord(main_steps=1, sub_steps=[1]),
    ]
    # 2 of 4 stages spawned a cohort
    assert _r_parallel(stages, mode="fraction_of_stages", max_subagents_init=8) == pytest.approx(0.5)


def test_r_parallel_count_normalised_clipped_to_one():
    stages = [StageRecord(main_steps=1, sub_steps=[1] * 20)]  # 20 sub-agents in one stage
    assert _r_parallel(stages, mode="count_normalised", max_subagents_init=4) == 1.0


def test_r_parallel_cohort_size_avg():
    stages = [
        StageRecord(main_steps=1, sub_steps=[1, 1]),  # cohort of 2
        StageRecord(main_steps=1, sub_steps=[]),  # cohort of 0
    ]
    # avg cohort = (2 + 0) / 2 = 1; normalised by max=4 → 0.25
    assert _r_parallel(stages, mode="cohort_size_avg", max_subagents_init=4) == pytest.approx(0.25)


def test_r_parallel_unknown_mode_raises():
    with pytest.raises(ValueError):
        _r_parallel(
            [StageRecord(main_steps=1)], mode="unknown", max_subagents_init=8
        )


# ---------------------------------------------------------------------------
# r_finish
# ---------------------------------------------------------------------------


def test_r_finish_no_spawn_returns_zero():
    stages = [StageRecord(main_steps=1, sub_steps=[]), StageRecord(main_steps=1, sub_steps=[])]
    assert _r_finish(stages) == 0.0


def test_r_finish_all_finished_returns_one():
    stages = [
        StageRecord(main_steps=1, sub_steps=[1, 1], sub_finished=[True, True]),
        StageRecord(main_steps=1, sub_steps=[1], sub_finished=[True]),
    ]
    assert _r_finish(stages) == pytest.approx(1.0)


def test_r_finish_partial():
    stages = [
        StageRecord(main_steps=1, sub_steps=[1, 1, 1], sub_finished=[True, False, True]),
        StageRecord(main_steps=1, sub_steps=[1], sub_finished=[False]),
    ]
    # 2 finished out of 4 spawned
    assert _r_finish(stages) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# _coerce_stages
# ---------------------------------------------------------------------------


def test_coerce_none_returns_empty():
    assert _coerce_stages(None) == []


def test_coerce_passthrough_for_stage_records():
    stages = [StageRecord(main_steps=1, sub_steps=[1])]
    assert _coerce_stages(stages) is stages  # passthrough


def test_coerce_dicts_to_stage_records():
    raw = [
        {"main_steps": 2, "sub_steps": [3, 1], "sub_finished": [True, False]},
        {"main_steps": 1, "sub_steps": [], "sub_finished": []},
    ]
    out = _coerce_stages(raw)
    assert len(out) == 2
    assert isinstance(out[0], StageRecord)
    assert out[0].main_steps == 2
    assert out[0].sub_steps == [3, 1]
    assert out[0].sub_finished == [True, False]


def test_coerce_unknown_type_raises():
    with pytest.raises(TypeError):
        _coerce_stages("not a list")
    with pytest.raises(TypeError):
        _coerce_stages([42, 43])  # ints are neither StageRecord nor dict
