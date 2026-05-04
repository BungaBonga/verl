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
"""LambdaScheduler unit tests (Kimi K2.5 §3 lambda annealing)."""

import math

import pytest

from verl.workers.reward_manager.parl_lambda import LambdaScheduler


def test_linear_starts_at_init():
    s = LambdaScheduler(init=0.5, anneal_steps=10, mode="linear")
    assert s(0) == pytest.approx(0.5)


def test_linear_ends_at_zero_exactly_at_anneal_steps():
    s = LambdaScheduler(init=0.5, anneal_steps=10, mode="linear")
    assert s(10) == 0.0
    assert s(11) == 0.0
    assert s(10_000) == 0.0


def test_linear_midpoint_is_half_init():
    s = LambdaScheduler(init=1.0, anneal_steps=100, mode="linear")
    assert s(50) == pytest.approx(0.5)


def test_linear_monotonically_decreasing():
    s = LambdaScheduler(init=0.7, anneal_steps=200, mode="linear")
    prev = s(0)
    for step in range(1, 201):
        cur = s(step)
        assert cur <= prev + 1e-12
        prev = cur


def test_cosine_endpoints():
    s = LambdaScheduler(init=0.4, anneal_steps=20, mode="cosine")
    assert s(0) == pytest.approx(0.4)
    assert s(20) == 0.0


def test_cosine_midpoint_is_half_init():
    # cos(pi/2) = 0; half-cosine schedule gives init * 0.5 * (1 + 0) = init/2.
    s = LambdaScheduler(init=1.0, anneal_steps=100, mode="cosine")
    assert s(50) == pytest.approx(0.5)


def test_cosine_monotonically_decreasing():
    s = LambdaScheduler(init=0.6, anneal_steps=64, mode="cosine")
    prev = s(0)
    for step in range(1, 65):
        cur = s(step)
        assert cur <= prev + 1e-12
        prev = cur
    assert math.isclose(s(64), 0.0, abs_tol=1e-12)


def test_negative_step_clamps_to_zero():
    s = LambdaScheduler(init=0.3, anneal_steps=10, mode="linear")
    assert s(-5) == pytest.approx(0.3)


def test_init_zero_stays_zero_throughout():
    s = LambdaScheduler(init=0.0, anneal_steps=10, mode="linear")
    for step in range(0, 12):
        assert s(step) == 0.0


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        LambdaScheduler(init=0.1, anneal_steps=10, mode="quadratic")


def test_invalid_init_rejected():
    with pytest.raises(ValueError):
        LambdaScheduler(init=-0.1, anneal_steps=10, mode="linear")


def test_invalid_anneal_steps_rejected():
    with pytest.raises(ValueError):
        LambdaScheduler(init=0.1, anneal_steps=0, mode="linear")
    with pytest.raises(ValueError):
        LambdaScheduler(init=0.1, anneal_steps=-5, mode="linear")
