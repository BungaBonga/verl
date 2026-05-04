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
"""Annealing schedule for the PARL auxiliary lambdas (Kimi K2.5 §3).

The PARL reward decomposes as
    r_PARL(t) = lambda1(t) * r_parallel + lambda2(t) * r_finish + r_perf
where lambda1, lambda2 are annealed to zero over the course of training so
that the final policy optimises only r_perf.

This module is intentionally self-contained: no torch, no DataProto, no
dependencies beyond stdlib. That keeps it cheap to unit-test and lets the
``PARLRewardManager`` stay free of step-tracking state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LambdaScheduler:
    """Linear or cosine anneal of a scalar lambda from ``init`` down to 0.

    The schedule reaches exactly 0 at ``anneal_steps`` and stays at 0 for any
    later step, matching the paper's "annealed to zero" wording.

    Args:
        init: Initial lambda value at step 0. Must be >= 0.
        anneal_steps: Number of global training steps over which to anneal.
            Must be > 0. After this step lambda is pinned at 0.
        mode: "linear" or "cosine". Cosine uses a half-cosine that starts at
            ``init`` and reaches 0 at ``anneal_steps``.
    """

    init: float
    anneal_steps: int
    mode: str = "linear"

    def __post_init__(self):
        if self.init < 0:
            raise ValueError(f"LambdaScheduler.init must be >= 0; got {self.init}")
        if self.anneal_steps <= 0:
            raise ValueError(
                f"LambdaScheduler.anneal_steps must be > 0; got {self.anneal_steps}"
            )
        if self.mode not in ("linear", "cosine"):
            raise ValueError(
                f"LambdaScheduler.mode must be 'linear' or 'cosine'; got {self.mode!r}"
            )

    def __call__(self, step: int) -> float:
        """Return lambda at the given (non-negative) global step."""
        if step < 0:
            step = 0
        if step >= self.anneal_steps:
            return 0.0
        progress = step / self.anneal_steps
        if self.mode == "linear":
            return float(self.init * (1.0 - progress))
        # cosine: half-cosine starting at init, ending at 0.
        return float(self.init * 0.5 * (1.0 + math.cos(math.pi * progress)))
