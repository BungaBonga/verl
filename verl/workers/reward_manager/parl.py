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
"""PARL reward manager (Kimi K2.5 §3).

Wraps a base per-sample reward manager (default: ``NaiveRewardManager``) for
the task-level outcome ``r_perf`` and layers on the two PARL auxiliaries:

    r_PARL(t) = lambda1(t) * r_parallel + lambda2(t) * r_finish + r_perf

``lambda1`` and ``lambda2`` are annealed to zero by ``LambdaScheduler`` so the
final policy optimises only ``r_perf``.

The auxiliary terms are read from ``parl_stages`` written by the orchestrator
agent loop (a ``list[StageRecord]`` per sample, surfaced through
``DataProto.non_tensor_batch`` via the ``AgentLoopOutput.extra_fields``
mechanism).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from omegaconf import DictConfig
from transformers import AutoTokenizer

from verl import DataProto
from verl.experimental.agent_swarm.critical_steps import (
    StageRecord,
    compute_critical_steps,
    count_finished_subagents,
    count_spawned_subagents,
)
from verl.experimental.reward_loop.reward_manager import register as register_manager
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.workers.reward_manager import register as register_manager_legacy
from verl.workers.reward_manager.parl_lambda import LambdaScheduler

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _coerce_stages(raw: Any) -> list[StageRecord]:
    """Tolerantly coerce the per-sample stage list back to ``list[StageRecord]``.

    ``parl_stages`` typically arrives as the original Python object preserved
    by ``np.empty(..., dtype=object)``. If an upstream layer has already
    serialised it to dicts (e.g. across a Ray boundary that loses class
    identity) we re-hydrate. Anything else (None, missing) returns ``[]``.
    """
    if raw is None:
        return []
    # Already a list of StageRecord instances.
    if isinstance(raw, list) and all(isinstance(s, StageRecord) for s in raw):
        return raw
    # List of dicts; re-hydrate.
    if isinstance(raw, list) and all(isinstance(s, dict) for s in raw):
        return [
            StageRecord(
                main_steps=int(s.get("main_steps", 1)),
                sub_steps=list(s.get("sub_steps", [])),
                sub_finished=list(s.get("sub_finished", [])),
            )
            for s in raw
        ]
    raise TypeError(
        f"parl_stages entry has unexpected type {type(raw).__name__}; expected "
        "list[StageRecord] or list[dict]."
    )


def _r_parallel(stages: list[StageRecord], mode: str, max_subagents_init: int) -> float:
    """Compute the instantiation reward.

    The paper does not pin a specific functional form for ``r_parallel``; the
    requirement is that it incentivises sub-agent instantiation and is bounded
    enough not to dominate ``r_perf``. The three modes here are all in
    ``[0, 1]``:

    - ``fraction_of_stages``: fraction of stages that spawned a cohort.
      Lower-bounded at 0 (orchestrator never spawned) and upper-bounded at 1
      (every stage spawned). Default.
    - ``count_normalised``: total spawned sub-agents divided by
      ``max_subagents_init``, clipped to ``[0, 1]``.
    - ``cohort_size_avg``: mean cohort size across stages, divided by
      ``max_subagents_init``, clipped to ``[0, 1]``. (Stages with empty
      cohorts contribute 0 to the average.)
    """
    if not stages:
        return 0.0
    if mode == "fraction_of_stages":
        spawned_stages = sum(1 for s in stages if len(s.sub_steps) > 0)
        return spawned_stages / len(stages)
    if mode == "count_normalised":
        total = count_spawned_subagents(stages)
        return min(1.0, total / max(1, max_subagents_init))
    if mode == "cohort_size_avg":
        avg = sum(len(s.sub_steps) for s in stages) / len(stages)
        return min(1.0, avg / max(1, max_subagents_init))
    raise ValueError(f"Unknown r_parallel_mode: {mode!r}")


def _r_finish(stages: list[StageRecord]) -> float:
    """Sub-agent finish-rate reward.

    ``#finished / max(1, #spawned)``. When no sub-agents were spawned this
    returns 0, which (combined with ``lambda2 > 0``) gently discourages the
    orchestrator from never spawning. The dominant anti-collapse signal is
    still ``r_parallel``; ``r_finish`` is the anti-spurious-parallelism
    counterweight described in §3 of the paper.
    """
    spawned = count_spawned_subagents(stages)
    if spawned == 0:
        return 0.0
    finished = count_finished_subagents(stages)
    return finished / spawned


@register_manager("parl")
@register_manager_legacy("parl")
class PARLRewardManager(RewardManagerBase):
    """Composes ``NaiveRewardManager`` (for ``r_perf``) with PARL auxiliaries.

    Construction kwargs forwarded by ``verl.trainer.ppo.reward.load_reward_manager``:

        config:               full hydra config (DictConfig).
        tokenizer:            HF tokenizer.
        compute_score:        per-sample scoring callable.
        reward_router_address, reward_model_tokenizer:
                              optional, forwarded to the wrapped Naive manager.

    The PARL hyperparameters are read from ``config.algorithm.parl``. If that
    field is missing or ``None``, this manager raises at init time — selecting
    ``reward_manager: parl`` without an ``algorithm.parl: ...`` block is
    almost certainly a mistake.
    """

    def __init__(
        self,
        config: DictConfig,
        tokenizer: AutoTokenizer,
        compute_score: Any,
        reward_router_address: Any = None,
        reward_model_tokenizer: Any = None,
        **_: Any,
    ):
        super().__init__(config, tokenizer, compute_score)
        parl_cfg = None
        try:
            parl_cfg = config.algorithm.parl
        except Exception:
            pass
        if parl_cfg is None:
            raise ValueError(
                "PARLRewardManager requires `algorithm.parl` to be set. "
                "Selecting `reward_manager: parl` without a PARLConfig is a "
                "configuration error."
            )
        self._parl_cfg = parl_cfg
        self._lambda1 = LambdaScheduler(
            init=float(parl_cfg.lambda1_init),
            anneal_steps=int(parl_cfg.anneal_steps),
            mode=str(parl_cfg.anneal_mode),
        )
        self._lambda2 = LambdaScheduler(
            init=float(parl_cfg.lambda2_init),
            anneal_steps=int(parl_cfg.anneal_steps),
            mode=str(parl_cfg.anneal_mode),
        )
        self._r_parallel_mode = str(parl_cfg.r_parallel_mode)
        self._max_subagents_init = int(parl_cfg.max_subagents_init)
        # The base manager handles r_perf. We instantiate it once and delegate.
        self._base = NaiveRewardManager(
            config=config,
            tokenizer=tokenizer,
            compute_score=compute_score,
            reward_router_address=reward_router_address,
            reward_model_tokenizer=reward_model_tokenizer,
        )

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        """Compute ``r_PARL`` for a single sample."""
        assert len(data) == 1, "PARLRewardManager.run_single expects a single item"
        # 1. r_perf via the wrapped Naive manager.
        base_out = await self._base.run_single(data)
        r_perf = float(base_out["reward_score"])
        extra = dict(base_out.get("reward_extra_info", {}))

        # 2. Per-sample PARL auxiliaries from parl_stages (orchestrator output).
        item = data[0]
        raw_stages = item.non_tensor_batch.get("parl_stages")
        stages = _coerce_stages(raw_stages)
        r_par = _r_parallel(stages, self._r_parallel_mode, self._max_subagents_init)
        r_fin = _r_finish(stages)

        # 3. Resolve lambdas at the current global step.
        global_steps = int(data.meta_info.get("global_steps", 0)) if data.meta_info else 0
        l1 = self._lambda1(global_steps)
        l2 = self._lambda2(global_steps)
        r_aux = l1 * r_par + l2 * r_fin
        r_total = r_perf + r_aux

        # 4. Surface the decomposition for logging and validation.
        extra.update(
            {
                "parl/r_perf": r_perf,
                "parl/r_parallel": r_par,
                "parl/r_finish": r_fin,
                "parl/r_aux": r_aux,
                "parl/lambda1": l1,
                "parl/lambda2": l2,
                "parl/critical_steps": compute_critical_steps(stages),
                "parl/num_subagents_spawned": count_spawned_subagents(stages),
                "parl/num_subagents_finished": count_finished_subagents(stages),
                "parl/num_stages": len(stages),
            }
        )
        return {"reward_score": r_total, "reward_extra_info": extra}
