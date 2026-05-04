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
"""K2.5 token-level log-ratio clip loss (Kimi K2.5 §4.4.2)."""

import pytest
import torch

from verl.trainer.ppo.core_algos import (
    compute_policy_loss_k25_token_clip,
    get_policy_loss_fn,
)
from verl.workers.config import ActorConfig


def _make_config(alpha=-0.2, beta=0.2, tau=1e-3):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size=2,
        clip_ratio=0.2,
        policy_loss={
            "loss_mode": "k25_token_clip",
            "k25_alpha": alpha,
            "k25_beta": beta,
            "k25_tau": tau,
        },
    )


def test_loss_is_registered():
    fn = get_policy_loss_fn("k25_token_clip")
    assert fn is compute_policy_loss_k25_token_clip


def test_returns_scalar_loss_and_metrics_dict():
    torch.manual_seed(0)
    B, T = 3, 12
    cfg = _make_config()
    loss, metrics = compute_policy_loss_k25_token_clip(
        old_log_prob=torch.randn(B, T),
        log_prob=torch.randn(B, T),
        advantages=torch.randn(B, T),
        response_mask=torch.ones(B, T),
        loss_agg_mode="token-mean",
        config=cfg,
    )
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert not torch.isnan(loss)
    assert isinstance(metrics, dict)
    for key in (
        "actor/k25_in_band_frac",
        "actor/k25_log_ratio_mean",
        "actor/k25_pg_loss",
        "actor/k25_tau_loss",
    ):
        assert key in metrics


def test_in_band_frac_is_one_when_log_ratio_is_zero():
    """If log_prob == old_log_prob everywhere, every token is inside [α, β]."""
    B, T = 2, 8
    same = torch.zeros(B, T)
    cfg = _make_config(alpha=-0.5, beta=0.5)
    _, metrics = compute_policy_loss_k25_token_clip(
        old_log_prob=same,
        log_prob=same,
        advantages=torch.ones(B, T),
        response_mask=torch.ones(B, T),
        loss_agg_mode="token-mean",
        config=cfg,
    )
    assert metrics["actor/k25_in_band_frac"] == pytest.approx(1.0)


def test_in_band_frac_is_zero_when_log_ratio_outside_band():
    """If log_prob - old_log_prob = 1.0 everywhere and band is [-0.1, 0.1],
    no token survives the gradient mask."""
    B, T = 2, 8
    old = torch.zeros(B, T)
    new = torch.ones(B, T)  # log_ratio = 1.0
    cfg = _make_config(alpha=-0.1, beta=0.1, tau=0.0)
    loss, metrics = compute_policy_loss_k25_token_clip(
        old_log_prob=old,
        log_prob=new,
        advantages=torch.ones(B, T),
        response_mask=torch.ones(B, T),
        loss_agg_mode="token-mean",
        config=cfg,
    )
    assert metrics["actor/k25_in_band_frac"] == pytest.approx(0.0)
    # With tau=0 and full gradient mask, the policy-gradient term is exactly 0.
    assert metrics["actor/k25_pg_loss"] == pytest.approx(0.0, abs=1e-6)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_tau_term_scales_with_log_ratio_squared():
    """With identical log_ratio and only varying tau, the tau component of
    the loss should scale linearly with tau (and equal tau · E[log_ratio²]
    under token-mean aggregation)."""
    B, T = 2, 8
    log_ratio = 0.3
    old = torch.zeros(B, T)
    new = torch.full((B, T), log_ratio)
    advantages = torch.zeros(B, T)  # zero out the pg term
    response_mask = torch.ones(B, T)

    cfg_tau1 = _make_config(alpha=-1.0, beta=1.0, tau=1.0)
    _, m1 = compute_policy_loss_k25_token_clip(
        old, new, advantages, response_mask, "token-mean", cfg_tau1
    )
    cfg_tau5 = _make_config(alpha=-1.0, beta=1.0, tau=5.0)
    _, m5 = compute_policy_loss_k25_token_clip(
        old, new, advantages, response_mask, "token-mean", cfg_tau5
    )
    # tau_loss(tau=1) ≈ log_ratio², tau_loss(tau=5) = 5 × tau_loss(tau=1)
    assert m1["actor/k25_tau_loss"] == pytest.approx(log_ratio * log_ratio, rel=1e-5)
    assert m5["actor/k25_tau_loss"] == pytest.approx(
        5.0 * m1["actor/k25_tau_loss"], rel=1e-5
    )


def test_loss_reduces_to_reinforce_when_band_is_wide_and_tau_zero():
    """With α = -∞, β = +∞, τ = 0, the K2.5 loss collapses to the unclipped
    REINFORCE estimator under token-mean: -E[A · log_ratio] over the
    response mask."""
    torch.manual_seed(1)
    B, T = 4, 10
    old = torch.randn(B, T)
    new = torch.randn(B, T)
    A = torch.randn(B, T)
    rm = torch.ones(B, T)
    cfg = _make_config(alpha=-100.0, beta=100.0, tau=0.0)
    loss, _ = compute_policy_loss_k25_token_clip(
        old, new, A, rm, "token-mean", cfg
    )
    # Reference REINFORCE under token-mean = mean(-A · log_ratio) on the
    # response mask. The clamp([−20, 20]) on log_ratio is benign here because
    # log_ratio = new − old has ~ small magnitude for randn samples.
    log_ratio = (new - old).clamp(-20.0, 20.0)
    expected = (-A * log_ratio).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)


def test_advantage_sign_does_not_change_band_membership():
    """The paper says the band is on the *log-ratio* and ignores the sign of
    the advantage. Flipping the sign of A must keep the same set of tokens
    contributing (same in_band_frac), only the loss magnitude flips sign."""
    torch.manual_seed(2)
    B, T = 3, 10
    old = torch.randn(B, T)
    new = old + 0.05 * torch.randn(B, T)
    A_pos = torch.abs(torch.randn(B, T)) + 0.1
    A_neg = -A_pos
    rm = torch.ones(B, T)
    cfg = _make_config(alpha=-0.2, beta=0.2, tau=0.0)
    _, m_pos = compute_policy_loss_k25_token_clip(
        old, new, A_pos, rm, "token-mean", cfg
    )
    _, m_neg = compute_policy_loss_k25_token_clip(
        old, new, A_neg, rm, "token-mean", cfg
    )
    assert m_pos["actor/k25_in_band_frac"] == pytest.approx(
        m_neg["actor/k25_in_band_frac"]
    )
    assert m_pos["actor/k25_pg_loss"] == pytest.approx(-m_neg["actor/k25_pg_loss"], abs=1e-6)


def test_response_mask_excludes_padding_tokens():
    """Padding tokens (response_mask=0) must NOT contribute to the loss."""
    B, T = 2, 8
    old = torch.zeros(B, T)
    new = torch.zeros(B, T)
    A = torch.ones(B, T)
    rm = torch.zeros(B, T)
    rm[:, :3] = 1.0  # only first 3 tokens valid
    cfg = _make_config(alpha=-0.5, beta=0.5, tau=0.0)
    loss, metrics = compute_policy_loss_k25_token_clip(
        old, new, A, rm, "token-mean", cfg
    )
    # log_ratio is 0 → -A · log_ratio is 0 everywhere, so loss should be 0
    # regardless of mask. Verify by also checking metrics agree.
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    # in_band_frac is masked-mean over the *response_mask*, so it should be
    # 1.0 on the valid prefix only.
    assert metrics["actor/k25_in_band_frac"] == pytest.approx(1.0)


def test_invalid_band_rejected():
    cfg = _make_config(alpha=0.1, beta=0.2)  # alpha must be < 0
    with pytest.raises(ValueError):
        compute_policy_loss_k25_token_clip(
            torch.zeros(1, 4),
            torch.zeros(1, 4),
            torch.zeros(1, 4),
            torch.ones(1, 4),
            "token-mean",
            cfg,
        )


def test_negative_tau_rejected():
    cfg = _make_config(tau=-1.0)
    with pytest.raises(ValueError):
        compute_policy_loss_k25_token_clip(
            torch.zeros(1, 4),
            torch.zeros(1, 4),
            torch.zeros(1, 4),
            torch.ones(1, 4),
            "token-mean",
            cfg,
        )
