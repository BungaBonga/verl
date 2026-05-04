# Agent Swarm / PARL — Kimi K2.5 §3

This recipe trains an orchestrator policy that dynamically spawns frozen
specialised sub-agents in parallel, following the Parallel-Agent
Reinforcement Learning (PARL) framework from the Kimi K2.5 technical report.

## What gets trained

- **One trainable policy**: the *orchestrator*. It interacts with tools,
  decides whether/when to instantiate sub-agents, and assembles their
  outputs into a final answer.
- **N frozen sub-agents**: defined in `subagent_pool.yaml`. They are part of
  the *environment* — sub-agent tokens enter the trajectory through tool-role
  messages with `response_mask = 0`, so gradient never flows through them.

## Reward

```
r_PARL(t) = λ₁(t) · r_parallel + λ₂(t) · r_finish + r_perf
```

where:
- `r_perf`: task outcome from the dataset's `compute_score` callable.
- `r_parallel`: instantiation reward; default formula is the *fraction of
  stages that spawned a cohort* (configurable via
  `algorithm.parl.r_parallel_mode`). Prevents serial collapse.
- `r_finish`: `#finished sub-agents / max(1, #spawned)`. Discourages
  spurious parallelism.
- `λ₁, λ₂`: annealed linearly to 0 over `algorithm.parl.anneal_steps`.

## Critical-steps cost model

Every assistant turn that emits ≥1 tool call is recorded as a `StageRecord`.
The episode's *critical steps* are
```
Σ_t [S_main^(t) + max_i S_sub,i^(t)]
```
i.e. the longest sub-agent in each parallel cohort governs that stage's
cost. Logged as `parl/critical_steps` in extras.

## Loss

`actor.policy_loss.loss_mode=k25_token_clip` enables the token-level
log-ratio clip + τ·(log-ratio)² regulariser from §4.4.2:

- Tokens with `log(π_θ/π_old) ∉ [α, β]` are gradient-masked, regardless of
  advantage sign (a strict mask, not the `max(...)` trick).
- A `τ · (log-ratio)²` penalty stabilises long-horizon, multi-step rollouts.

Hyperparameters (defaults shown):
- `actor.policy_loss.k25_alpha = -0.2`
- `actor.policy_loss.k25_beta  = +0.2`
- `actor.policy_loss.k25_tau   = 1e-3`

## Advantage

`algorithm.adv_estimator=parl` resolves to a thin wrapper over
`compute_grpo_outcome_advantage` with `norm_adv_by_std_in_grpo=False` —
i.e. group-mean baseline `(r(x, y_j) − r̄(x))` as the K2.5 paper specifies.

## Launch

```bash
bash examples/agent_swarm/run_qwen3_orchestrator.sh
```

Override anything via the standard Hydra CLI:

```bash
LAMBDA1_INIT=0.2 ANNEAL_STEPS=1000 \
    bash examples/agent_swarm/run_qwen3_orchestrator.sh \
        trainer.total_training_steps=2000
```

## Metrics to watch

- `actor/k25_in_band_frac`, `actor/k25_log_ratio_mean`, `actor/k25_pg_loss`,
  `actor/k25_tau_loss`: tells you whether the log-ratio clip band is biting
  too aggressively (in_band_frac too low ⇒ widen `[α, β]` or warm up the
  policy with vanilla PPO first).
- `parl/r_perf`, `parl/r_parallel`, `parl/r_finish`: should see
  `r_parallel` grow during the early `anneal_steps` then become irrelevant
  as `λ₁ → 0`.
- `parl/lambda1`, `parl/lambda2`: should decay monotonically to 0 over
  `anneal_steps`.
- `parl/critical_steps`, `parl/num_subagents_spawned`,
  `parl/num_subagents_finished`: capacity / cohort behaviour. Healthy runs
  show `num_spawned > 0` for tasks that benefit from parallelism.

## v1 simplifications (deviations from §3 of the paper)

These are intentional and documented so future PRs can lift them:

1. **Sub-agents do a single LLM round-trip** (no internal ReAct loop). The
   paper's diagram shows sub-agents doing tool calls themselves — that's a
   richer scope. Sub-agents here see `[system, user]` messages, generate
   once, return text. `sub_steps` is therefore always `1`.
2. **Single shared inference cluster** for orchestrator + sub-agents. The
   paper specifies separate frozen-checkpoint endpoints; the v1 binding
   uses the orchestrator's own `LLMServerClient` for sub-agents, with
   `response_mask=0` providing the gradient isolation. Production
   deployments should plug in dedicated frozen clients.
3. **MuonClip optimizer** is not wired up; we use AdamW (verl default).
4. **`r_parallel` formula** is "fraction of stages that spawned a cohort"
   by default; the paper does not pin a specific form. Two alternatives
   (`count_normalised`, `cohort_size_avg`) are exposed via
   `algorithm.parl.r_parallel_mode`.
5. **Critical-steps as a budget**: logged for observability and exposed via
   `algorithm.parl.critical_steps_budget` for *validation* cutoffs only.
   Not enforced as a hard cap during training.

## Files

- [`run_qwen3_orchestrator.sh`](run_qwen3_orchestrator.sh) — entry script.
- [`subagent_pool.yaml`](subagent_pool.yaml) — sub-agent pool definition.
- [`agent_loop_registry.yaml`](agent_loop_registry.yaml) — registers the
  `orchestrator_agent` agent loop with the `AgentLoopWorker`.

## Implementation map

The plumbing lives across these modules:

- `verl/experimental/agent_swarm/orchestrator_agent_loop.py` — the
  `@register("orchestrator_agent")` agent loop. Subclasses `ToolAgentLoop`,
  injects the spawn tools, manages per-turn `StageRecord` lifecycle.
- `verl/experimental/agent_swarm/spawn_subagents_tool.py` — the
  `create_subagent` and `assign_task` tools.
- `verl/experimental/agent_swarm/subagent_pool.py` — pre-existing pool
  abstraction (frozen `LLMServerClient` per sub-agent name).
- `verl/experimental/agent_swarm/critical_steps.py` — pre-existing
  `StageRecord` and `compute_critical_steps`.
- `verl/workers/reward_manager/parl.py` — the `@register("parl")` reward
  manager that wraps `NaiveRewardManager` for `r_perf` and adds the
  auxiliaries.
- `verl/workers/reward_manager/parl_lambda.py` — `LambdaScheduler` for
  λ₁, λ₂ annealing.
- `verl/trainer/ppo/core_algos.py` — `@register_policy_loss("k25_token_clip")`
  and `@register_adv_est("parl")`.
- `verl/trainer/config/algorithm.py` — `PARLConfig` dataclass.
- `verl/workers/config/actor.py` — `PolicyLossConfig.{k25_alpha, k25_beta,
  k25_tau}`.
