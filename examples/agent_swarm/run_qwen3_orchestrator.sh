#!/usr/bin/env bash
# PARL (Kimi K2.5 §3) | Qwen3-8B orchestrator | FSDP | NVIDIA GPUs
#
# Trains an orchestrator policy that dynamically spawns frozen sub-agents
# from the pool defined in subagent_pool.yaml. The reward decomposes as
#   r_PARL(t) = lambda1(t) * r_parallel + lambda2(t) * r_finish + r_perf
# with lambda1/lambda2 annealed to 0 over `algorithm.parl.anneal_steps`.
# Policy is updated with the K2.5 token-level log-ratio clip + tau regulariser
# (§4.4.2). Advantages use the group-mean baseline ("parl" estimator).
#
# Required local data: a parquet of wide-search-style prompts at
#   $HOME/data/parl_widesearch/{train,val}.parquet
# (you can substitute any agentic dataset whose `compute_score` returns a
# scalar in [0, 1]).

set -xeuo pipefail

INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

train_batch_size=${TRAIN_BATCH_SIZE:-256}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-64}
max_prompt_length=${MAX_PROMPT_LENGTH:-2048}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}

actor_lr=${ACTOR_LR:-5e-7}
rollout_n=${ROLLOUT_N:-4}

# PARL hyperparameters
LAMBDA1_INIT=${LAMBDA1_INIT:-0.1}
LAMBDA2_INIT=${LAMBDA2_INIT:-0.05}
ANNEAL_STEPS=${ANNEAL_STEPS:-500}
K25_ALPHA=${K25_ALPHA:--0.2}
K25_BETA=${K25_BETA:-0.2}
K25_TAU=${K25_TAU:-1e-3}

total_epochs=${TOTAL_EPOCHS:-3}
save_freq=${SAVE_FREQ:-50}
test_freq=${TEST_FREQ:-25}

project_name=${PROJECT_NAME:-verl_parl}
experiment_name=${EXPERIMENT_NAME:-qwen3_8b_orchestrator}

REPO_ROOT=${REPO_ROOT:-$(pwd)}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=parl \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.parl.lambda1_init=${LAMBDA1_INIT} \
    algorithm.parl.lambda2_init=${LAMBDA2_INIT} \
    algorithm.parl.anneal_steps=${ANNEAL_STEPS} \
    algorithm.parl.subagent_pool_path=${REPO_ROOT}/examples/agent_swarm/subagent_pool.yaml \
    algorithm.parl.r_parallel_mode=fraction_of_stages \
    algorithm.parl.max_subagents_init=8 \
    reward_model.reward_manager=parl \
    actor_rollout_ref.actor.policy_loss.loss_mode=k25_token_clip \
    actor_rollout_ref.actor.policy_loss.k25_alpha=${K25_ALPHA} \
    actor_rollout_ref.actor.policy_loss.k25_beta=${K25_BETA} \
    actor_rollout_ref.actor.policy_loss.k25_tau=${K25_TAU} \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=${REPO_ROOT}/examples/agent_swarm/agent_loop_registry.yaml \
    actor_rollout_ref.rollout.agent.default_agent_loop=orchestrator_agent \
    actor_rollout_ref.rollout.name=${INFER_BACKEND} \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=${actor_lr} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    data.train_files=$HOME/data/parl_widesearch/train.parquet \
    data.val_files=$HOME/data/parl_widesearch/val.parquet \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.nnodes=${NNODES} \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.total_epochs=${total_epochs} \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    "$@"
