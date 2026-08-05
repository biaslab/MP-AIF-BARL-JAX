#!/usr/bin/env bash
#SBATCH --job-name=lp-cpu-dc-rollout
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cpu_dc_rollout_%x_%A_%a.out
#SBATCH --error=logs/cpu_dc_rollout_%x_%A_%a.err
# Required env: PLANNER, POLICY, N_SHARDS
# Array bounds are passed by the submit script: --array=0-(N_SHARDS-1)
#
# Rollout-policy ablation arm of job_cpu_door_code.sh: uniform (the
# shipped default) vs eps_greedy_q (Guez et al. 2012's epsilon-greedy
# rollout against an off-policy-learned Q-hat). Each shard runs
# ceil(n_seeds/N_SHARDS) seeds of PLANNER on a single Genoa core.
# --time matches job_cpu_door_code_depth.sh: eps_greedy_q adds one RNG
# draw and one Q-hat update per rollout step, which is negligible next to
# the categorical successor sampling already in the loop.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

source cluster/setup_env_cpu.sh
export JAX_PLATFORMS=cpu

PLANNER="${PLANNER:?PLANNER not set}"
POLICY="${POLICY:?POLICY not set}"
N_SHARDS="${N_SHARDS:?N_SHARDS not set}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"

mkdir -p logs "output/door_code_rollout/${POLICY}/shards"

read_param() {
    uv run python -c "import yaml; p=yaml.safe_load(open('params.yaml')); v=p$1; print(str(v).lower() if isinstance(v, bool) else v)"
}

TOTAL_SEEDS=$(read_param "['door_code_rollout']['n_seeds']")

echo "host=$(hostname) date=$(date -Is) planner=${PLANNER} policy=${POLICY} shard=${SHARD_INDEX}/${N_SHARDS}"
uv run python -c "import jax; print(f'JAX devices: {jax.devices()}')"

uv run python scripts/run_door_code.py \
    --planner "$PLANNER" \
    --K "$(read_param "['env']['K']")" \
    --lock-length "$(read_param "['env']['lock_length']")" \
    --probe-noise "$(read_param "['env']['probe_noise']")" \
    --n-episodes "$(read_param "['runner']['n_episodes']")" \
    --max-steps "$(read_param "['runner']['max_steps']")" \
    --horizon "$(read_param "['runner']['horizon']")" \
    --seed "$(read_param "['runner']['seed']")" \
    --learn-on-failure "$(read_param "['runner']['learn_on_failure']")" \
    --clip-horizon "$(read_param "['runner']['clip_horizon']")" \
    --planner-iterations "$(read_param "['planner']['iterations']")" \
    --planner-damping "$(read_param "['planner']['damping']")" \
    --boss-n-samples "$(read_param "['planner']['boss_n_samples']")" \
    --bamcp-n-simulations "$(read_param "['planner']['bamcp_n_simulations']")" \
    --bamcp-depth "$(read_param "['planner']['bamcp_depth']")" \
    --bamcp-ucb-c "$(read_param "['planner']['bamcp_ucb_c']")" \
    --bamcp-gamma "$(read_param "['planner']['bamcp_gamma']")" \
    --rollout-policy "$POLICY" \
    --rollout-epsilon "$(read_param "['door_code_rollout']['epsilon']")" \
    --rollout-q-lr "$(read_param "['door_code_rollout']['q_lr']")" \
    --total-seeds "$TOTAL_SEEDS" \
    --n-shards "$N_SHARDS" \
    --shard-index "$SHARD_INDEX" \
    --output "output/door_code_rollout/${POLICY}/shards/${PLANNER}.shard$(printf '%02d' "$SHARD_INDEX").json"

echo "done planner=${PLANNER} policy=${POLICY} shard=${SHARD_INDEX} at $(date -Is)"
