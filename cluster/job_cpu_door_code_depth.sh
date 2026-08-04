#!/usr/bin/env bash
#SBATCH --job-name=lp-cpu-dc-depth
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cpu_dc_depth_%x_%A_%a.out
#SBATCH --error=logs/cpu_dc_depth_%x_%A_%a.err
# Required env: PLANNER, DEPTH, N_SHARDS
# Array bounds are passed by the submit script: --array=0-(N_SHARDS-1)
#
# MCTS depth-sensitivity arm of job_cpu_door_code.sh. Each shard runs
# ceil(n_seeds/N_SHARDS) seeds of PLANNER at DEPTH total simulated
# lookahead (tree descent + leaf rollout) on a single Genoa core.
# --time sized for the deepest arm, which is now the canonical depth=8:
# the sweep tops out at H because min(depth, horizon) saturates above it
# (see params.yaml), so no cell costs more than the canonical run + margin.
# DEPTH is fed to BOTH --bamcp-depth and --ids-bamcp-depth so the cell
# name means the same thing for both planners in the slate.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

source cluster/setup_env_cpu.sh
export JAX_PLATFORMS=cpu

PLANNER="${PLANNER:?PLANNER not set}"
DEPTH="${DEPTH:?DEPTH not set}"
N_SHARDS="${N_SHARDS:?N_SHARDS not set}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"

mkdir -p logs "output/door_code_depth/depth${DEPTH}/shards"

read_param() {
    uv run python -c "import yaml; p=yaml.safe_load(open('params.yaml')); v=p$1; print(str(v).lower() if isinstance(v, bool) else v)"
}

TOTAL_SEEDS=$(read_param "['door_code_depth']['n_seeds']")

echo "host=$(hostname) date=$(date -Is) planner=${PLANNER} depth=${DEPTH} shard=${SHARD_INDEX}/${N_SHARDS}"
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
    --bamcp-n-simulations "$(read_param "['planner']['bamcp_n_simulations']")" \
    --bamcp-depth "$DEPTH" \
    --bamcp-ucb-c "$(read_param "['planner']['bamcp_ucb_c']")" \
    --bamcp-gamma "$(read_param "['planner']['bamcp_gamma']")" \
    --ids-bamcp-n-simulations "$(read_param "['planner']['ids_bamcp_n_simulations']")" \
    --ids-bamcp-depth "$DEPTH" \
    --ids-rollout-seed "$(read_param "['planner']['ids_rollout_seed']")" \
    --ids-epsilon-info "$(read_param "['planner']['ids_epsilon_info']")" \
    --total-seeds "$TOTAL_SEEDS" \
    --n-shards "$N_SHARDS" \
    --shard-index "$SHARD_INDEX" \
    --output "output/door_code_depth/depth${DEPTH}/shards/${PLANNER}.shard$(printf '%02d' "$SHARD_INDEX").json"

echo "done planner=${PLANNER} depth=${DEPTH} shard=${SHARD_INDEX} at $(date -Is)"
