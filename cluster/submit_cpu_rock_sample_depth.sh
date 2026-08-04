#!/usr/bin/env bash
# Submit one SLURM array job per (depth, planner) cell for the
# rock_sample MCTS depth-sensitivity ablation on CPU. Depths come from
# params.yaml's rock_sample_depth.depth_sweep list; the planner slate is
# BAMCP + IDS only (BOSS and Factored-BAMCP take their action values from
# the same MCTS machinery, so they would trace the same curve).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p logs

CPU_PLANNERS=(bamcp ids)
DEPTH_LIST=$(uv run python -c \
    "import yaml; print(' '.join(str(d) for d in yaml.safe_load(open('params.yaml'))['rock_sample_depth']['depth_sweep']))")
N_SHARDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['rock_sample_depth']['n_shards'])")
WORKERS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['rock_sample_depth']['workers'])")
MAX_CONCURRENT=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['rock_sample_depth']['max_concurrent'])")
TOTAL_SEEDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['rock_sample_depth']['n_seeds'])")
N_EPISODES=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['rock_sample']['runner']['n_episodes'])")
if [ "$N_SHARDS" -gt "$TOTAL_SEEDS" ]; then
    echo "  clamping n_shards ${N_SHARDS} -> ${TOTAL_SEEDS} (only ${TOTAL_SEEDS} seeds)"
    N_SHARDS="$TOTAL_SEEDS"
fi

echo "=== rock_sample_depth (CPU): depth in {${DEPTH_LIST}} x ${#CPU_PLANNERS[@]} planners x ${N_SHARDS} shards x ${WORKERS} workers ==="
for DEPTH in $DEPTH_LIST; do
    for planner in "${CPU_PLANNERS[@]}"; do
        OUTPUT="output/rock_sample_depth/depth${DEPTH}/${planner}.json"
        if [ -f "$OUTPUT" ]; then
            echo "  depth=${DEPTH} ${planner}: skipped (${OUTPUT} exists)"
            continue
        fi
        MISSING=$(uv run python cluster/_missing_shards.py \
            --shard-dir "output/rock_sample_depth/depth${DEPTH}/shards" \
            --planner "${planner}" \
            --runner rock_sample \
            --n-shards "${N_SHARDS}" \
            --total-seeds "${TOTAL_SEEDS}" \
            --n-episodes "${N_EPISODES}")
        if [ -z "$MISSING" ]; then
            AJID=$(sbatch --parsable \
                --job-name="agg-cpu-rsd-d${DEPTH}-${planner}" \
                --export="ALL,STAGE=rock_sample_depth,PLANNER=${planner},DEPTH=${DEPTH}" \
                cluster/job_aggregate.sh)
            echo "  depth=${DEPTH} ${planner}: all shards present, aggregate ${AJID}"
            continue
        fi
        JID=$(sbatch --parsable \
            --job-name="rsd-cpu-d${DEPTH}-${planner}" \
            --export="ALL,PLANNER=${planner},DEPTH=${DEPTH},N_SHARDS=${N_SHARDS},WORKERS=${WORKERS}" \
            --array="${MISSING}%${MAX_CONCURRENT}" \
            cluster/job_cpu_rock_sample_depth.sh)
        AJID=$(sbatch --parsable \
            --job-name="agg-cpu-rsd-d${DEPTH}-${planner}" \
            --dependency=afterok:"$JID" \
            --kill-on-invalid-dep=yes \
            --export="ALL,STAGE=rock_sample_depth,PLANNER=${planner},DEPTH=${DEPTH}" \
            cluster/job_aggregate.sh)
        echo "  depth=${DEPTH} ${planner}: array ${JID} (missing=${MISSING}), aggregate ${AJID}"
    done
done

echo ""
echo "Monitor:  squeue -u \$USER"
