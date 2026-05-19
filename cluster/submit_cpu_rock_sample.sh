#!/usr/bin/env bash
# Submit one SLURM array job per CPU-only planner for the rock_sample
# stage. One shard per planner (typically), with --workers parallelism
# across seeds inside the shard.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p logs

CPU_PLANNERS=(bamcp boss factored_bamcp ids random)
N_SHARDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['rock_sample']['n_shards'])")
WORKERS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['rock_sample']['workers'])")
TOTAL_SEEDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['rock_sample']['runner']['n_seeds'])")
if [ "$N_SHARDS" -gt "$TOTAL_SEEDS" ]; then
    echo "  clamping n_shards ${N_SHARDS} -> ${TOTAL_SEEDS} (only ${TOTAL_SEEDS} seeds)"
    N_SHARDS="$TOTAL_SEEDS"
fi

echo "=== rock_sample (CPU): ${#CPU_PLANNERS[@]} planners x ${N_SHARDS} shards x ${WORKERS} workers ==="
for planner in "${CPU_PLANNERS[@]}"; do
    OUTPUT="output/rock_sample/${planner}.json"
    if [ -f "$OUTPUT" ]; then
        echo "  ${planner}: skipped (${OUTPUT} exists)"
        continue
    fi
    JID=$(sbatch --parsable \
        --job-name="rs-cpu-${planner}" \
        --export="ALL,PLANNER=${planner},N_SHARDS=${N_SHARDS},WORKERS=${WORKERS}" \
        --array="0-$((N_SHARDS - 1))" \
        cluster/job_cpu_rock_sample.sh)
    AJID=$(sbatch --parsable \
        --job-name="agg-cpu-rock_sample-${planner}" \
        --dependency=afterok:"$JID" \
        --kill-on-invalid-dep=yes \
        --export="ALL,STAGE=rock_sample,PLANNER=${planner}" \
        cluster/job_aggregate.sh)
    echo "  ${planner}: array ${JID}, aggregate ${AJID}"
done

echo ""
echo "Monitor:  squeue -u \$USER"
