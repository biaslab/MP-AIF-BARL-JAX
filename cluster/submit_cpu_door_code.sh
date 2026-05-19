#!/usr/bin/env bash
# Submit one SLURM array job per CPU-only planner for the door_code
# stage. Each array task runs one shard of seeds on a single Genoa core.
# Aggregation is a separate login-node step (see
# cluster/aggregate_cpu_all.sh) once the array completes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p logs

CPU_PLANNERS=(belief_q boss bamcp pomcp ids random)
N_SHARDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['cpu']['door_code']['n_shards'])")
TOTAL_SEEDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['runner']['n_seeds'])")
if [ "$N_SHARDS" -gt "$TOTAL_SEEDS" ]; then
    echo "  clamping n_shards ${N_SHARDS} -> ${TOTAL_SEEDS} (only ${TOTAL_SEEDS} seeds)"
    N_SHARDS="$TOTAL_SEEDS"
fi

echo "=== door_code (CPU): ${#CPU_PLANNERS[@]} planners x ${N_SHARDS} shards ==="
for planner in "${CPU_PLANNERS[@]}"; do
    OUTPUT="output/door_code/${planner}.json"
    if [ -f "$OUTPUT" ]; then
        echo "  ${planner}: skipped (${OUTPUT} exists)"
        continue
    fi
    JID=$(sbatch --parsable \
        --job-name="dc-cpu-${planner}" \
        --export="ALL,PLANNER=${planner},N_SHARDS=${N_SHARDS}" \
        --array="0-$((N_SHARDS - 1))" \
        cluster/job_cpu_door_code.sh)
    AJID=$(sbatch --parsable \
        --job-name="agg-cpu-door_code-${planner}" \
        --dependency=afterok:"$JID" \
        --kill-on-invalid-dep=yes \
        --export="ALL,STAGE=door_code,PLANNER=${planner}" \
        cluster/job_aggregate.sh)
    echo "  ${planner}: array ${JID}, aggregate ${AJID}"
done

echo ""
echo "Monitor:  squeue -u \$USER"
