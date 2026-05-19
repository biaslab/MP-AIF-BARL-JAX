#!/usr/bin/env bash
# Submit one SLURM array job per GPU-eligible planner for the
# factored_tiger stage.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
mkdir -p logs

GPU_PLANNERS=(aif vbp psrl oracle)
N_SHARDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['cluster']['factored_tiger']['n_shards'])")
TOTAL_SEEDS=$(uv run python -c \
    "import yaml; print(yaml.safe_load(open('params.yaml'))['factored_tiger']['runner']['n_seeds'])")
if [ "$N_SHARDS" -gt "$TOTAL_SEEDS" ]; then
    echo "  clamping n_shards ${N_SHARDS} -> ${TOTAL_SEEDS} (only ${TOTAL_SEEDS} seeds)"
    N_SHARDS="$TOTAL_SEEDS"
fi

echo "=== factored_tiger: ${#GPU_PLANNERS[@]} planners x ${N_SHARDS} shards ==="
for planner in "${GPU_PLANNERS[@]}"; do
    OUTPUT="output/factored_tiger/${planner}.json"
    if [ -f "$OUTPUT" ]; then
        echo "  ${planner}: skipped (${OUTPUT} exists)"
        continue
    fi
    JID=$(sbatch --parsable \
        --job-name="ft-${planner}" \
        --export="ALL,PLANNER=${planner},N_SHARDS=${N_SHARDS}" \
        --array="0-$((N_SHARDS - 1))" \
        cluster/job_factored_tiger.sh)
    AJID=$(sbatch --parsable \
        --job-name="agg-factored_tiger-${planner}" \
        --dependency=afterok:"$JID" \
        --kill-on-invalid-dep=yes \
        --export="ALL,STAGE=factored_tiger,PLANNER=${planner}" \
        cluster/job_aggregate.sh)
    echo "  ${planner}: array ${JID}, aggregate ${AJID}"
done

echo ""
echo "Monitor:  squeue -u \$USER"
