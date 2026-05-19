#!/usr/bin/env bash
# Submit all five experiment stages on both GPU and CPU partitions.
# Each submit script self-chains an aggregate job via SLURM dependency
# (afterany on the array JIDs), so no manual aggregation step is needed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

bash cluster/submit_door_code.sh
bash cluster/submit_minigrid_door_code.sh
bash cluster/submit_rock_sample.sh
bash cluster/submit_rock_sample_kscaling.sh
bash cluster/submit_factored_tiger.sh

bash cluster/submit_cpu_door_code.sh
bash cluster/submit_cpu_minigrid_door_code.sh
bash cluster/submit_cpu_rock_sample.sh
bash cluster/submit_cpu_rock_sample_kscaling.sh
bash cluster/submit_cpu_factored_tiger.sh

echo ""
echo "All GPU + CPU stages submitted. Each stage has an aggregate job"
echo "queued behind its arrays (afterany dependency)."
echo "Monitor:  squeue -u \$USER"
