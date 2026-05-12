#!/usr/bin/env bash
# Submit all five experiment stages to Snellius.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

bash cluster/submit_door_code.sh
bash cluster/submit_minigrid_door_code.sh
bash cluster/submit_rock_sample.sh
bash cluster/submit_rock_sample_kscaling.sh
bash cluster/submit_factored_tiger.sh

echo ""
echo "All stages submitted. Monitor:  squeue -u \$USER"
echo "When everything is done, aggregate:  bash cluster/aggregate_all.sh"
