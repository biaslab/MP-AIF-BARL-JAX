#!/usr/bin/env bash
# Snellius environment setup. Source this from any job script — and run
# it once on the login node first to build the venv (compute nodes lack
# internet, so the install must happen before sbatch).
#
# Usage:
#   source cluster/setup_env.sh
#
# NOTE: this file is meant to be *sourced*, so it deliberately does not
# `set -euo pipefail` at the top — that would kill the caller's shell on
# any failure. Job scripts that source it already enable strict mode
# themselves; on the login node, individual failing commands are
# surfaced via explicit `|| return 1` below.

PYTHON_MODULE="Python/3.11.3-GCCcore-12.3.0"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

module purge || return 1
module load 2023 || return 1
module load "$PYTHON_MODULE" || return 1
# Do NOT load a CUDA module: jax[cuda12] ships its own CUDA libs and a
# system CUDA on LD_LIBRARY_PATH causes version conflicts.

# uv is the project's mandated package manager (CLAUDE.md). Bootstrap a
# standalone install into ~/.local/bin on first use; idempotent thereafter.
if ! command -v uv &>/dev/null; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "Installing uv into ~/.local/bin (login-node only) ..."
        curl -LsSf https://astral.sh/uv/install.sh | sh \
            || { echo "uv install failed" >&2; return 1; }
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

export UV_PROJECT_ENVIRONMENT="$PROJECT_DIR/.venv-gpu"

# Build (or refresh) the venv from the lockfile. uv sync is fast when
# already in sync; on compute nodes with no internet it succeeds as long
# as the venv was prepared on the login node first.
if [ ! -d "$UV_PROJECT_ENVIRONMENT" ]; then
    echo "Creating $UV_PROJECT_ENVIRONMENT with --extra gpu ..."
fi
uv sync --extra gpu --project "$PROJECT_DIR" \
    || { echo "uv sync --extra gpu failed" >&2; return 1; }

# Surface the venv tools on PATH so plain `python` / `uv run` work.
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
