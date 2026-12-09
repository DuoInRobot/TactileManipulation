#!/usr/bin/env bash
set -euo pipefail
future_dp_script="$(realpath -- "${BASH_SOURCE[0]}")"
future_dp_project="$(cd -- "$(dirname -- "$future_dp_script")/.." && pwd -P)"
cd -- "$future_dp_project"
future_dp_python="${POLICY_PYTHON:-${CONDA_ROOT:-$HOME/miniconda3}/envs/lerobot_rm65/bin/python}"
[[ -x "$future_dp_python" ]] || { echo 'Set POLICY_PYTHON to the existing lerobot_rm65 Python.' >&2; exit 1; }
exec bash "$future_dp_project/scripts/with_python_env.sh" "$future_dp_python" -u -m placement_future_dp_mlp.train "$@"
