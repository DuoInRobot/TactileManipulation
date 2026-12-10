#!/usr/bin/env bash
# Perception pretraining -> full-network joint training, using the same model.
set -euo pipefail
future_dp_dir="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")"
exec bash "$future_dp_dir/train_future_dp_mlp.sh" \
  --config "$future_dp_dir/train_two_stage_config.json" \
  --trials-file "$future_dp_dir/future_dp_recordings_61_20261028.json" \
  "$@"
