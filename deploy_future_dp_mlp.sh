#!/usr/bin/env bash
set -euo pipefail
ssl_script="$(realpath -- "${BASH_SOURCE[0]}")"
ssl_project_dir="$(cd -- "$(dirname -- "$ssl_script")/.." && pwd -P)"
cd -- "$ssl_project_dir"
ssl_conda_root="${CONDA_ROOT:-$HOME/miniconda3}"
ssl_policy_python="${POLICY_PYTHON:-$ssl_conda_root/envs/lerobot_rm65/bin/python}"
ssl_hardware_python="${HARDWARE_PYTHON:-$ssl_conda_root/envs/touchsensor/bin/python}"
ssl_config=dp_deploy_config.json
ssl_capture_config=capture_demo_config.json
ssl_output=
ssl_simulate=false
ssl_check_only=false
ssl_bridge_args=()
ssl_policy_args=()
while (($#)); do
    case "$1" in
        --execute) ssl_bridge_args+=(--allow-motion); ssl_policy_args+=(--execute); shift ;;
        --check-only) ssl_check_only=true; shift ;;
        --simulate) ssl_simulate=true; ssl_bridge_args+=(--simulate); ssl_policy_args+=(--simulate); shift ;;
        --headless) ssl_bridge_args+=(--headless); shift ;;
        --demo-model|--record-inputs) ssl_policy_args+=("$1"); shift ;;
        --config|--capture-config|--output)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            case "$1" in
                --config) ssl_config="$2" ;;
                --capture-config) ssl_capture_config="$2" ;;
                --output) ssl_output="$2" ;;
            esac
            shift 2 ;;
        --checkpoint|--device|--seed|--duration|--max-predictions|--plan-hz|--send-hz)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            ssl_policy_args+=("$1" "$2"); shift 2 ;;
        -h|--help)
            echo 'Usage: bash placement_future_dp_mlp/deploy_future_dp_mlp.sh --checkpoint PATH [--execute] [--record-inputs]'
            echo 'Offline demo: bash placement_future_dp_mlp/deploy_future_dp_mlp.sh --simulate --demo-model --headless --device cpu --max-predictions 3'
            echo 'Preflight without hardware: add --check-only'
            echo 'Options: --config PATH --capture-config PATH --output NEW_DIR --device cpu|cuda'
            echo '         --seed N --duration SECONDS --max-predictions N --plan-hz HZ --send-hz HZ'
            echo 'Deployment defaults: 15 Hz replanning and 15 Hz TCP sends.'
            echo 'Default is shadow preview. Physical execution: start unloaded, I/C, A then R; S stops, Q exits.'
            exit 0 ;;
        *) echo "Unknown future DP MLP option: $1" >&2; exit 2 ;;
    esac
done
if "$ssl_simulate" && [[ -z "${HARDWARE_PYTHON:-}" ]]; then
    ssl_hardware_python="$ssl_policy_python"
fi
[[ -x "$ssl_policy_python" ]] || { echo 'Set POLICY_PYTHON and HARDWARE_PYTHON to installed environment executables.' >&2; exit 1; }
[[ -f "$ssl_config" && -f "$ssl_capture_config" ]] || { echo 'Device configuration missing.' >&2; exit 1; }
# Check compatibility before starting any hardware owner or creating a run.
bash "$ssl_project_dir/scripts/with_python_env.sh" "$ssl_policy_python" -m "${FUTURE_DP_POLICY_MODULE:-placement_future_dp_mlp.deploy}" --check-only --config "$ssl_config" "${ssl_policy_args[@]}"
if "$ssl_check_only"; then exit 0; fi
[[ -x "$ssl_hardware_python" ]] || { echo "Hardware Python missing: $ssl_hardware_python" >&2; exit 1; }
if [[ -n "$ssl_output" ]]; then
    [[ ! -e "$ssl_output" ]] || { echo 'Output already exists; choose a new --output.' >&2; exit 1; }
    mkdir -p -- "$ssl_output"
    ssl_run_dir="$ssl_output"
else
    ssl_run_dir="$(mktemp -d "$ssl_project_dir/outputs/${FUTURE_DP_LOG_PREFIX:-future_dp_mlp_live}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_XXXXXX")"
fi
ssl_socket="/tmp/ag95_future_dp_mlp_${UID}_$$.sock"
ssl_bridge_pid=
ssl_policy_pid=
exec 3<&0
cleanup() {
    if [[ -n "$ssl_policy_pid" ]]; then
        kill -TERM "$ssl_policy_pid" 2>/dev/null || true
        wait "$ssl_policy_pid" || true
    fi
    if [[ -n "$ssl_bridge_pid" ]]; then
        kill -TERM "$ssl_bridge_pid" 2>/dev/null || true
        wait "$ssl_bridge_pid" || true
    fi
    exec 3<&-
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Future DP MLP logs: $ssl_run_dir"
bash "$ssl_project_dir/scripts/with_python_env.sh" "$ssl_hardware_python" -u -m "${FUTURE_DP_BRIDGE_MODULE:-placement_future_dp_mlp.bridge}" \
    --socket "$ssl_socket" --config "$ssl_config" --capture-config "$ssl_capture_config" \
    --log "$ssl_run_dir/bridge.jsonl" "${ssl_bridge_args[@]}" &
ssl_bridge_pid=$!
bash "$ssl_project_dir/scripts/with_python_env.sh" "$ssl_policy_python" -u -m "${FUTURE_DP_POLICY_MODULE:-placement_future_dp_mlp.deploy}" --socket "$ssl_socket" \
    --config "$ssl_config" --output "$ssl_run_dir" "${ssl_policy_args[@]}" <&3 &
ssl_policy_pid=$!
wait "$ssl_policy_pid"
