"""Checkpoint-backed SSL client; device ownership stays in the separate bridge."""
import argparse
from datetime import datetime
import json
import math
from numbers import Real
from pathlib import Path
import queue
import signal
import socket
import threading
import time

import torch

from placement_dp.deploy import _terminal
from placement_dp.ipc import recv_packet, send_packet
from .checkpoint import demo_bundle, load_bundle
from .config import FutureDPConfig
from .model import FutureDiffusionPolicy
from .runtime import ContactSSLWorker, LiveFuturePolicy, RELEASE_START_STEP_UNITS


def deployment_rates(runtime, send_hz=None):
    """Separate the trained action grid from deployment planning and TCP sends."""
    action_hz = runtime.config.control_hz
    send_hz = action_hz if send_hz is None else send_hz
    if (isinstance(send_hz, bool) or not isinstance(send_hz, Real)
            or not math.isfinite(send_hz) or send_hz <= 0):
        raise ValueError('send_hz must be a positive finite real number')
    ratio = send_hz/action_hz
    if ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=1e-9):
        raise ValueError('send_hz must be an integer multiple of the trained control_hz')
    return dict(action_hz=action_hz, observation_hz=action_hz,
                plan_hz=runtime.plan_hz, send_hz=float(send_hz))


def load_runtime(args):
    """Validate artifacts before starting IPC; random policies are simulation-only."""
    torch.set_num_threads(2)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use --device cpu for offline preview')
    if args.demo_model:
        if not args.simulate: raise ValueError('--demo-model requires --simulate')
        torch.manual_seed(args.seed)
        saved = demo_bundle()
        model = FutureDiffusionPolicy(FutureDPConfig(**saved['model_config']))
        model.load_state_dict(saved['model'], strict=True)
        model.to(args.device).eval()
    else:
        if not args.checkpoint: raise ValueError('--checkpoint is required for a newly trained future_dp_mlp policy')
        try:
            model, saved = load_bundle(args.checkpoint, args.device, allow_synthetic=bool(args.simulate))
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError('Checkpoint loading failed: '+str(exc)) from exc
    runtime = LiveFuturePolicy(model, saved, args.device, args.seed,
                            plan_hz=getattr(args, 'plan_hz', None))
    deployment_rates(runtime, getattr(args, 'send_hz', None))
    return runtime, saved


def deploy(args, runtime, saved, *, history_cls=None):
    from placement_future_dp_mlp.live import SSLLiveHistory
    rates = deployment_rates(runtime, getattr(args, 'send_hz', None))
    root = Path(args.output or f'outputs/future_dp_mlp_live_{datetime.now():%Y%m%d_%H%M%S_%f}')
    root.mkdir(parents=True, exist_ok=True)
    stream = (root/'policy.jsonl').open('x', encoding='utf-8', buffering=1)
    def log(event, **details):
        stream.write(json.dumps(dict(ts_ns=time.monotonic_ns(), event=event, **details),
                                ensure_ascii=False, allow_nan=False)+'\n')
    metadata = dict(model_type=saved['model_type'],
        checkpoint=None if args.demo_model else str(Path(args.checkpoint).resolve()),
        artifact_kind=saved['artifact_kind'], model_config=saved['model_config'],
        deployment=saved['deployment'], label_semantics=saved['label_semantics'],
        training_metadata=saved['training_metadata'], execute_requested=args.execute, seed=args.seed,
        effective_deployment_rates=rates)
    if 'event_config' in saved:
        metadata['event_config'] = saved['event_config']
    if getattr(runtime,'release_uses_feedback',False):
        release = runtime.release.config
        metadata['effective_release'] = dict(threshold=release.threshold,confirm_steps=release.confirm_steps,
            opening_rate_units_s=release.opening_rate*1000,start_round_down_units=RELEASE_START_STEP_UNITS)
    (root/'policy_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    inputs = root/'inputs' if args.record_inputs else None
    if inputs: inputs.mkdir(exist_ok=False)
    worker = ContactSSLWorker(runtime, inputs)
    history = (history_cls or SSLLiveHistory)(saved)
    commands = queue.Queue(); epoch = [0]; shutdown = threading.Event()
    threading.Thread(target=_terminal, args=(commands, epoch), daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: shutdown.set())
    sock = socket.socket(socket.AF_UNIX); sock.settimeout(1.)
    latest = {}; count = 0; observation_timing = {}
    settings = json.loads(Path(args.config).read_text())
    max_age_ms = float(settings.get('max_target_age_s', .25))*1000

    def request(meta, arrays=None):
        send_packet(sock, meta, arrays)
        response, values = recv_packet(sock)
        if 'status' in response:
            latest.update(response['status'])
            epoch[0] = response['status']['stop_epoch']
            worker.update_status(response['status'])
        if not response.get('ok'): raise ValueError(response.get('error', 'Bridge rejected request'))
        return response, values

    def deliver_prediction():
        """Send completed work before bulk observation processing can age it.

        Return whether the requested prediction-count exit has been reached.
        Command/context checks stay ahead of delivery in the main loop.
        """
        nonlocal count
        try: result = worker.results.get_nowait()
        except queue.Empty: return False
        consumed_ns = time.monotonic_ns()
        worker.acknowledge()
        diagnostics = result.setdefault('diagnostics', {})
        timing = diagnostics.setdefault('timing_ms', {})
        preparation = observation_timing.pop(result['observation_ns'], {})
        timing.update(preparation.get('timing_ms', {}))
        if preparation:
            diagnostics.update(observation_pages=preparation['pages'],
                               observation_bytes=preparation['bytes'])
        if result.get('worker_finished_ns') is not None:
            timing['result_queue_wait'] = max(0., (consumed_ns-result['worker_finished_ns'])/1e6)
        if not worker.result_is_current(result):
            log('PREDICTION_DROPPED', reason='Control state changed')
        elif 'error' in result:
            log('INFERENCE_ERROR', error=result['error'])
            if latest.get('mode') in ('RUN', 'STEP'):
                request(dict(op='stop', reason='Inference failed: '+result['error']))
            raise RuntimeError('Future DP MLP inference failed: '+result['error'])
        else:
            age_ms = (time.monotonic_ns()-result['observation_ns'])/1e6
            if not history.ready or not 0 <= age_ms <= max_age_ms:
                log('PREDICTION_DROPPED', reason='History invalid or prediction expired', age_ms=age_ms)
                if latest.get('mode') in ('RUN', 'STEP'):
                    request(dict(op='stop', reason='Prediction expired'))
            else:
                delivered_started = time.monotonic_ns()
                response, _ = request(dict(op='prediction', observation_ns=result['observation_ns'],
                    ready=True, inference_ms=result['inference_ms'],
                    diagnostics=result['diagnostics'], **result['bridge_context']),
                    {'actions': result['actions'], 'target_ns': result['target_ns']})
                if response.get('accepted', True):
                    count += 1
                    log('PREDICTION', observation_ns=result['observation_ns'], age_ms=age_ms,
                        inference_ms=result['inference_ms'], actions=result['actions'].tolist(),
                        diagnostics=result['diagnostics'],
                        delivery_rpc_ms=(time.monotonic_ns()-delivered_started)/1e6)
        return bool(args.max_predictions and count >= args.max_predictions)

    def process_commands():
        """Operator changes revoke completed work before any further delivery."""
        while not commands.empty():
            command = commands.get_nowait()
            if command['op'] in ('quit', 'exit'):
                shutdown.set(); break
            if command['op'] not in ('i', 'o', 'c', 'arm', 'step', 'run', 'stop'):
                print('命令：i/o/c/arm/step/run/stop/quit', flush=True); continue
            try:
                response, _ = request(command)
                log('OPERATOR_COMMAND', command=command['op'], status=response['status'])
                print(response['status']['reason'], flush=True)
            except ValueError as exc:
                log('COMMAND_REJECTED', error=str(exc)); print('未执行：'+str(exc), flush=True)
        return shutdown.is_set()

    try:
        deadline = time.monotonic()+15.
        while True:
            try: sock.connect(args.socket); break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline or shutdown.wait(.05):
                    raise RuntimeError('Future DP MLP device bridge unavailable')
        cfg, live = runtime.config, saved['deployment']
        hello, _ = request(dict(op='hello', architecture='future_dp_mlp', modality='vision_tactile',
            hz=cfg.control_hz, plan_hz=runtime.plan_hz, send_hz=rates['send_hz'],
            horizon=cfg.horizon, frames=saved['robot_frames'], execute=args.execute,
            image_size=live['rgb_size'], rgb_frames=live['rgb_frames'],
            tactile_steps=live['tactile_steps'], state_steps=live['state_steps'], tactile_hz=cfg.tactile_hz,
            vision_hz=cfg.vision_hz, shear_shape=live['shear_shape'], n_obs_steps=1,
            contact_gating=getattr(cfg,'contact_gating',True), direct_gripper=getattr(cfg,'action_dim',6)==7))
        if saved['artifact_kind'] == 'synthetic_test' and not hello.get('simulation'):
            raise ValueError('Synthetic model cannot connect to a physical-device bridge')
        if bool(args.simulate) != bool(hello.get('simulation')):
            raise ValueError('Requested simulation mode differs from the connected bridge')
        log('SESSION_START', **metadata, simulation=hello['simulation'])
        print(f'{saved["model_type"]} | {cfg.control_hz:g} Hz action grid | {runtime.plan_hz:g} Hz planning | '
              f'{rates["send_hz"]:g} Hz TCP send | {cfg.vision_hz:g} Hz vision | logs={root}', flush=True)
        print('空载启动并保持触觉连接：I 初始化 / O 开爪 / C 夹持；A 授权 / N 单步 / R 连续；S 停止 / Q 退出。', flush=True)
        print('终端输入 i/c/arm/run/stop/quit 后回车；预览窗口可直接按键。--execute 才允许准备和执行。', flush=True)
        period = 1e9/cfg.control_hz
        next_grid = time.monotonic_ns(); started = time.monotonic(); next_status = 0.
        while not shutdown.is_set():
            if args.duration and time.monotonic()-started >= args.duration: break
            if process_commands(): break
            if deliver_prediction(): break
            now = time.monotonic_ns()
            if now >= next_grid:
                if now-next_grid > period:
                    log('GRID_SKIP', delay_ms=(now-next_grid)/1e6); next_grid = now
                grid = int(next_grid); next_grid += round(period)
                prediction_limit = False
                rpc_ms = append_ms = 0.; pages = payload_bytes = 0
                try:
                    while True:
                        phase_started = time.monotonic_ns()
                        meta, arrays = request(dict(op='observe', grid_ns=grid, after_ns=history.cursors))
                        rpc_ms += (time.monotonic_ns()-phase_started)/1e6
                        pages += 1; payload_bytes += sum(value.nbytes for value in arrays.values())
                        for command in meta.get('keys', []): commands.put(command)
                        if meta.get('error'): raise ValueError(meta['error'])
                        if meta['status']['mode'] == 'PREPARING':
                            history.reset(); break
                        phase_started = time.monotonic_ns()
                        history.append(meta, arrays)
                        append_ms += (time.monotonic_ns()-phase_started)/1e6
                        if not meta.get('more', False):
                            if process_commands(): break
                            if latest.get('mode') == 'PREPARING':
                                history.reset(); break
                            # A result may finish while the main thread receives
                            # native data. Acknowledge it before submit_lazy checks
                            # busy, so this current grid need not be lost.
                            if deliver_prediction():
                                prediction_limit = True; break
                            # Commands or the delivery response may finish a
                            # preparation and return to IDLE with a newer history
                            # boundary. Never stamp the preceding window with
                            # that new inference context, even after PREPARING.
                            if (latest.get('mode') == 'PREPARING' or
                                    latest.get('history_min_ns', 0) !=
                                    meta.get('status', {}).get('history_min_ns', 0)):
                                history.reset(); worker.invalidate_history(); break
                            if history.ready:
                                measured = dict(observation_rpc=rpc_ms, history_append=append_ms)
                                def build_batch():
                                    began = time.monotonic_ns()
                                    batch = history.batch()
                                    measured['batch_build'] = (time.monotonic_ns()-began)/1e6
                                    return batch
                                accepted = worker.submit_lazy(grid, build_batch)
                                if accepted:
                                    observation_timing[grid] = dict(timing_ms=measured,
                                                                   pages=pages, bytes=payload_bytes)
                                else:
                                    log('INFERENCE_BUSY', observation_ns=grid,
                                        observation_rpc_ms=rpc_ms, history_append_ms=append_ms,
                                        observation_pages=pages, observation_bytes=payload_bytes)
                            break
                except (ValueError, KeyError, TypeError) as exc:
                    history.reset(); worker.invalidate_history()
                    log('OBSERVATION_REJECTED', error=str(exc))
                    if latest.get('mode') != 'PREPARING' and (latest.get('ready') or latest.get('armed')
                            or latest.get('mode') in ('RUN', 'STEP')):
                        request(dict(op='stop', reason='Invalid observation: '+str(exc)))
                if shutdown.is_set() or prediction_limit: break
            if deliver_prediction(): break
            if time.monotonic() >= next_status:
                print(f'{latest.get("mode", "WAIT")} armed={latest.get("armed", False)} '
                    f'history_ready={history.ready} predictions={count} | {latest.get("reason", "")}', flush=True)
                next_status = time.monotonic()+2.
            shutdown.wait(.002)
    finally:
        try: request(dict(op='stop', reason='Future DP MLP client exiting'))
        except (OSError, EOFError, ValueError): pass
        sock.close(); worker.close()
        log('SESSION_END', predictions=count); stream.close()
    print(f'结束，预测 {count} 次。日志：{root}', flush=True)
    return count


def main(argv=None, *, runtime_loader=None, history_cls=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--socket', default='/tmp/ag95_future_dp_mlp.sock')
    parser.add_argument('--config', default='dp_deploy_config.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plan-hz', type=float, default=15.,
                        help='Replanning frequency; leaves the checkpoint action grid unchanged (default: 15)')
    parser.add_argument('--send-hz', type=float, default=15.,
                        help='TCP target send frequency (default: 15); rates above the action grid use interpolation')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--simulate', action='store_true')
    parser.add_argument('--demo-model', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--record-inputs', action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--duration', type=float, default=0.)
    parser.add_argument('--max-predictions', type=int, default=0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration < 0 or args.max_predictions < 0:
        parser.error('duration/max-predictions must be finite and nonnegative')
    if args.demo_model and not args.simulate: parser.error('--demo-model requires --simulate')
    if args.demo_model and args.checkpoint: parser.error('Choose --checkpoint or --demo-model')
    try: runtime, saved = (runtime_loader or load_runtime)(args)
    except (ValueError, RuntimeError) as exc: parser.error(str(exc))
    if args.check_only:
        print(json.dumps(dict(artifact_kind=saved['artifact_kind'],
            model_type=saved['model_type'], control_hz=runtime.config.control_hz,
            action_dim=getattr(runtime.config,'action_dim',6),
            vision_hz=runtime.config.vision_hz, tactile_hz=runtime.config.tactile_hz,
            horizon=runtime.config.horizon,
            **deployment_rates(runtime, args.send_hz)), sort_keys=True))
        runtime.close(); return
    if history_cls is None:
        deploy(args, runtime, saved)
    else:
        deploy(args, runtime, saved, history_cls=history_cls)


if __name__ == '__main__': main()
