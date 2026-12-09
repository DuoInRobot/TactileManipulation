"""Future-DP identity and preview adapter for the existing native-plan bridge.

No model imports, torch, tactile SDK initialization or motion at import time.
The common bridge remains responsible for physical-device ownership, clocks,
command acknowledgements, cancellation, freshness and trajectory interpolation.
"""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import signal

from capture_demo import load_config
from placement_dp.control import default_settings,validate_settings
from placement_multimodal_dp.bridge import SSLBridgeServer
from placement_contact_ssl_orientation.preview import render_orientation_preview


class FutureDPBridgeServer(SSLBridgeServer):
    preview_title='Future DP + Orientation / Release MLP'
    show_gate_weights = True
    direct_gripper = False

    def _hello(self,meta):
        if meta.get('architecture')!='future_dp_mlp':
            raise ValueError('Expected architecture=future_dp_mlp')
        show_gate_weights = meta.get('contact_gating', True)
        direct_gripper = meta.get('direct_gripper', False)
        if type(show_gate_weights) is not bool or type(direct_gripper) is not bool:
            raise ValueError('contact_gating and direct_gripper must be bool')
        response,arrays=super()._hello(dict(meta,architecture='multimodal_dp'))
        self.show_gate_weights = show_gate_weights
        self.direct_gripper = direct_gripper
        response['architecture']='future_dp_mlp'
        return response,arrays

    def decorate_preview(self,canvas,status,now_ns):
        with self.controller.lock:
            metadata=copy.deepcopy(self.prediction_metadata)
            snapshot={}
            fields=dict(robot=('valid','pose'),gripper=(
                'valid','position','initialization','force_setpoint_pct'))
            for name,packet in self.controller.snapshot.items():
                data=packet.get('data',{})
                snapshot[name]=dict(ts_ns=packet.get('ts_ns'),data={
                    key:copy.deepcopy(data[key]) for key in fields.get(name,()) if key in data})
            inference_ms=self.inference_ms
        return render_orientation_preview(canvas,status,now_ns,self.policy_signals,
            metadata=metadata,snapshot=snapshot,simulation=self.simulation,inference_ms=inference_ms,
            show_gate_weights=self.show_gate_weights,direct_gripper=self.direct_gripper)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket',default='/tmp/ag95_future_dp_mlp.sock')
    parser.add_argument('--config',default='dp_deploy_config.json')
    parser.add_argument('--capture-config',default='capture_demo_config.json')
    parser.add_argument('--allow-motion',action='store_true')
    parser.add_argument('--simulate',action='store_true')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--log')
    args=parser.parse_args(argv)
    settings=default_settings()
    settings.update(json.loads(Path(args.config).read_text()))
    settings['send_hz']=15 # The verified handshake sets the actual send rate.
    validate_settings(settings)
    server=FutureDPBridgeServer(args.socket,settings,load_config(args.capture_config),
        args.allow_motion,args.simulate,args.log)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:server.shutdown.set())
    with open('/tmp/ag95_dp_hardware.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another DP bridge is already running')
        server.run(args.headless)


if __name__=='__main__':main()
