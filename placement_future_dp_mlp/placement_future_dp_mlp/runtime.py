"""Independent sensory snapshots, future-plan clock and cancellable inference."""
import math
from numbers import Integral, Real
import queue
import threading
import time
import numpy as np
import torch
from placement_dp.live import MAX_AGE_NS
from placement_rdp.input_recording import InputRecorder
from placement_shear_rdp.control import ReleaseConfig,ReleaseController
from .geometry import apply_tcp_delta
from .streaming import SnapshotFeatureCache
from placement_multimodal_dp.runtime import ContactSSLWorker as _SharedWorker
from placement_multimodal_dp.planning import select_plan_index

RELEASE_RATE_UNITS_S = 200
RELEASE_START_STEP_UNITS = 10


class LiveFuturePolicy:
    """Plan fixed-anchor targets at plan_hz; update current scores at control_hz."""
    policy_type = 'future_dp_mlp'
    def __init__(self,policy,saved,device='cpu',seed=42,*,plan_hz=None):
        self.policy,self.saved,self.device=policy.eval(),saved,torch.device(device)
        self.config=policy.config
        self.action_dim=getattr(self.config,'action_dim',6)
        # Deployment may replan more often without changing the trained action
        # interval, model configuration, history lengths or checkpoint contents.
        rate=self.config.control_hz if plan_hz is None else plan_hz
        if isinstance(rate,bool) or not isinstance(rate,Real) or not math.isfinite(rate) or rate<=0:
            raise ValueError('plan_hz must be a positive finite real number')
        ratio=self.config.control_hz/rate
        if ratio<1 or not math.isclose(ratio,round(ratio),rel_tol=1e-9):
            raise ValueError('plan_hz must divide the trained control_hz with an integer ratio')
        if self.config.horizon<round(ratio):
            raise ValueError('plan_hz interval must fit within the trained action horizon')
        self.plan_hz=float(rate);self.cache=SnapshotFeatureCache(policy,self.device)
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.release_uses_feedback=self.action_dim==6 and self.policy_type=='future_dp_mlp'
        self.release=None
        if self.action_dim==6:
            release_config=dict(saved['deployment']['release'])
            if self.release_uses_feedback:
                release_config['opening_rate']=RELEASE_RATE_UNITS_S/1000
            self.release=ReleaseController(ReleaseConfig(**release_config))
        self.period_ns=1e9/self.config.control_hz;self.plan_period_ns=1e9/self.plan_hz
        self.lock=threading.Lock();self.requested_version=None
        self.version=self.last_stamp=self.plan_stamp=None
        self.history_key=None
        self.targets=self.target_ns=self.anchor=None
        self.commanded_opening=self.commanded_opening_ns=None;self.weights=None
        self.tactile_branch_active=None
    def cancel_pending(self,version):
        with self.lock:self.requested_version=version
    def _current(self,version):
        with self.lock:return self.requested_version is None or version==self.requested_version
    def reset(self,version,opening,command_ns):
        """Revoke the action/release context without discarding valid frame features."""
        self.version=version;self.last_stamp=self.plan_stamp=None
        self.targets=self.target_ns=self.anchor=None;self.weights=None
        self.tactile_branch_active=None
        self.commanded_opening,self.commanded_opening_ns=opening,command_ns
        if self.release is not None:
            self.release.reset(0. if opening is None else opening)
    def _sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    def _reset_observation_cache(self, history_key):
        self.cache.reset()
    @staticmethod
    def _stamps(values,count,stamp,name):
        values=np.asarray(values)
        if (values.dtype!=np.int64 or values.shape!=(count,) or not count
                or np.any(values<=0) or np.any(np.diff(values)<=0) or np.any(values>stamp)):
            raise ValueError(name+' must be positive increasing causal int64 timestamps')
        return values
    def _validate(self,stamp,batch):
        rgb,state,shear=(np.asarray(batch[key]) for key in ('rgb','state','shear'))
        if (rgb.ndim!=5 or rgb.shape[0]!=1 or rgb.shape[2]!=3 or state.ndim!=3
                or state.shape[0]!=1 or state.shape[2]!=7 or shear.ndim!=6
                or shear.shape[0]!=1 or shear.shape[2:4]!=(2,2)
                or any(not np.isfinite(a).all() for a in (rgb,state,shear))):
            raise ValueError('Invalid native RGB/shear/state histories')
        required={'rgb':self.saved['deployment']['rgb_frames'],
            'shear':self.saved['deployment']['tactile_steps'],'state':self.saved['deployment']['state_steps']}
        output=dict(batch)
        for key,stamp_key,source_key in [('rgb','rgb_ns',None),('shear','tactile_ns','tactile_source_ns'),
                                         ('state','state_ns','state_source_ns')]:
            values=np.asarray(batch[key]);stamps=self._stamps(batch[stamp_key],values.shape[1],stamp,stamp_key)
            if len(stamps)<required[key]:raise ValueError('Wait for trained '+key+' history length')
            if source_key:
                sources=np.asarray(batch[source_key])
                if (sources.dtype!=np.int64 or sources.shape!=(len(stamps),2) or np.any(sources<=0)
                        or np.any(sources>stamps[:,None]) or np.any(sources.max(-1)!=stamps)):
                    raise ValueError('Invalid causal '+source_key)
                output[source_key]=sources[-required[key]:].copy()
            output[key]=values[:,-required[key]:].copy();output[stamp_key]=stamps[-required[key]:].copy()
        pose=np.asarray(batch['base_pose'],np.float64)
        if pose.shape!=(6,) or not np.isfinite(pose).all():raise ValueError('Invalid measured TCP anchor')
        return output

    @staticmethod
    def _measured_opening(stamp,batch):
        units,source_ns=batch.get('actual_opening_units'),batch.get('actual_opening_ns')
        if (not isinstance(units,Integral) or isinstance(units,bool) or not 0<=units<=1000
                or not isinstance(source_ns,Integral) or isinstance(source_ns,bool) or source_ns<=0
                or not 0<=stamp-source_ns<=MAX_AGE_NS['gripper']):
            return None
        return int(units)

    @torch.inference_mode()
    def predict(self,stamp,batch,executing,version,commanded_opening=None,commanded_opening_ns=None,
                *,history_key=None):
        if not self._current(version):return None
        known=commanded_opening is not None and commanded_opening_ns is not None
        if known and (not math.isfinite(commanded_opening) or not 0<=commanded_opening<=1
                      or type(commanded_opening_ns) is not int or commanded_opening_ns<0):
            raise ValueError('Invalid confirmed gripper command baseline')
        if executing and not known:raise ValueError('Execution requires a confirmed gripper command baseline')
        # Execution tokens revoke plans, not observations. Only a genuine
        # history boundary/reset makes timestamp-keyed CNN features invalid.
        history_changed=history_key!=self.history_key
        if history_changed:
            self._reset_observation_cache(history_key);self.history_key=history_key
        if version!=self.version or history_changed:
            self.reset(version,commanded_opening,commanded_opening_ns)
        elif known and (self.commanded_opening_ns is None or commanded_opening_ns>self.commanded_opening_ns):
            self.commanded_opening,self.commanded_opening_ns=commanded_opening,commanded_opening_ns
            if not executing and self.release is not None:self.release.reset(commanded_opening)
        if self.last_stamp is not None and stamp<=self.last_stamp:return None
        total_started=time.monotonic_ns()
        batch=self._validate(stamp,batch);self._sync();started=time.monotonic_ns()
        obs,cache_metrics=self.cache.observations(stamp,batch)
        replanned=self.plan_stamp is None or stamp-self.plan_stamp>=self.plan_period_ns-1
        if replanned:
            result=self.policy.sample_actions(obs,generator=self.generator)
            normalized=result['action'][0].detach().cpu().numpy()
            if normalized.shape!=(self.config.horizon,self.action_dim) or not np.isfinite(normalized).all():
                raise ValueError('Policy must return a finite full future horizon')
            stats=self.saved['stats']['action']
            relative=normalized*np.asarray(stats['scale'])+np.asarray(stats['center'])
            anchor=np.asarray(batch['base_pose'],np.float64).copy()
            targets=np.stack([apply_tcp_delta(anchor,value) for value in relative[:,:6]])
            if self.action_dim==7:
                targets=np.c_[targets,np.clip(relative[:,6],0.,1.)]
            target_ns=np.array([int(stamp)+round((i+1)*self.period_ns) for i in range(self.config.horizon)],np.int64)
            if not self._current(version):return None
            self.anchor,self.targets,self.target_ns,self.plan_stamp=anchor,targets,target_ns,int(stamp)
            self.weights=result.get('gate_weights')
            active=result.get('tactile_branch_active')
            self.tactile_branch_active=None if active is None else bool(active.reshape(-1)[0])
        else:result=self.policy.predict_scores(obs)
        orientation=result['orientation_delta'].detach().cpu().numpy()
        if orientation.shape!=(1,3) or not np.isfinite(orientation).all():
            raise ValueError('Policy must return one finite current-TCP rotation vector')
        contact=float(result['contact_probability'].reshape(-1)[0])
        if not self._current(version):return None
        index=select_plan_index(self.target_ns,stamp)
        if self.release is None:
            actions=self.targets.copy()
            opening=float(actions[index,6])
            gripper_details=dict(gripper_control='policy_action')
        else:
            ready=float(result['ready_probability'].reshape(-1)[0])
            dt=1/self.config.control_hz if self.last_stamp is None else (stamp-self.last_stamp)/1e9
            release_supervised=self.saved.get('training_metadata',{}).get('release_supervised',True)
            enabled=bool(executing and release_supervised)
            phase=self.release.phase
            start_opening=None
            measured=None
            if self.release_uses_feedback:
                measured=self._measured_opening(stamp,batch)
                if phase=='HOLD':
                    # 保持夹持命令，直到分数达标且有当前开口可作为释放起点。
                    enabled=enabled and measured is not None
                    if measured is not None:
                        start_units=measured//RELEASE_START_STEP_UNITS*RELEASE_START_STEP_UNITS
                        start_opening=start_units/1000
            opening=self.release.update(ready,dt,enabled=enabled,start_opening=start_opening)
            actions=np.c_[self.targets,np.full(len(self.targets),opening)]
            gripper_details=dict(ready_probability=ready,release_phase=self.release.phase,
                                 release_supervised=release_supervised)
            if self.release_uses_feedback:
                gripper_details['actual_opening_units']=measured
                if phase=='HOLD' and self.release.phase!='HOLD':
                    gripper_details['release_start_opening_units']=round(opening*1000)
        self.last_stamp=int(stamp)
        self._sync();elapsed=(time.monotonic_ns()-started)/1e6
        details=dict(policy_type=self.policy_type,control_hz=self.config.control_hz,plan_hz=self.plan_hz,
            orientation_delta_rad=orientation[0].tolist(),
            vision_hz=self.config.vision_hz,contact_probability=contact,
            opening_command=opening,commanded_opening=self.commanded_opening,
            command_baseline_known=known,replanned=bool(replanned),plan_observation_ns=self.plan_stamp,
            plan_age_ms=(stamp-self.plan_stamp)/1e6,plan_target_ns=self.target_ns.tolist(),plan_index=index,
            anchor_pose=self.anchor.tolist(),rgb_source_ns=batch['rgb_ns'].tolist(),
            tactile_pair_ns=int(batch['tactile_ns'][-1]),tactile_source_ns=batch['tactile_source_ns'][-1].tolist(),
            tactile_history_frames=len(batch['tactile_ns']),state_event_ns=int(batch['state_ns'][-1]),
            state_source_ns=batch['state_source_ns'][-1].tolist(),executing=bool(executing),
            **gripper_details,**cache_metrics)
        if self.tactile_branch_active is not None:
            details['tactile_branch_active']=self.tactile_branch_active
        if self.weights is not None:
            weights=self.weights.detach().mean(dim=(0,1,2,4)).cpu().tolist()
            details.update(visual_weight=weights[0],tactile_weight=weights[1])
        details['timing_ms']=dict(runtime_validation=(started-total_started)/1e6,
            runtime_total=(time.monotonic_ns()-total_started)/1e6)
        return dict(actions=actions,target_ns=self.target_ns.copy(),inference_ms=elapsed,diagnostics=details)
    def close(self):self.cache.reset()


class ContactSSLWorker(_SharedWorker):
    """Shared cancellation/ownership contract with complete service timestamps."""
    def _loop(self):
        while not self.shutdown.is_set():
            try:stamp,batch,version,status,history_key=self.pending.get(timeout=.05)
            except queue.Empty:continue
            started=time.monotonic_ns()
            try:
                result=self.model.predict(stamp,batch,status.get('mode') in ('RUN','STEP'),version,
                    status.get('commanded_opening'),status.get('commanded_opening_ns'),
                    history_key=history_key)
                result=result or dict(discarded=True,reason='Inference control context changed')
                if self.recorder:
                    self.recorder.submit(stamp,batch)
                    result.setdefault('diagnostics',{})['input_recording']=self.recorder.status()
            except Exception as exc:
                result=dict(error=str(exc))
            result.update(observation_ns=stamp,context_version=version,
                bridge_context={key:status.get(key) for key in
                    ('generation','stop_epoch','history_min_ns')})
            finished=time.monotonic_ns()
            result['worker_finished_ns']=finished
            result.setdefault('diagnostics',{}).setdefault('timing_ms',{})['worker_service']=(finished-started)/1e6
            try:self.results.put_nowait(result)
            except queue.Full:pass
