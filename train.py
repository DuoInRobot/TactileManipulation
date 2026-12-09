"""Offline future-DP training with all five losses; never connects devices.

Reads reviewed recordings, prepares a distinct cache, and writes model bundles.
The test split is never used for model selection. Native histories use batch1.
"""
import argparse
import copy
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
import uuid

import numpy as np
import torch

from .checkpoint import build_bundle, validate_bundle
from .config import FutureDPConfig
from .data import FutureDPDataset, DataConfig, collate_single, inspect_source, prepare_dataset, verify_prepared
from .model import FutureDiffusionPolicy
from .training import configure_stage, stage_loss
from .lerobot_data import (DEFAULT_CACHE, DEFAULT_SOURCE, inspect_lerobot, lerobot_tactile_limit,
                           prepare_lerobot, verify_placement_cache)
from event_future_dp.lerobot_data import parse_episodes, selected_episodes

DEFAULT_STAGES = [dict(name='perception', steps=3000, lr=1e-4),
                  dict(name='action', steps=10000, lr=1e-4),
                  dict(name='joint', steps=2000, lr=1e-5)]
TWO_STAGE_DEFAULTS = [dict(name='perception', steps=3000, lr=1e-4),
                      dict(name='joint', steps=10000, lr=1e-4)]
CHECKPOINT_KIND = 'future_dp_mlp_training_v1'
OBJECTIVES = dict(diffusion='action_count', contact='contact_count', ready='ready_count',
                  orientation='orientation_count', alignment='alignment_count')


def normalize_config(values):
    config = dict(source='recordings', cache='datasets/future_dp_mlp_61_alignment_v1',
        output='outputs/future_dp_mlp_61_alignment_v1', model_config='placement_future_dp_mlp/config.json',
        stages=copy.deepcopy(DEFAULT_STAGES), device='auto', seed=42, validate_every=250,
        save_every=1000, max_validation_batches=64,
        visual_weights='~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth', data={},
        source_format='recordings', episodes=None)
    if values.get('source_format')=='lerobot':
        config.update(source=DEFAULT_SOURCE, cache=DEFAULT_CACHE, output='outputs/future_dp_mlp_placement_lerobot_v1')
    config.update(copy.deepcopy(values))
    if config['source_format'] not in ('recordings','lerobot'):
        raise ValueError('source_format must be recordings or lerobot')
    if config['episodes'] is not None:
        if config['source_format']!='lerobot':
            raise ValueError('--episodes requires --source-format lerobot')
        config['episodes'] = selected_episodes(config['episodes'])
    if config['device'] not in ('auto','cpu','cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    for name in ('validate_every','save_every','max_validation_batches'):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(name+' must be a positive integer')
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    stages = config['stages']
    if (not isinstance(stages,list) or not stages or any(not isinstance(s,dict) for s in stages)
            or [s.get('name') for s in stages] not in
                (['perception','action','joint'], ['perception','joint'], ['joint'])):
        raise ValueError('stages must be perception/action/joint, perception/joint or joint only')
    for stage in stages:
        if type(stage.get('steps')) is not int or stage['steps'] <= 0:
            raise ValueError('stage steps must be positive integers; there is no step cap')
        rate = stage.get('lr')
        if isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('stage lr must be finite and positive')
    DataConfig(**config['data'])
    return config


def _input_configs(config):
    model = FutureDPConfig(**json.loads(Path(config['model_config']).expanduser().read_text()))
    if model.predicts_gripper and config['source_format']!='lerobot':
        raise ValueError('7D 动作训练需要包含已确认夹爪目标的 LeRobot 数据')
    values = dict(horizon=model.horizon,action_hz=model.control_hz,
                  vision_hz=model.vision_hz,seed=config['seed']) | config['data']
    if config['source_format']=='lerobot':
        if values.get('trial_ids') is not None:
            raise ValueError('LeRobot 使用 --episodes 选择示范')
        tactile_limit = lerobot_tactile_limit(config['source'])
        if values.get('tactile_hz') is None:
            values['tactile_hz'] = min(tactile_limit,model.tactile_hz)
    data = DataConfig(**values)
    if data.horizon!=model.horizon or data.action_hz!=model.control_hz or data.vision_hz!=model.vision_hz:
        raise ValueError('Data horizon/action/vision rates must match the model')
    if config['source_format']=='lerobot':
        if data.tactile_hz>tactile_limit:
            raise ValueError(f'此 LeRobot 数据源的触觉采集配置为 {tactile_limit} Hz')
        model = replace(model,tactile_hz=data.tactile_hz)
    return model,data


def _eligible(dataset, stage):
    result = dataset.stage_indices[stage]
    if not result:
        raise ValueError('No eligible data for stage '+stage)
    return result


def sample_index(dataset, stage, generator):
    """Reserve sparse outcome/alignment windows; remaining draws cover trajectories."""
    candidates = _eligible(dataset, stage)
    eligible = set(candidates)
    aligned = [i for i in dataset.alignment_window_indices if i in eligible]
    outcomes = [[i for i in values if i in eligible] for values in dataset.outcome_groups.values()]
    outcomes = [group for group in outcomes if group]
    draw = torch.rand((),generator=generator).item()
    if stage in ('action','joint') and aligned and draw < (.5 if stage=='action' else .25):
        candidates = aligned
    elif stage!='action' and outcomes and draw < .5:
        candidates = outcomes[int(torch.randint(len(outcomes),(),generator=generator))]
    return int(candidates[int(torch.randint(len(candidates),(),generator=generator))])


def validation_indices(dataset, stage, maximum, generator):
    eligible = set(_eligible(dataset,stage)); selected = []
    def take(values, number):
        pool = sorted(set(values)&eligible-set(selected))
        if not pool or number<=0:
            return
        order = torch.randperm(len(pool),generator=generator).tolist()
        selected.extend(pool[i] for i in order[:min(number,maximum-len(selected))])
    if stage!='action':
        take(dataset.outcome_window_indices,max(1,maximum//2))
    if stage in ('action','joint'):
        take(dataset.alignment_window_indices,max(1,maximum//4))
    if stage=='perception':
        take(dataset.orientation_window_indices,max(1,maximum//4))
    take(_eligible(dataset,stage),maximum-len(selected))
    return selected


def _batch(dataset, index, device):
    return {key:value.to(device) for key,value in collate_single([dataset[index]]).items()}


def _metrics(losses):
    return {name:float(losses[name].detach()) for name in ('loss',*OBJECTIVES)} | {
        name:int(losses[name]) for name in OBJECTIVES.values()}


def evaluate(model, dataset, stage, device, maximum=64, seed=42):
    selected = validation_indices(dataset,stage,maximum,torch.Generator().manual_seed(seed))
    totals = {name:0. for name in OBJECTIVES}; counts = {name:0 for name in OBJECTIVES.values()}
    noise = torch.Generator(device=device).manual_seed(seed)
    was_training = model.training
    devices = [torch.cuda.current_device()] if device.type=='cuda' else []
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(seed)
            for i in selected:
                losses = _metrics(stage_loss(model,_batch(dataset,i,device),stage,generator=noise))
                for name,count in OBJECTIVES.items():
                    totals[name] += losses[name]*losses[count]; counts[count] += losses[count]
        result = {name:totals[name]/max(1,counts[count]) for name,count in OBJECTIVES.items()}
        weights = dict(diffusion=1., contact=model.config.contact_weight, ready=model.config.ready_weight,
                       orientation=model.config.orientation_weight, alignment=model.config.alignment_weight)
        result['loss'] = sum(result[name]*weight for name,weight in weights.items())
        if not any(counts.values()) or not all(math.isfinite(v) for v in result.values()):
            raise ValueError('Validation has no finite supervised loss')
        return result | counts | dict(windows=len(selected))
    finally:
        configure_stage(model,stage) if was_training else model.eval()


def _atomic_save(value, path):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value,temporary); temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _cpu(value):
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,list): return [_cpu(v) for v in value]
    if isinstance(value,tuple): return tuple(_cpu(v) for v in value)
    return value


def _rng(sampling, noise):
    return dict(python=random.getstate(),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        sampling=sampling.get_state(),noise=noise.get_state())


def _restore(state, sampling, noise):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    sampling.set_state(state['sampling']); noise.set_state(state['noise'])


def restore_best_artifacts(output, best, identity, cache_fingerprint, *, allow_synthetic=False):
    """Restore aliases from immutable versions selected by this resume state.

    A best alias may have been overwritten by updates after the last resumable
    checkpoint. Never let abandoned later selections masquerade as its best.
    """
    restored = {}
    for stage, selection in best.items():
        if stage not in ('perception','action','joint'):
            raise ValueError('Unsupported best-validation stage in resume state')
        paths = []
        for key in ('checkpoint_file','bundle_file'):
            name = selection.get(key)
            if (not isinstance(name,str) or Path(name).name!=name
                    or not name.startswith('best_'+stage+'_step') or not name.endswith('.pt')):
                raise ValueError('Resume best selection lacks a safe immutable artifact reference')
            paths.append(output/name)
        state = torch.load(paths[0],map_location='cpu',weights_only=True)
        bundle = validate_bundle(torch.load(paths[1],map_location='cpu',weights_only=True),
                                 allow_synthetic=allow_synthetic)
        if (state.get('checkpoint_kind')!=CHECKPOINT_KIND or state.get('identity')!=identity
                or state.get('cache_fingerprint')!=cache_fingerprint
                or state.get('global_step')!=selection['global_step']
                or bundle['training_metadata']['steps']!=selection['global_step']
                or bundle['training_metadata'].get('selected_stage')!=stage
                or bundle['training_metadata'].get('cache_fingerprint')!=cache_fingerprint
                or set(state['model'])!=set(bundle['model'])
                or any(not torch.equal(value,bundle['model'][name]) for name,value in state['model'].items())):
            raise ValueError('Immutable best artifact does not match resume selection')
        restored[stage] = state, bundle
    # Validate every reference before mutating any alias.
    for stage,(state,bundle) in restored.items():
        _atomic_save(state,output/f'best_{stage}.pt')
        _atomic_save(bundle,output/f'best_{stage}_bundle.pt')
    for stage in ('perception','action','joint'):
        if stage not in best:
            (output/f'best_{stage}.pt').unlink(missing_ok=True)
            (output/f'best_{stage}_bundle.pt').unlink(missing_ok=True)


def run_training(values, *, prepare_only=False, resume=None, allow_synthetic=False):
    """Prepare and train offline. Synthetic mode is an explicit unit-test hook."""
    config = normalize_config(values)
    output = Path(config['output']).expanduser().resolve()
    cache = Path(config['cache']).expanduser().resolve()
    if prepare_only and resume is not None:
        raise ValueError('--prepare-only and --resume are mutually exclusive')
    if not prepare_only and resume is None and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Output is not empty; choose a new --output or use --resume: '+str(output))
    if resume is not None and (output/'final_bundle.pt').exists():
        raise FileExistsError('Training is already complete; choose a new output for another experiment')
    model_config,data_config = _input_configs(config)
    device_name = config['device']
    if device_name=='auto': device_name='cuda' if torch.cuda.is_available() else 'cpu'
    if not prepare_only and device_name=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in the selected Python environment')
    weights = Path(config['visual_weights']).expanduser().resolve() if config['visual_weights'] else None
    if not prepare_only and resume is None and not allow_synthetic and (weights is None or not weights.is_file()):
        raise FileNotFoundError('Fresh training requires explicit existing local ResNet18 visual_weights')
    if resume is not None and not cache.is_dir():
        raise ValueError('Resume requires the original prepared cache')
    source = config['source']
    if config['source_format']=='lerobot':
        episodes = config['episodes']
        manifest = (verify_placement_cache(cache,source,data_config,episodes,action_dim=model_config.action_dim)
                    if cache.exists() else prepare_lerobot(source,cache,data_config,episodes,
                        allow_synthetic=allow_synthetic,action_dim=model_config.action_dim))
    else:
        manifest = (verify_prepared(cache,source,data_config) if cache.exists() else
                    prepare_dataset(source,cache,data_config,allow_synthetic=allow_synthetic))
    synthetic = any(e.get('synthetic',False) for e in manifest['episodes'])
    if synthetic and not allow_synthetic:
        raise ValueError('Synthetic data cannot enter a real training run')
    if prepare_only:
        print(f'Prepared cache: {cache}',flush=True)
        return dict(prepared=True,cache=str(cache),manifest=manifest)
    device = torch.device(device_name)
    model_identity = asdict(model_config)
    if model_config.tactile_activation_threshold is None:
        del model_identity['tactile_activation_threshold']
    if not model_config.predicts_gripper:
        del model_identity['action_dim']  # 保持旧 6D 训练断点的身份校验。
    if model_config.contact_gating:
        # 历史训练断点省略此字段，默认门控开启。
        del model_identity['contact_gating']
    identity = dict(model=model_identity,data=asdict(data_config),stages=config['stages'],
        source=str(Path(config['source']).expanduser().resolve()),cache=str(cache),seed=config['seed'],
        validate_every=config['validate_every'],save_every=config['save_every'],
        max_validation_batches=config['max_validation_batches'],device=device_name,
        sampling='alignment_outcome_reserved_v1',synthetic=synthetic)
    fingerprint = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    saved = None
    if resume is not None:
        resume = Path(resume).expanduser().resolve()
        if resume.parent!=output:
            raise ValueError('Resume must use the original checkpoint output directory')
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        if (saved.get('checkpoint_kind')!=CHECKPOINT_KIND or saved.get('identity')!=identity
                or saved.get('cache_fingerprint')!=fingerprint):
            raise ValueError('Resume model/data/schedule/validation identity differs')
        restore_best_artifacts(output,saved['best_validation'],identity,fingerprint,allow_synthetic=allow_synthetic)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    with ExitStack() as stack:
        train, val = FutureDPDataset(cache,'train'), FutureDPDataset(cache,'validation')
        stack.callback(train.close); stack.callback(val.close)
        for stage in config['stages']:
            _eligible(train,stage['name']); _eligible(val,stage['name'])
        if model_config.alignment_weight>0:
            for name,dataset in [('train',train),('validation',val)]:
                if not dataset.alignment_window_indices:
                    raise ValueError(name+' split has zero alignment windows; do not silently disable goal training')
        model = FutureDiffusionPolicy(model_config,visual_weights=None if saved or allow_synthetic else weights).to(device)
        if saved: model.load_state_dict(saved['model'],strict=True)
        sampling = torch.Generator().manual_seed(config['seed']+1)
        noise = torch.Generator(device=device).manual_seed(config['seed']+2)
        if saved: _restore(saved['rng'],sampling,noise)
        output.mkdir(parents=True,exist_ok=True)
        (output/'training_config.json').write_text(json.dumps(config|dict(effective_model_config=asdict(model_config),
            effective_data_config=asdict(data_config),identity=identity,cache_fingerprint=fingerprint),indent=2))
        log_path = output/'metrics.jsonl'
        def log(row):
            with log_path.open('a') as stream: stream.write(json.dumps(row,allow_nan=False)+'\n')
        global_step = saved['global_step'] if saved else 0
        start_stage = saved['stage_index'] if saved else 0
        best = saved['best_validation'] if saved else {}
        splits = {name:[e['id'] for e in manifest['episodes'] if e['split']==name]
                  for name in ('train','validation','test')}
        def bundle(**extra):
            metadata = dict(steps=global_step,stages=config['stages'],splits=splits,source=identity['source'],
                            cache_fingerprint=fingerprint,best_validation=copy.deepcopy(best),
                            release_supervised=manifest.get('release_supervised',True),
                            normalization={key:train.stats[key] for key in
                                ('source_split','action_target_count','action_targets')},**extra)
            if 'release_label_policy' in manifest:
                metadata['release_label_policy'] = manifest['release_label_policy']
            return build_bundle(model,train.stats,train.deployment,train.robot_frames,metadata,
                artifact_kind='synthetic_test' if synthetic else 'trained_policy')
        for stage_index,stage in enumerate(config['stages']):
            if stage_index<start_stage: continue
            name = stage['name']; start = saved['stage_step'] if saved and stage_index==start_stage else 0
            parameters = configure_stage(model,name)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=stage['lr'])
            if saved and stage_index==start_stage: optimizer.load_state_dict(saved['optimizer'])
            print(f"Stage {name}: {start}/{stage['steps']} steps; device={device}",flush=True)
            log(dict(event='stage_start',global_step=global_step,**parameters))
            def checkpoint(step):
                return dict(checkpoint_kind=CHECKPOINT_KIND,model=_cpu(model.state_dict()),
                    optimizer=_cpu(optimizer.state_dict()),identity=identity,cache_fingerprint=fingerprint,
                    rng=_rng(sampling,noise),stage_index=stage_index,stage_step=step,global_step=global_step,
                    best_validation=copy.deepcopy(best))
            for step in range(start+1,stage['steps']+1):
                started=time.perf_counter(); optimizer.zero_grad(set_to_none=True)
                losses=stage_loss(model,_batch(train,sample_index(train,name,sampling),device),name,generator=noise)
                if not bool(torch.isfinite(losses['loss'])): raise FloatingPointError('Nonfinite training loss')
                losses['loss'].backward()
                finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if finite and not bool(torch.stack(finite).all()):
                    raise FloatingPointError('Nonfinite training gradient')
                optimizer.step(); global_step+=1
                event=dict(event='train',stage=name,stage_step=step,global_step=global_step,
                           elapsed_s=time.perf_counter()-started,**_metrics(losses)); log(event)
                end=step==stage['steps']
                if global_step%config['validate_every']==0 or end:
                    result=evaluate(model,val,name,device,config['max_validation_batches'],config['seed']+999)
                    log(dict(event='validation',stage=name,global_step=global_step,stage_step=step,**result))
                    if name not in best or result['loss']<best[name]['loss']:
                        version=f'best_{name}_step{global_step}_{uuid.uuid4().hex[:12]}'
                        best[name]=result|dict(global_step=global_step,checkpoint_file=version+'.pt',
                                               bundle_file=version+'_bundle.pt')
                        state=checkpoint(step); selected=bundle(selected_stage=name,validation=result)
                        _atomic_save(state,output/(version+'.pt'))
                        _atomic_save(selected,output/(version+'_bundle.pt'))
                        _atomic_save(state,output/f'best_{name}.pt')
                        _atomic_save(selected,output/f'best_{name}_bundle.pt')
                    print(f"{name} {step}/{stage['steps']} loss={event['loss']:.5f} val={result['loss']:.5f} "
                          f"ori_n={result['orientation_count']} align_n={result['alignment_count']}",flush=True)
                elif step==1 or global_step%25==0:
                    print(f"{name} {step}/{stage['steps']} loss={event['loss']:.5f}",flush=True)
                if global_step%config['save_every']==0 or end:
                    _atomic_save(checkpoint(step),output/'last.pt')
                    if end: _atomic_save(checkpoint(step),output/f'stage{stage_index+1}_{name}.pt')
            saved=None
        _atomic_save(bundle(),output/'final_bundle.pt')
        print(f'Completed {global_step} updates; bundle: {output / "final_bundle.pt"}',flush=True)
        return dict(global_step=global_step,output=str(output),bundle=str(output/'final_bundle.pt'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',help='训练配置 JSON')
    for name in ('source','cache','output','model-config','visual-weights'):
        parser.add_argument('--'+name)
    parser.add_argument('--source-format',choices=('recordings','lerobot'))
    parser.add_argument('--episodes',type=parse_episodes,help='LeRobot episode 编号或范围，例如 0-4,7')
    parser.add_argument('--device',choices=('auto','cuda','cpu'))
    parser.add_argument('--trials-file',type=Path,help='JSON list of explicit recording directory names to use')
    schedule=parser.add_mutually_exclusive_group()
    schedule.add_argument('--stage-steps',nargs=3,type=int,metavar=('PERCEPTION','ACTION','JOINT'))
    schedule.add_argument('--two-stage-steps',nargs=2,type=int,metavar=('PERCEPTION','JOINT'),
                          help='Perception pretraining then full-network joint training; no frozen-encoder action stage')
    schedule.add_argument('--steps',type=int,help='Use joint-only training for this many updates')
    parser.add_argument('--validate-every',type=int); parser.add_argument('--save-every',type=int)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--inspect-only',action='store_true',help='Read-only source/schema audit; no cache or optimizer')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args(argv)
    config_path = args.config or ('placement_future_dp_mlp/train_config.json' if args.source_format!='lerobot' else None)
    config = json.loads(Path(config_path).expanduser().read_text()) if config_path else {}
    for name in ('source','cache','output','model_config','visual_weights','device','validate_every','save_every',
                 'source_format','episodes'):
        value=getattr(args,name)
        if value is not None: config[name]=value
    if args.trials_file is not None:
        config['data']=config.get('data',{})|dict(trial_ids=json.loads(args.trials_file.read_text()))
    if args.stage_steps:
        config['stages']=[dict(name=s['name'],steps=n,lr=s['lr']) for s,n in zip(DEFAULT_STAGES,args.stage_steps)]
    if args.two_stage_steps:
        config['stages']=[dict(name=s['name'],steps=n,lr=s['lr']) for s,n in zip(TWO_STAGE_DEFAULTS,args.two_stage_steps)]
    if args.steps is not None: config['stages']=[dict(name='joint',steps=args.steps,lr=1e-4)]
    if args.inspect_only:
        if args.prepare_only or args.resume: parser.error('--inspect-only cannot prepare or resume')
        checked=normalize_config(config)
        model,data=_input_configs(checked)
        if checked['source_format']=='lerobot':
            manifest=inspect_lerobot(checked['source'],data,checked['episodes'],action_dim=model.action_dim)
        else:
            manifest=inspect_source(checked['source'],data)
        result=dict(trials=len(manifest['episodes']),outcomes={str(label):sum(e['outcome']==label for e in manifest['episodes'])
            for label in (-1,0,1)},splits={name:sum(e['split']==name for e in manifest['episodes'])
            for name in ('train','validation','test')},data_config=asdict(data))
        print(json.dumps(result,ensure_ascii=False,indent=2)); return result
    return run_training(config,prepare_only=args.prepare_only,resume=args.resume)


if __name__=='__main__': main()
