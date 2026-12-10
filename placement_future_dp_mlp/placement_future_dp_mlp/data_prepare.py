"""Read-only recording validation and native-resolution mmap cache preparation."""
from dataclasses import asdict, dataclass, field
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from placement_shear_rdp.contact_labels import (
    AnnotationSession, TrialTimeline, _sha256, discover_trials)
from placement_shear_rdp.release_labels import ReleaseOutcomeSession
from placement_dp.preprocess import letterbox
from .geometry import ACTION_CONVENTION


@dataclass
class DataConfig:
    rgb_size: int = 128
    rgb_frames: int = 4
    tactile_steps: int = 32
    state_steps: int = 4
    horizon: int = 16
    action_hz: float = 15.
    vision_hz: float = 5.
    max_age_s: float = .25
    seed: int = 42
    table_normal_world: list = field(default_factory=lambda: [0., 0., 1.])
    trial_ids: list | None = None
    tactile_hz: float | None = None  # None 保持旧缓存的原生不限速行为。

    def __post_init__(self):
        if self.trial_ids is not None:
            if (not isinstance(self.trial_ids,list) or not self.trial_ids or
                    any(not isinstance(name,str) or not name or name in ('.','..') or
                        '/' in name or '\\' in name for name in self.trial_ids) or
                    len(set(self.trial_ids))!=len(self.trial_ids)):
                raise ValueError('trial_ids must be a nonempty list of unique directory basenames')
        normal = np.asarray(self.table_normal_world, dtype=np.float64)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
            raise ValueError('table_normal_world must be a finite nonzero three-vector')
        self.table_normal_world = (normal / np.linalg.norm(normal)).tolist()
        for name in ('rgb_size','rgb_frames','tactile_steps','state_steps','horizon'):
            value = getattr(self,name)
            if type(value) is not int or value < 1:
                raise ValueError(name+' must be a positive integer')
        if type(self.seed) is not int:
            raise ValueError('seed must be an integer')
        for name in ('action_hz','vision_hz','max_age_s'):
            value = getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(name+' must be positive and finite')
        if self.tactile_hz is not None and (isinstance(self.tactile_hz,bool)
                or not math.isfinite(self.tactile_hz) or self.tactile_hz<=0):
            raise ValueError('tactile_hz must be positive and finite')


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')


def _rows(path):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        return [row for row in csv.DictReader(stream) if row.get('valid','1')=='1']


def _stamps(rows,name):
    stamps = np.array([int(row['host_monotonic_ns']) for row in rows],np.int64)
    if not len(stamps) or np.any(stamps<=0) or np.any(np.diff(stamps)<=0):
        raise ValueError(name+': timestamps must be positive, unique and increasing')
    return stamps


def _source_files(path,tactile_rows):
    """Hashes for sidecars/CSV/video; file-stat provenance for large raw packets."""
    names = {p.name for p in path.glob('*.csv')}
    names.update(('metadata.json','contact_labels.json','release_labels.json','camera.mp4'))
    if (path/'outcome.json').exists():
        names.add('outcome.json')
    files = {}
    for name in sorted(names):
        source = path/name
        stat = source.stat()
        files[name] = dict(size=stat.st_size,sha256=_sha256(source))
    for row in tactile_rows:
        raw = (path/row['path']).resolve()
        if not raw.is_relative_to(path) or not raw.is_file():
            raise ValueError(f'{path.name}: missing/unsafe tactile packet {row["path"]}')
        stat = raw.stat()
        files[row['path']] = dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)
    return files


def stratified_split(episodes,seed=42):
    """Whole-episode seeded split: 35 episodes become 25 / 5 / 5."""
    if not episodes:
        raise ValueError('No episodes to split')
    rng = np.random.default_rng(seed)
    total = len(episodes)
    evaluation_count = max(1,round(total/7)) if total>=3 else 0
    capacities = dict(train=total-2*evaluation_count,validation=evaluation_count,test=evaluation_count)
    groups = {}
    for episode in episodes:
        groups.setdefault(episode['outcome'],[]).append(episode['id'])
    for group in groups.values():
        rng.shuffle(group)
    result = {}
    # Allocate each held-out set proportionally from remaining class counts.
    # With 27/8 trials, both held-out sets contain four successes and one failure.
    for split in ('validation','test'):
        count = capacities[split]
        remaining = sum(map(len,groups.values()))
        quotas = {label: count*len(items)/remaining if remaining else 0 for label,items in groups.items()}
        allocation = {label:min(len(groups[label]),int(quota)) for label,quota in quotas.items()}
        while sum(allocation.values())<count:
            eligible = [label for label in groups if allocation[label]<len(groups[label])]
            label = max(eligible,key=lambda key:(quotas[key]-allocation[key],len(groups[key]),key))
            allocation[label]+=1
        for label,number in allocation.items():
            for _ in range(number):
                result[groups[label].pop()]=split
    for items in groups.values():
        for trial_id in items:
            result[trial_id]='train'
    return result


def _fingerprint(value):
    encoded = json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def selected_trials(source,config):
    """An explicit immutable allowlist permits unrelated ongoing acquisitions."""
    paths=discover_trials(source)
    if config.trial_ids is None:
        return paths
    found={path.name:path for path in paths}
    missing=set(config.trial_ids)-set(found)
    if missing:
        raise ValueError('Missing selected recording trials: '+', '.join(sorted(missing)))
    return [found[name] for name in sorted(config.trial_ids)]


def inspect_source(source,config=None,*,allow_synthetic=False):
    """Strictly index all reviewed trials without preparing caches or opening devices."""
    config = config or DataConfig()
    source = Path(source).expanduser().resolve()
    paths = selected_trials(source,config)
    if not paths:
        raise ValueError('No annotated recordings found in '+str(source))
    episodes, frames_reference, procedure_reference, shear_shape = [],None,None,None
    for path in paths:
        timeline = TrialTimeline.load(path)
        contact = AnnotationSession(timeline)
        release = ReleaseOutcomeSession(timeline)
        if contact.status!='COMPLETE' or release.status!='COMPLETE' or not release.reviewed:
            raise ValueError(path.name+': COMPLETE contact and release reviews are required')
        metadata = _json(path/'metadata.json')
        if metadata.get('simulation',False) and not allow_synthetic:
            raise ValueError(path.name+': synthetic/simulation recordings require explicit allow_synthetic')
        if metadata.get('pose_units')!={'position':'m','orientation':'rad'}:
            raise ValueError(path.name+': expected actual TCP pose units m/rad')
        frames = metadata.get('device_info',{}).get('robot',{}).get('frames')
        if not isinstance(frames,dict) or not all(key in frames for key in ('tool_frame','work_frame')):
            raise ValueError(path.name+': robot reference frames missing')
        if frames_reference is None:
            frames_reference = frames
        if frames!=frames_reference:
            raise ValueError(path.name+': robot reference frames differ across trials')
        procedure = release._release_procedure
        if not procedure or not all(key in procedure for key in ('progressive_step','progressive_interval_s')):
            raise ValueError(path.name+': recorded fixed progressive release procedure missing')
        if procedure_reference is None:
            procedure_reference = procedure
        if procedure!=procedure_reference:
            raise ValueError(path.name+': fixed progressive release procedure differs across trials')
        tactile = _rows(path/'tactile_timestamps.csv')
        source_files = _source_files(path,tactile)  # Validate paths before any NPZ read.
        for name in ('sensor1','sensor2'):
            subset = [row for row in tactile if row['sensor']==name]
            _stamps(subset,path.name+'/'+name)
            if not subset:
                raise ValueError(path.name+': both tactile sensors are required')
            with np.load(path/subset[0]['path'],allow_pickle=False) as packet:
                if (np.shape(packet['host_monotonic_ns'])!=()
                        or int(packet['host_monotonic_ns'])!=int(subset[0]['host_monotonic_ns'])):
                    raise ValueError(path.name+': tactile packet timestamp differs from CSV')
                shear = packet['shear']
                if shear.ndim!=3 or shear.shape[-1]!=2 or not np.isfinite(shear).all():
                    raise ValueError(path.name+': malformed native signed shear')
                shape = list(shear.shape[:2])
            if shear_shape is None:
                shear_shape = shape
            if shape!=shear_shape:
                raise ValueError(path.name+': native shear dimensions differ across sensors/trials')
        for name in ('robot_pose.csv','gripper_state.csv'):
            _stamps(_rows(path/name),path.name+'/'+name)
        episodes.append(dict(id=path.name,path=str(path),outcome=release.label,
            start_ns=timeline.start_ns,stop_ns=timeline.stop_ns,release_ns=timeline.release_ns,
            ready_start_ns=release.frames[0].host_monotonic_ns,source_files=source_files,
            camera_frames=len(timeline.frames),tactile_packets=len(tactile),
            synthetic=bool(metadata.get('simulation',False))))
    split = stratified_split(episodes,config.seed)
    for episode in episodes:
        episode['split']=split[episode['id']]
    result = dict(schema_version=2,cache_kind='future_dp_mlp_alignment_cache_v1',
                  action_convention=ACTION_CONVENTION,source=str(source),
                  data_config=asdict(config),episodes=episodes,
                  robot_frames=frames_reference,shear_shape=shear_shape,release_procedure=procedure_reference)
    result['source_fingerprint']=_fingerprint(result)
    return result


def local_actions(current,following):
    """Local translation and SO(3) increments; never subtract Euler coordinates."""
    from .geometry import tcp_delta_between
    current,following = np.asarray(current),np.asarray(following)
    if current.shape!=following.shape or current.ndim!=2 or current.shape[1]!=6:
        raise ValueError('TCP target arrays must have matching [N,6] shape')
    return np.stack([tcp_delta_between(a,b) for a,b in zip(current,following)])


def _save(directory,name,array):
    np.save(directory/(name+'.npy'),array,allow_pickle=False)


def _pairs(rows):
    events = {}
    for row in rows:
        side = {'sensor1':0,'sensor2':1}.get(row['sensor'])
        if side is None:
            continue
        events.setdefault(int(row['host_monotonic_ns']),[]).append((side,row))
    latest,previous,result = [None,None],[0,0],[]
    for stamp in sorted(events):
        for side,row in events[stamp]:
            latest[side]=row
        if all(row is not None and int(row['host_monotonic_ns'])>previous[side]
               for side,row in enumerate(latest)):
            sources = [int(row['host_monotonic_ns']) for row in latest]
            result.append((max(sources),sources,[row['path'] for row in latest]))
            previous=sources
    return result


def _states(path,reference):
    robot_rows,gripper_rows = _rows(path/'robot_pose.csv'),_rows(path/'gripper_state.csv')
    robot_ns = _stamps(robot_rows,'robot')
    pose = np.array([[float(row[key]) for key in ('x','y','z','rx','ry','rz')] for row in robot_rows])
    grip_ns = _stamps(gripper_rows,'gripper')
    grips = np.array([float(row['position'])/1000 for row in gripper_rows])
    return fuse_state_events(robot_ns,pose,grip_ns,grips,reference)


def fuse_state_events(robot_ns,pose,grip_ns,grips,reference):
    """Recreate the causal robot/gripper state stream from measured feedback."""
    pose = np.array(pose,dtype=np.float64,copy=True)
    for i in range(len(pose)):
        anchor = pose[i-1,3:] if i else reference
        pose[i,3:]+=2*np.pi*np.rint((anchor-pose[i,3:])/(2*np.pi))
    if not np.isfinite(pose).all() or not np.isfinite(grips).all() or np.any((grips<0)|(grips>1)):
        raise ValueError('Invalid actual pose/gripper feedback')
    stamps, sources, states = [],[],[]
    for stamp in np.union1d(robot_ns,grip_ns):
        ri = np.searchsorted(robot_ns,stamp,side='right')-1
        gi = np.searchsorted(grip_ns,stamp,side='right')-1
        if ri>=0 and gi>=0:
            stamps.append(stamp)
            sources.append([robot_ns[ri],grip_ns[gi]])
            states.append(np.r_[pose[ri],grips[gi]])
    return (np.asarray(stamps,np.int64),np.asarray(sources,np.int64),
            np.asarray(states,np.float32),robot_ns,pose)


def native_rate_indices(stamps,hz):
    """Keep target-rate streams native and select real samples from faster recordings."""
    stamps=np.asarray(stamps,dtype=np.int64)
    if len(stamps)<2:
        return np.arange(len(stamps))
    if np.any(np.diff(stamps)<=0):
        raise ValueError('Native source timestamps must be strictly increasing')
    if (len(stamps)-1)*1e9/(stamps[-1]-stamps[0])<=hz*1.02:
        return np.arange(len(stamps))
    period=1e9/hz
    deadlines=stamps[0]+np.rint(np.arange(int((stamps[-1]-stamps[0])/period)+1)*period).astype(np.int64)
    return np.unique(np.searchsorted(stamps,deadlines,side='left'))


def _decode_video(path,frames,size,directory):
    accepted=[]
    period=round(1e9/frames['vision_hz'])
    if frames.get('fixed_cadence'):
        source = frames['timeline'].frames
        accepted = [source[i] for i in native_rate_indices([f.host_monotonic_ns for f in source],frames['vision_hz'])]
    else:
        for frame in frames['timeline'].frames:
            if not accepted or frame.host_monotonic_ns-accepted[-1].host_monotonic_ns>=period:
                accepted.append(frame)
    cache = np.lib.format.open_memmap(directory/'rgb.npy',mode='w+',dtype=np.uint8,
                                     shape=(len(accepted),3,size,size))
    capture = cv2.VideoCapture(str(path/'camera.mp4'))
    selected={frame.video_index:i for i,frame in enumerate(accepted)}
    index,seen=0,0
    try:
        while True:
            ok,image=capture.read()
            if not ok:
                break
            if index in selected:
                rgb=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),size)
                cache[selected[index]]=rgb.transpose(2,0,1)
                seen+=1
            index+=1
    finally:
        capture.release()
        cache.flush()
        del cache
    if seen!=len(accepted):
        raise ValueError(path.name+': video cannot decode every timestamp-selected frame')
    return np.array([frame.host_monotonic_ns for frame in accepted],np.int64)


def alignment_labels(episode, arrays, robot_ns, poses, config):
    """Add physical head/actor labels without resampling future observations.

    Same weak-reference rule as targets.future_alignment_targets: select the
    freshest successful TCP strictly before release. Only future steps whose
    causal feedback equals that reference and precede release receive masks.
    All calculations subtract integer clocks before any float conversion.
    """
    from .geometry import _rotation
    queries, anchors = arrays['query_ns'], arrays['anchor_pose']
    normal = np.asarray(config.table_normal_world, np.float64)
    axis = np.stack([_rotation(p[3:]).T @ normal for p in anchors]).astype(np.float32) if len(anchors) else np.empty((0,3),np.float32)
    target = np.zeros((len(queries),3),np.float32)
    mask = np.zeros(len(queries),bool)
    aligned = np.zeros((len(queries),config.horizon),bool)
    release_ns = episode['release_ns']
    goal_index = np.searchsorted(robot_ns,release_ns,side='left')-1 if release_ns is not None else -1
    reliable = (episode['outcome']==1 and goal_index>=0 and
        release_ns-robot_ns[goal_index]<=round(config.max_age_s*1e9))
    if reliable:
        mask = queries < release_ns
        if mask.any():
            goal = np.broadcast_to(poses[goal_index],(int(mask.sum()),6))
            target[mask] = local_actions(anchors[mask],goal)[:,3:]
        aligned = (arrays['action_valid'] & mask[:,None] &
            (arrays['target_source_ns']==robot_ns[goal_index]) &
            (arrays['target_ns']<release_ns))
    episode['alignment_reference_ns'] = int(robot_ns[goal_index]) if reliable else None
    return dict(orientation_target=target,orientation_mask=mask,orientation_axis=axis,alignment_mask=aligned)


def _prepare_episode(episode,directory,config,reference,shear_shape):
    path=Path(episode['path'])
    directory.mkdir()
    timeline=TrialTimeline.load(path)
    contact=AnnotationSession(timeline)
    release=ReleaseOutcomeSession(timeline)
    rgb_ns=_decode_video(path,dict(timeline=timeline,vision_hz=config.vision_hz,
                                  fixed_cadence=config.tactile_hz is not None),config.rgb_size,directory)
    pairs=_pairs(_rows(path/'tactile_timestamps.csv'))
    if config.tactile_hz is not None:
        pairs=[pair for pair in pairs if abs(pair[1][1]-pair[1][0])<=100_000_000]
        pairs=[pairs[i] for i in native_rate_indices([p[0] for p in pairs],config.tactile_hz)]
    if not pairs:
        raise ValueError(path.name+': no advance-both tactile pairs')
    pair_ns=np.array([pair[0] for pair in pairs],np.int64)
    pair_sources=np.array([pair[1] for pair in pairs],np.int64)
    shear=np.lib.format.open_memmap(directory/'shear.npy',mode='w+',dtype=np.float32,
                                  shape=(len(pairs),2,2,*shear_shape))
    for i,(_,sources,files) in enumerate(pairs):
        for side,name in enumerate(files):
            with np.load(path/name,allow_pickle=False) as packet:
                if (np.shape(packet['host_monotonic_ns'])!=()
                        or int(packet['host_monotonic_ns'])!=sources[side]):
                    raise ValueError(path.name+': tactile packet timestamp differs from CSV: '+name)
                frame=np.asarray(packet['shear'],np.float32)
                if frame.shape!=(*shear_shape,2) or not np.isfinite(frame).all():
                    raise ValueError(path.name+': invalid native shear packet '+name)
                shear[i,side]=frame.transpose(2,0,1)
    shear.flush()
    del shear
    state_ns,state_sources,state,robot_ns,poses=_states(path,reference)
    arrays=future_arrays(episode,config,rgb_ns,pair_ns,pair_sources,state_ns,state_sources,state,robot_ns,poses)
    query=arrays['query_ns']
    contacts=np.full(len(query),-1,np.float32)
    for interval in contact.segments():
        mask=(query>=interval['start_monotonic_ns'])&(query<interval['end_monotonic_ns'])
        contacts[mask]=interval['label']
    ready=np.full(len(query),-1,np.float32)
    ready[(query>=release.frames[0].host_monotonic_ns)&(query<timeline.release_ns)]=release.label
    arrays.update(contact_label=contacts,ready_label=ready)
    arrays.update(alignment_labels(episode, arrays, robot_ns, poses, config))
    for name,array in arrays.items():
        _save(directory,name,array)
    if not len(query):
        raise ValueError(path.name+': no complete causal snapshot histories; check history/staleness')
    episode['orientation_windows'] = int(np.count_nonzero(arrays['orientation_mask']))
    episode['alignment_windows'] = int(np.count_nonzero(arrays['alignment_mask'].any(-1)))
    _save(directory,'starts',np.arange(len(query),dtype=np.int64))
    episode['samples']=len(query)
    episode['query_count']=len(query)
    episode['paired_tactile_frames']=len(pair_ns)
    episode['rgb_selected']=len(rgb_ns)
    episode['outcome_windows']=int(np.count_nonzero(ready>=0))
    if episode['outcome'] in (0,1) and not episode['outcome_windows']:
        raise ValueError(path.name+': reviewed release outcome has no valid supervised windows after filtering')
    return arrays


def future_arrays(episode,config,rgb_ns,pair_ns,pair_sources,state_ns,state_sources,state,robot_ns,poses,
                  *,query=None,require_new_feedback=False):
    """Build fixed-anchor 6D targets without putting future feedback into observations."""
    age=round(config.max_age_s*1e9)
    step=1e9/config.action_hz
    if query is None:
        query=np.array([episode['start_ns']+round(i*step) for i in range(
            math.ceil((episode['stop_ns']-episode['start_ns'])/step))],np.int64)
    vi=np.searchsorted(rgb_ns,query,side='right')-1
    ti=np.searchsorted(pair_ns,query,side='right')-1
    si=np.searchsorted(state_ns,query,side='right')-1
    ri=np.searchsorted(robot_ns,query,side='right')-1
    valid=(vi>=config.rgb_frames-1)&(ti>=config.tactile_steps-1)&(si>=config.state_steps-1)&(ri>=0)
    for i in np.flatnonzero(valid):
        valid[i] &= (query[i]-rgb_ns[vi[i]]<=age and
                     np.all(query[i]-pair_sources[ti[i]]<=age) and
                     np.all(query[i]-state_sources[si[i]]<=age) and
                     query[i]-robot_ns[ri[i]]<=age)
    query,ri=query[valid],ri[valid]
    # Future feedback is a supervised target only. All targets share the latest
    # measured TCP at this decision snapshot, never the preceding target pose.
    target_ns=query[:,None]+np.array([round((j+1)*step) for j in range(config.horizon)],np.int64)
    target_index=np.searchsorted(robot_ns,target_ns,side='right')-1
    target_source=robot_ns[np.maximum(target_index,0)]
    action_valid=((target_index>=0)&(target_ns<=robot_ns[-1])&
                  (target_ns<=episode['stop_ns'])&(target_ns-target_source<=age))
    if require_new_feedback:
        previous = np.concatenate((robot_ns[ri,None], target_source[:,:-1]),axis=1)
        action_valid &= target_source>previous
    anchor=poses[ri]
    actions=np.zeros((len(query),config.horizon,6),np.float32)
    for q,j in zip(*np.nonzero(action_valid)):
        actions[q,j]=local_actions(anchor[q:q+1],poses[target_index[q,j]:target_index[q,j]+1])[0]
    return dict(rgb_ns=rgb_ns,tactile_ns=pair_ns,tactile_source_ns=pair_sources,state_ns=state_ns,
                state_source_ns=state_sources,state=state,query_ns=query,action=actions,
                action_valid=action_valid,target_ns=target_ns,target_source_ns=target_source,
                anchor_pose=anchor.astype(np.float32),anchor_source_ns=robot_ns[ri])


class _Moments:
    def __init__(self,shape):
        self.total=np.zeros(shape,np.float64)
        self.squares=np.zeros(shape,np.float64)
        self.count=0

    def add(self,value,axes):
        value=np.asarray(value,np.float64)
        self.total+=value.sum(axis=axes)
        self.squares+=np.square(value).sum(axis=axes)
        self.count+=math.prod(value.shape[axis] for axis in axes)

    def result(self,center='center',scale='scale'):
        if not self.count:
            raise ValueError('Training split lacks successful actions or valid sensor observations')
        mean=self.total/self.count
        std=np.sqrt(np.maximum(self.squares/self.count-np.square(mean),0))
        return {center:mean.tolist(),scale:np.maximum(std,1e-6).tolist()}


def prepare_dataset(source,destination,config=None,*,allow_synthetic=False):
    """Prepare a new mmap cache. Existing destinations are never overwritten."""
    config=config or DataConfig()
    output=Path(destination).expanduser().resolve()
    if output.exists():
        raise FileExistsError('Prepared output already exists: '+str(output))
    manifest=inspect_source(source,config,allow_synthetic=allow_synthetic)
    # The reference comes only from train trials; held-out trajectories cannot
    # choose normalization or orientation-unwrapping references.
    first=next(episode for episode in manifest['episodes'] if episode['split']=='train')
    row=_rows(Path(first['path'])/'robot_pose.csv')[0]
    reference=np.array([float(row[key]) for key in ('rx','ry','rz')])
    manifest['orientation_reference']=reference.tolist()
    output.mkdir(parents=True)
    _dump(output/'PREPARING.json',dict(source=manifest['source']))
    state_m,action_m,shear_m=_Moments((7,)),_Moments((6,)),_Moments((2,2))
    for episode in manifest['episodes']:
        directory=output/episode['id']
        print(f"Preparing {episode['id']} ({episode['split']})", flush=True)
        arrays=_prepare_episode(episode,directory,config,reference,manifest['shear_shape'])
        if episode['split']=='train':
            state_m.add(arrays['state'],(0,))
            if episode['outcome']==1:
                action_m.add(arrays['action'][arrays['action_valid']],(0,))
            shear=np.load(directory/'shear.npy',mmap_mode='r')
            for i in range(len(shear)):
                shear_m.add(shear[i],(2,3))
            del shear
        episode['cache_files']={file.name:dict(size=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns)
                                for file in directory.glob('*.npy')}
    procedure=manifest['release_procedure']
    rate=float(procedure['progressive_step'])/1000/float(procedure['progressive_interval_s'])
    if not math.isfinite(rate) or rate<=0:
        raise ValueError('Recorded progressive opening rate must be positive')
    manifest['stats']=dict(source_split='train',state=state_m.result(),action=action_m.result(),
                           shear=shear_m.result('mean','std'),action_target_count=action_m.count,
                           action_targets='valid_successful_train_future_targets')
    manifest['deployment']=dict(rgb_size=config.rgb_size,rgb_frames=config.rgb_frames,
        tactile_steps=config.tactile_steps,state_steps=config.state_steps,shear_shape=manifest['shear_shape'],
        orientation_reference=reference.tolist(),action_convention=ACTION_CONVENTION,
        tactile_pairing='advance_both_v1',state_fusion='causal_event_hold_v1',
        release=dict(threshold=.8,confirm_steps=3,opening_rate=rate),
        release_procedure=procedure, table_normal_world=config.table_normal_world)
    manifest['cache_fingerprint']=_fingerprint(manifest)
    _dump(output/'manifest.json',manifest)
    (output/'PREPARING.json').unlink()
    return manifest


def validate_manifest(manifest):
    """Validate artifact identity before any mmap or source file is opened."""
    if (manifest.get('schema_version')!=2 or
            manifest.get('cache_kind')!='future_dp_mlp_alignment_cache_v1' or
            manifest.get('action_convention')!=ACTION_CONVENTION or
            manifest.get('deployment',{}).get('action_convention')!=ACTION_CONVENTION or
            'query_prefix_length' in manifest):
        raise ValueError('Incompatible prepared cache schema/action convention; prepare a new cache')
    expected=dict(manifest)
    fingerprint=expected.pop('cache_fingerprint',None)
    if fingerprint!=_fingerprint(expected):
        raise ValueError('Prepared cache manifest fingerprint mismatch')
    config=DataConfig(**manifest['data_config'])
    for name in ('rgb_size','rgb_frames','tactile_steps','state_steps'):
        if manifest['deployment'].get(name)!=getattr(config,name):
            raise ValueError('Prepared cache deployment configuration differs: '+name)


def verify_prepared(cache,source=None,config=None):
    """Reject stale labels/raw packets/config or changed mmap files before reuse."""
    cache=Path(cache).expanduser().resolve()
    if (cache/'PREPARING.json').exists() or not (cache/'manifest.json').is_file():
        raise ValueError('Prepared cache is incomplete; use a new destination')
    manifest=_json(cache/'manifest.json')
    validate_manifest(manifest)
    if source is not None and str(Path(source).expanduser().resolve())!=manifest['source']:
        raise ValueError('Prepared cache source path differs')
    if config is not None and asdict(config)!=asdict(DataConfig(**manifest['data_config'])):
        raise ValueError('Prepared cache data configuration differs')
    current_trials={str(path) for path in selected_trials(manifest['source'],DataConfig(**manifest['data_config']))}
    if current_trials!={episode['path'] for episode in manifest['episodes']}:
        raise ValueError('Recording source trial identities changed; prepare a new cache')
    for episode in manifest['episodes']:
        path=Path(episode['path'])
        for name,recorded in episode['source_files'].items():
            file=path/name
            if not file.is_file() or file.stat().st_size!=recorded['size']:
                raise ValueError('Recording source changed/missing: '+str(file))
            if 'sha256' in recorded and _sha256(file)!=recorded['sha256']:
                raise ValueError('Recording source hash changed: '+str(file))
            if 'mtime_ns' in recorded and file.stat().st_mtime_ns!=recorded['mtime_ns']:
                raise ValueError('Recording tactile source changed: '+str(file))
        for name,recorded in episode['cache_files'].items():
            file=cache/episode['id']/name
            if not file.is_file() or dict(size=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns)!=recorded:
                raise ValueError('Prepared mmap cache changed/missing: '+str(file))
    return manifest
