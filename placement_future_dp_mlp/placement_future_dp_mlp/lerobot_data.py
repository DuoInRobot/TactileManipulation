"""将稳定放置的 LeRobot v3 数据转换成目标对齐版训练缓存。"""
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np

from event_future_dp.lerobot_data import (
    _feedback, _file_identity, _fresh_indices, _local_file, _observation_streams, _source_episodes, _write_episode,
    selected_episodes, verify_lerobot,
)
from lerobot_capture.annotation import annotation_path, apply_contact_markers, load_annotation
from lerobot_capture.native_tactile import (
    DEFAULT_DATASET, FINGERS, PROFILE, PROFILE_NAME, TACTILE_HZ, VISION_HZ, native_dtype, native_file,
)
from lerobot_capture.stream import FPS
from placement_shear_rdp.release_labels import FRAME_COUNT
from .data_prepare import (
    _Moments, _dump, _fingerprint, _json, alignment_labels, future_arrays, stratified_split,
)
from .geometry import ACTION_CONVENTION, GRIPPER_ACTION_CONVENTION

CONTACT = 'observation.contact'
GRIPPER_COLUMNS = ('observation.gripper_target', 'observation.gripper_command_ns')
DEFAULT_SOURCE = DEFAULT_DATASET
DEFAULT_CACHE = 'datasets/future_dp_mlp_placement_5_50_15_v3'
RELEASE_LABEL_POLICY = 'precontact_negative_last_five_contact_outcome_v2'


def lerobot_tactile_limit(source):
    profile = Path(source).expanduser()/PROFILE_NAME
    if not profile.is_file():
        return FPS
    if _json(profile) != PROFILE:
        raise ValueError(f'未知的放置采集配置：{profile}')
    return TACTILE_HZ


def inspect_lerobot(source, config, episodes=None, *, allow_synthetic=False, action_dim=6):
    root = Path(source).expanduser().resolve()
    direct_gripper = action_dim == 7
    info = _json(root/'meta/info.json')
    if direct_gripper and not set(GRIPPER_COLUMNS).issubset(info['features']):
        raise ValueError('7D 动作需要已确认的夹爪开口目标与命令时间戳')
    if episodes is None:
        episodes = list(range(info['total_episodes']))
    ids = selected_episodes(episodes)
    selected, frames, shape, files = _source_episodes(root, ids, allow_synthetic=allow_synthetic,
                                                       with_release=True)
    native = lerobot_tactile_limit(root)==TACTILE_HZ
    if native:
        files[PROFILE_NAME] = _file_identity(_local_file(root,PROFILE_NAME))
    procedure = selected[0]['release_procedure']
    if not direct_gripper:
        if not isinstance(procedure, dict):
            raise ValueError('缺少渐进释放参数，请使用放置采集入口录制')
        step, interval = procedure.get('progressive_step'), procedure.get('progressive_interval_s')
        if (type(step) is not int or not 1 <= step <= 1000 or type(interval) not in (int,float)
                or not math.isfinite(interval) or interval <= 0):
            raise ValueError('渐进释放的开口步长或间隔无效')
    for episode in selected:
        annotation = annotation_path(root,episode['source_episode_id'])
        if annotation.is_file():
            relative = str(annotation.relative_to(root))
            files[relative] = _file_identity(_local_file(root,relative))
            review = load_annotation(root,episode)
            episode.update(outcome=review['outcome'],contact_markers=review['contact_markers'])
        label = episode['outcome']
        release = episode['release_ns']
        if type(label) is not int or label not in (-1,0,1):
            raise ValueError(f'{episode["id"]} 的释放结果必须为 -1、0 或 1')
        if not direct_gripper and episode['release_procedure'] != procedure:
            raise ValueError(f'{episode["id"]} 的渐进释放参数与其他选中示范不一致')
        if release is not None and (type(release) is not int or release <= 0):
            raise ValueError(f'{episode["id"]} 的释放时间戳无效')
        if label >= 0 and (episode['release_key'] not in ('g','o') or release is None):
            raise ValueError(f'{episode["id"]} 有放置结果，但缺少已确认的开爪命令')
        if native:
            counts = episode['native_tactile_frames']
            if not isinstance(counts,dict) or set(counts)!=set(FINGERS):
                raise ValueError(f'{episode["id"]} 缺少双指原生触觉帧数')
            for finger in FINGERS:
                path = native_file(episode['source_episode_id'],finger)
                identity = _file_identity(_local_file(root,path))
                count = counts[finger]
                if type(count) is not int or count<=0 or identity['size']!=count*native_dtype(shape).itemsize:
                    raise ValueError(f'{episode["id"]} {finger} 原生触觉文件长度不符')
                files[str(path)] = identity
        elif episode['native_tactile_frames'] is not None:
            raise ValueError(f'{episode["id"]} 缺少采集频率配置文件')
        episode.update(action_supervision=label==1, release_training_outcome=-1 if direct_gripper else label)
    split = stratified_split(selected, config.seed)
    for episode in selected:
        episode['split'] = split[episode['id']]
    action_metadata = (dict(gripper_action=GRIPPER_ACTION_CONVENTION) if direct_gripper else
        dict(release_procedure=procedure, release_label_policy=RELEASE_LABEL_POLICY))
    return dict(schema_version=2, cache_kind='future_dp_mlp_alignment_cache_v1', source_format='lerobot',
                source=str(root), source_episode_ids=ids, source_files=files, episodes=selected,
                data_config=asdict(config), robot_frames=frames, shear_shape=shape,
                action_convention=ACTION_CONVENTION, **action_metadata)


def _append_gripper_action(clock, targets, command_ns, arrays):
    """按每个未来动作时刻查找已经确认的绝对夹爪目标。"""
    targets, command_ns = targets.reshape(-1), command_ns.reshape(-1)
    known = targets >= 0
    if (targets.shape != clock.shape or command_ns.shape != clock.shape or command_ns.dtype.kind not in 'iu'
            or not np.isfinite(targets).all() or np.any((targets<0)&(targets!=-1)) or np.any(targets>1)
            or not np.array_equal(known,command_ns>0) or np.any(command_ns<0) or np.any(command_ns>clock)):
        raise ValueError('夹爪开口目标或已确认的命令时间戳无效')
    indices = np.searchsorted(clock,arrays['target_ns'],side='right')-1
    opening = targets[np.maximum(indices,0)]
    arrays['action_valid'] &= (indices>=0)&(opening>=0)&(arrays['target_ns']<=clock[-1])
    opening = np.where(arrays['action_valid'], opening, 0).astype(np.float32)
    arrays['action'] = np.concatenate((arrays['action'],opening[...,None]),axis=-1)


def _prepare_episode(root, episode, directory, config, shape, reference, moments, action_dim):
    columns = (CONTACT,*GRIPPER_COLUMNS) if action_dim==7 else (CONTACT,)
    clock, sources, state, video_times, contact, *gripper = _feedback(root, episode, extra_columns=columns)
    if contact.shape not in ((len(clock),), (len(clock),1)) or not np.isin(contact,(-1,0,1)).all():
        raise ValueError(f'{episode["id"]} 的接触标签无效')
    contact = contact.reshape(-1)
    episode['start_ns'] = int(episode['start_ns'] if episode['start_ns'] is not None else clock[0])
    episode['stop_ns'] = int(clock[-1])
    native_packets = native_times = None
    if episode['native_tactile_frames'] is not None:
        native_packets = tuple(np.memmap(root/native_file(episode['source_episode_id'],finger),
                                dtype=native_dtype(shape),mode='r') for finger in FINGERS)
        native_times = tuple(packets['stamp'] for packets in native_packets)
        if any(times[0]<episode['start_ns'] or times[-1]>episode['stop_ns'] or np.any(np.diff(times)<=0)
               for times in native_times):
            raise ValueError(f'{episode["id"]} 原生触觉时间戳越界或未递增')
    rgb_ids, pair_ns, pair_sources, pair_rows, fused = _observation_streams(
        episode, config, sources, state, reference, native_times=native_times,
        rgb_source_hz=VISION_HZ if native_packets is not None else None)
    arrays = future_arrays(episode, config, sources[rgb_ids,0], pair_ns, pair_sources, *fused)
    query = arrays['query_ns']
    if not len(query):
        raise ValueError(f'{episode["id"]} 缺少足够的因果历史，请检查示范长度和信号有效性')
    if gripper:
        _append_gripper_action(clock,*gripper,arrays)
    if episode['action_supervision'] and not arrays['action_valid'].any():
        raise ValueError(f'{episode["id"]} 缺少有效的 {action_dim}D 未来动作')
    # 取查询时刻已经记录的标签，尚未按 T/U 时保留未知。
    row = np.searchsorted(clock, query, side='right') - 1
    contacts = np.where(row>=0, contact[np.maximum(row,0)], -1).astype(np.float32)
    camera_ns = sources[_fresh_indices(sources[:,0]),0]
    contacts = apply_contact_markers(query,camera_ns,contacts,episode.get('contact_markers'))
    ready = np.full(len(query), -1, np.float32)
    release = episode['release_ns']
    if action_dim==6 and release is not None:
        # 此时仍在靠近桌面，未到释放时机。
        ready[(query<release) & (contacts==0)] = 0
    if episode['release_training_outcome'] >= 0:
        pre_release = camera_ns[camera_ns<release][-FRAME_COUNT:]
        if len(pre_release) != FRAME_COUNT or not clock[0] < release <= clock[-1]:
            raise ValueError(f'{episode["id"]} 缺少有效的开爪边界或开爪前五帧相机视频')
        near_release = (query>=pre_release[0]) & (query<release)
        if not near_release.any():
            raise ValueError(f'{episode["id"]} 的释放标签窗口没有有效查询，请在松爪前多录一些历史')
        outcome = episode['release_training_outcome']
        if outcome==1:
            # 末尾五张相机帧可能覆盖接触前时刻，只标已接触的部分为正例。
            near_release &= contacts==1
        ready[near_release] = outcome
        episode['ready_camera_ns'] = pre_release.tolist()
    arrays.update(starts=np.arange(len(query)), contact_label=contacts, ready_label=ready)
    arrays.update(alignment_labels(episode, arrays, fused[-2], fused[-1], config))
    _write_episode(root, episode, directory, config, shape, arrays, video_times[rgb_ids], pair_rows,
                   moments[2] if moments else None,native_packets=native_packets)
    if moments:
        moments[0].add(arrays['state'], (0,))
        if episode['action_supervision']:
            moments[1].add(arrays['action'][arrays['action_valid']], (0,))
    episode.update(samples=len(query), query_count=len(query), rgb_selected=len(rgb_ids),
                   paired_tactile_frames=len(pair_ns), contact_windows=int((contacts>=0).sum()),
                   outcome_windows=int((ready>=0).sum()), orientation_windows=int(arrays['orientation_mask'].sum()),
                   alignment_windows=int(arrays['alignment_mask'].any(axis=1).sum()))
    if action_dim==6:
        episode.update(release_positive_windows=int((ready==1).sum()),
                       release_negative_windows=int((ready==0).sum()))


def prepare_lerobot(source, cache, config, episodes=None, *, allow_synthetic=False, action_dim=6):
    cache = Path(cache).expanduser().resolve()
    manifest = inspect_lerobot(source, config, episodes, allow_synthetic=allow_synthetic, action_dim=action_dim)
    root = Path(manifest['source'])
    train = [ep for ep in manifest['episodes'] if ep['split']=='train']
    if not any(ep['action_supervision'] for ep in train):
        raise ValueError('训练集缺少成功放置示范，无法生成动作归一化统计')
    reference = _feedback(root, train[0])[2][0,3:6].tolist()
    cache.mkdir(parents=True)
    marker = cache/'PREPARING.json'
    _dump(marker, {'source': str(root), 'episodes': manifest['source_episode_ids']})
    moments = (_Moments((7,)), _Moments((action_dim,)), _Moments((2,2)))
    for episode in manifest['episodes']:
        print(f'预处理 {episode["id"]} ({episode["split"]})', flush=True)
        _prepare_episode(root, episode, cache/episode['id'], config, manifest['shear_shape'], reference,
                         moments if episode['split']=='train' else None, action_dim)
    if action_dim==7:
        control = dict(gripper_action=GRIPPER_ACTION_CONVENTION)
    else:
        procedure = manifest['release_procedure']
        rate = procedure['progressive_step']/1000/procedure['progressive_interval_s']
        control = dict(release=dict(threshold=.8,confirm_steps=3,opening_rate=rate),release_procedure=procedure)
    manifest.update(release_supervised=any(episode['outcome_windows']>0 and episode['split']=='train'
                                           for episode in manifest['episodes']),
        stats=dict(source_split='train', state=moments[0].result(), action=moments[1].result(),
                   shear=moments[2].result('mean','std'), action_target_count=moments[1].count,
                   action_targets='valid_successful_train_future_targets'),
        deployment=dict(rgb_size=config.rgb_size, rgb_frames=config.rgb_frames, tactile_steps=config.tactile_steps,
            state_steps=config.state_steps, shear_shape=manifest['shear_shape'], orientation_reference=reference,
            action_convention=ACTION_CONVENTION, tactile_pairing='advance_both_v1', state_fusion='causal_event_hold_v1',
            table_normal_world=config.table_normal_world, **control))
    manifest['cache_fingerprint'] = _fingerprint(manifest)
    _dump(cache/'manifest.json', manifest)
    marker.unlink()
    return manifest


def verify_placement_cache(cache, source, config, episodes, *, action_dim=6):
    root = Path(source).expanduser().resolve()
    if episodes is None:
        episodes = list(range(_json(root/'meta/info.json')['total_episodes']))
    manifest = verify_lerobot(cache, root, config, episodes)
    expected_action = GRIPPER_ACTION_CONVENTION if action_dim==7 else None
    if manifest.get('gripper_action') != expected_action:
        raise ValueError('LeRobot 缓存的动作维度或语义不匹配，请使用新的 --cache')
    if action_dim==6:
        if 'release_procedure' not in manifest:
            raise ValueError('该 LeRobot 缓存不是稳定放置缓存，请指定新的缓存目录')
        if manifest.get('release_label_policy') != RELEASE_LABEL_POLICY:
            raise ValueError('LeRobot 缓存的释放标签规则已更新，请使用新的 --cache 重新预处理')
    current = {str(path.relative_to(root)) for index in episodes
               if (path := annotation_path(root,index)).is_file()}
    expected = {path for path in manifest['source_files'] if path.startswith('meta/placement_annotations/')}
    if current != expected:
        raise ValueError('离线标注已添加或删除，请使用新的 --cache 重新预处理')
    return manifest
