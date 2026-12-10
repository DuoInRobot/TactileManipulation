"""One causal sensory snapshot with a full cumulative future TCP plan.

Every history is bounded at the decision snapshot. State histories contain the
latest actual robot/gripper union events, matching causal_event_hold_v1 live
fusion, rather than synthetic samples on a resampled control grid.
"""
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_prepare import (DataConfig, _json, inspect_source, local_actions,
                           prepare_dataset, stratified_split, verify_prepared, validate_manifest)


class FutureDPDataset(Dataset):
    """Fixed current histories; mmap episodes are retained in a bounded LRU.

    Construction reads only compact index/mask/label arrays. Returned tensors
    own their memory and survive mmap eviction and close().
    """
    _MAX_CACHED_EPISODES = 4

    def __init__(self,cache,split='train',*,successful_only=False):
        if split not in ('train','validation','test'):
            raise ValueError('split must be train, validation or test')
        self.cache=Path(cache).expanduser().resolve()
        if (self.cache/'PREPARING.json').exists():
            raise ValueError('Prepared cache is incomplete')
        self.manifest=_json(self.cache/'manifest.json')
        validate_manifest(self.manifest)
        self.stats=self.manifest['stats']
        self.deployment=self.manifest['deployment']
        self.robot_frames=self.manifest['robot_frames']
        self.config=DataConfig(**self.manifest['data_config'])
        self.episodes={e['id']:e for e in self.manifest['episodes']}
        self._arrays=OrderedDict()
        self.items=[]
        self.outcome_groups=dict(positive=[],negative=[])
        self.alignment_window_indices=[]
        self.orientation_window_indices=[]
        self.action_groups=dict(correction=[],pre_release_other=[],post_release=[])
        self.stage_indices=dict(perception=[],action=[],release=[],joint=[])
        for episode in self.manifest['episodes']:
            if episode['split']!=split or (successful_only and episode['outcome']!=1):
                continue
            directory=self.cache/episode['id']
            # Indexing must not retain one mmap/file descriptor for every
            # array in every trial across train/success/validation datasets.
            arrays={name:np.load(directory/(name+'.npy'),allow_pickle=False)
                    for name in ('starts','ready_label','contact_label','action_valid','action','query_ns','target_ns','orientation_mask','alignment_mask')}
            for start in arrays['starts']:
                start=int(start)
                index=len(self.items)
                self.items.append((episode['id'],start))
                labels=arrays['ready_label'][start]
                contact=arrays['contact_label'][start]
                has_orientation=bool(arrays['orientation_mask'][start])
                has_alignment=bool(arrays['alignment_mask'][start].any())
                if has_orientation: self.orientation_window_indices.append(index)
                if has_alignment: self.alignment_window_indices.append(index)
                perception=bool(labels>=0 or contact>=0 or has_orientation)
                action=episode.get('action_supervision',episode['outcome']==1) and bool(arrays['action_valid'][start].any())
                if perception:
                    self.stage_indices['perception'].append(index)
                if labels>=0:
                    self.stage_indices['release'].append(index)
                if action:
                    self.stage_indices['action'].append(index)
                    # Sampler metadata only: 'correction' denotes rotation
                    # activity, without making any claim of geometric accuracy.
                    # Future labels/poses never enter the observation tensors.
                    release=episode['release_ns']
                    if release is not None and arrays['query_ns'][start]>=release:
                        group='post_release'
                    else:
                        valid_pre=arrays['action_valid'][start]
                        if release is not None:
                            valid_pre=valid_pre&(arrays['target_ns'][start]<release)
                        rotation=np.linalg.norm(arrays['action'][start,:,3:6],axis=-1)
                        active=rotation>=np.float32(np.deg2rad(.5))
                        group='correction' if np.any(valid_pre&active) else 'pre_release_other'
                    self.action_groups[group].append(index)
                if perception or action:
                    self.stage_indices['joint'].append(index)
                if np.any(labels==1):
                    self.outcome_groups['positive'].append(index)
                if np.any(labels==0):
                    self.outcome_groups['negative'].append(index)
        self.outcome_window_indices=sorted(self.outcome_groups['positive']+self.outcome_groups['negative'])
        self.outcome_indices=self.outcome_window_indices

    def _episode(self,trial_id):
        if trial_id in self._arrays:
            self._arrays.move_to_end(trial_id)
            return self._arrays[trial_id]
        # Evict before mapping replacements so transient descriptor use is
        # bounded too. Drop owned references rather than force-closing NumPy
        # mmaps: a private caller may still hold a borrowed array/view.
        while len(self._arrays)>=self._MAX_CACHED_EPISODES:
            self._arrays.popitem(last=False)
        directory=self.cache/trial_id
        arrays={}
        try:
            for file in directory.glob('*.npy'):
                arrays[file.stem]=np.load(file,mmap_mode='r',allow_pickle=False)
        except BaseException:
            # A malformed/missing file must not leave partially opened maps
            # retained by this dataset while the exception is handled.
            arrays.clear()
            raise
        self._arrays[trial_id]=arrays
        return arrays

    def close(self):
        """Release cached mappings; saved tensors and indices remain usable.

        The cache drops its references without invalidating externally borrowed
        private mmap views. A later __getitem__ transparently opens its episode
        again. Calling close repeatedly is safe.
        """
        self._arrays.clear()

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        trial_id,start=self.items[index]
        episode=self.episodes[trial_id]
        data=self._episode(trial_id)
        config=self.config
        cutoff=int(data['query_ns'][start])
        visual_end=np.searchsorted(data['rgb_ns'],cutoff,side='right')
        visual=slice(visual_end-config.rgb_frames,visual_end)
        tactile_end=np.searchsorted(data['tactile_ns'],cutoff,side='right')
        tactile=slice(tactile_end-config.tactile_steps,tactile_end)
        state_end=np.searchsorted(data['state_ns'],cutoff,side='right')
        states=slice(state_end-config.state_steps,state_end)
        if min(visual.start,tactile.start,states.start)<0:
            raise ValueError('Cache contains a noncausal/incomplete observation history')
        rgb=np.array(data['rgb'][visual],dtype=np.float32)/255.
        rgb=(rgb-np.array([.485,.456,.406],np.float32)[None,:,None,None])/np.array(
            [.229,.224,.225],np.float32)[None,:,None,None]
        shear=np.array(data['shear'][tactile],dtype=np.float32)
        shear=(shear-np.asarray(self.stats['shear']['mean'],np.float32)[None,:,:,None,None])/np.asarray(
            self.stats['shear']['std'],np.float32)[None,:,:,None,None]
        state=np.array(data['state'][states],dtype=np.float32)
        state=(state-np.asarray(self.stats['state']['center'],np.float32))/np.asarray(
            self.stats['state']['scale'],np.float32)
        action=np.array(data['action'][start],dtype=np.float32)
        action=(action-np.asarray(self.stats['action']['center'],np.float32))/np.asarray(
            self.stats['action']['scale'],np.float32)
        action_mask=np.array(data['action_valid'][start],dtype=bool)&episode.get('action_supervision',episode['outcome']==1)
        action[~action_mask]=0
        def times(values):
            # Subtract int64 before converting absolute monotonic clocks to float.
            return ((np.asarray(values,dtype=np.int64)-cutoff)/1e9).astype(np.float32)
        sample=dict(rgb=rgb,shear=shear,state=state,action=action,
            tactile_times=times(data['tactile_ns'][tactile]),
            state_times=times(data['state_ns'][states]),snapshot_time=np.array(0.,np.float32),
            vision_times=times(data['rgb_ns'][visual]),action_times=(np.arange(1,config.horizon+1,dtype=np.float64)/config.action_hz).astype(np.float32),
            contact_label=np.array(data['contact_label'][start],copy=True),
            ready_label=np.array(data['ready_label'][start],copy=True),
            action_mask=action_mask,
            orientation_target=np.array(data['orientation_target'][start],copy=True),
            orientation_mask=np.array(data['orientation_mask'][start],dtype=bool),
            orientation_axis=np.array(data['orientation_axis'][start],copy=True),
            alignment_mask=np.array(data['alignment_mask'][start],copy=True)&action_mask,
            action_offset=np.asarray(self.stats['action']['center'],np.float32),
            action_scale=np.asarray(self.stats['action']['scale'],np.float32))
        return {name:torch.from_numpy(np.array(value,copy=True)) for name,value in sample.items()}


def collate_single(batch):
    """Preserve native timestamp lengths instead of inventing padded sensor frames."""
    if len(batch)!=1:
        raise ValueError('Native multimodal DP snapshots require batch size 1')
    return {name:value if name in ('action_offset','action_scale') else value.unsqueeze(0)
            for name,value in batch[0].items()}


__all__=['DataConfig','FutureDPDataset','collate_single','prepare_dataset',
         'inspect_source','verify_prepared','local_actions','stratified_split']
