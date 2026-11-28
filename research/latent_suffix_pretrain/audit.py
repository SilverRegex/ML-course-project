"""Count distinct real-cut exposures and verify transferred convolutional tensors."""
import argparse
from pathlib import Path

import numpy as np
import torch

from motion import schedule
from train import CARDS, HERE, check, dump, gaussian, read, sha, tensor_hash


def audit(root):
    parent,norm=gaussian();stem=parent.sequence_stem;original=stem.state_dict();tables=[]
    manifest=read(root/'pack/manifest.json')
    for row in manifest['weeks']:
        path=root/'pack'/f'week_{row["week"]:02}.npz';check(sha(path)==row['sha256'],'Changed packed observations')
        with np.load(path,allow_pickle=False) as data:tables.append(data['meta'])
    meta=np.concatenate(tables);meta=meta[np.lexsort((meta[:,1],meta[:,0]))];choices=[set() for _ in meta];hashes=[]
    for epoch in range(1,5):
        order,cuts,tag=schedule(meta,epoch);hashes.append(tag)
        for index,cut in zip(order,cuts,strict=True):choices[index].add(int(cut))
    unique_frames=0;distinct_cuts=0
    for row,cuts in zip(meta,choices,strict=True):
        distinct_cuts+=len(cuts);unique_frames+=int(row[2])*len(set(time for cut in cuts for time in range(cut,cut+15)))
    conv=[key for key,param in stem.named_parameters() if param.ndim==3];buffers=dict(stem.named_buffers());rows={}
    check(len(conv)==7,'Expected native temporal seven-convolution stack')
    for arm in CARDS:
        folder=root/arm;pre=read(folder/'pretraining.json');fit=read(folder/'fit.json');initial=read(folder/'launch.json')
        check(initial['teacher_sha256']==tensor_hash(stem) and [row['schedule_sha256'] for row in pre['passes']]==hashes,'Different schedule or teacher')
        ck=[torch.load(folder/name,map_location='cpu',weights_only=True) for name in ['pretrained_stem.pt','final_stem.pt']]
        check(all(torch.equal(original[name],state[name]) for state in ck for name in buffers),'BatchNorm statistics changed')
        record={}
        for label,first,second in [('pretraining',original,ck[0]),('fine_tuning',ck[0],ck[1])]:
            delta={name:float((first[name].double()-second[name].double()).norm()/first[name].double().norm()) for name in conv}
            check(min(delta.values())>0,'A deployed convolution did not change in '+label);record[label]=delta
        rows[arm]=dict(fit_sha256=sha(folder/'fit.json'),unchanged_downstream_sha256=fit['final_downstream'],relative_kernel_changes=record)
    result=dict(unique_play_cuts=distinct_cuts,unique_suffix_player_frames=unique_frames,
                suffix_player_frame_exposures=int(meta[:,2].sum())*4*15,eligible_plays=len(meta),all_players_per_pass=int(meta[:,2].sum()),
                shared_schedules=hashes,transfer=rows,source=sha(Path(__file__)));path=root/'transfer_audit.json'
    if path.exists():check(read(path)==result,'Changed audit')
    else:dump(path,result)
    print('Distinct cuts:',distinct_cuts,'distinct suffix player-frames:',unique_frames,'all seven convolution kernels changed in both stages for all primary arms')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();check(args.root.resolve().is_relative_to(HERE),'Local outputs only');audit(args.root)
