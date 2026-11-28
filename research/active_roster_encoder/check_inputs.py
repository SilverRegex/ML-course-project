"""Match all observed release tensors and their padding to the trainer's keyed validation inputs."""
import json
import os
import torch

from cpu_gate import CACHE_SHA, HERE, ROOT, NORM_SHA, normalization, raw_eval, raw_inputs, require, trainer


def check():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Hide CUDA for the independent input check')
    torch.set_num_threads(2)
    directory=ROOT/'data/cache/leading_reference'
    manifest=json.loads((directory/'manifest.json').read_bytes())
    norm=normalization.load_contract(ROOT/'research/discovery_20261127_normalization.json',cache_sha256=CACHE_SHA)
    require(norm['contract_sha256']==NORM_SHA,'Train-only normalization mismatch')
    cache,_=raw_eval.load_inputs(directory,dict(cache_manifest=manifest,cache_sha256=CACHE_SHA,normalization=norm),normalization)
    roster=cache['validation']
    ref,config=trainer._load_reference(normalization.SOURCE)
    data=trainer.LeadingPlayDataset(normalization.apply_normalization(ref,norm),config,roster,cache['data'])
    scenes,inputs=raw_inputs(roster,manifest['dataset_files'],norm)
    location={(g,p):i for i,(g,p,_) in enumerate(scenes)}
    require(len(location)==len(scenes)==len(roster)==1559,'Original plays differ')
    delta={name:0. for name in ('dynamic','static')}
    for i,row in enumerate(roster.itertuples()):
        selected=location[int(row.game_id),int(row.play_id)]
        sample=data[i]
        require(torch.equal(sample['player_mask'],inputs['player_mask'][selected]),'Original row order or mask differs')
        for name in delta:
            difference=float((sample[name]-inputs[name][selected]).abs().max())
            delta[name]=max(delta[name],difference)
    require(max(delta.values())<2e-5,'Encoded raw observations differ from the trainer')
    counts=inputs['player_mask'].sum(dim=1)
    return dict(validation_plays=len(scenes),games=int(roster.game_id.nunique()),real_rows=int(counts.sum()),
                total_player_slots=inputs['player_mask'].numel(),minimum_active=int(counts.min()),maximum_active=int(counts.max()),
                maximum_absolute_normalized_feature_difference=delta,player_masks_equal=True,
                raw_inputs={r['path']:r['sha256'] for r in manifest['dataset_files'] if r['path'].endswith(('input_2023_w17.csv','input_2023_w18.csv'))})


if __name__=='__main__':
    print(json.dumps(check(),indent=2,allow_nan=False))
