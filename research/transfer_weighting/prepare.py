"""Prepare frozen training-game player states for both matched decoder fits."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/transfer_weighting'
sys.path.insert(0, str(HERE.parent / 'origin_distillation'))
from paired import decode_postrelease, manifest, origins, packed_mean, prepare as paired_prepare, require

PROTOCOL = '0e0c55e70bc1df69086f23be288acf9acad31e2db9915e5b956ba4eab4f100a2'
FOLDS = ROOT / 'research/proxy_targets/training_game_screen.json'
FOLD_HASH = '98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'
GROUPS = [f'{origin}_{role}_{frames}' for origin in ('release','early') for role in ('defender','receiver')
          for frames in ('1to10','11plus')]
sha = origins.file_hash


def setup():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sha(HERE / 'protocol.md') == PROTOCOL and
            sha(FOLDS) == FOLD_HASH and sha(HERE.parent/'origin_distillation/paired.py') ==
            '29a8ba2e8b117b78252d7d124fe70508ded0133c9b1322da11c29b590f8a7610', 'CPU, split or pinned protocol mismatch')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(0)


def main():
    setup(); start=time.monotonic(); cpu=time.process_time()
    dest=RUNTIME/'training.pt'
    require(not dest.exists(), 'Use a fresh training-state cache')
    ck=origins.load_checkpoint(origins.CHECKPOINT)
    model=origins.ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict'])
    record=manifest(); cache,_=origins.load_inputs(origins.CACHE,ck['conditions'],origins.norm)
    roster=cache['training']; game=roster.game_id.to_numpy('int64')
    groups=json.loads(FOLDS.read_bytes())['folds']; outer=set(groups[0]); inner=set(sum(groups[1:],[]))
    require(len(outer)==48 and len(inner)==192 and not (outer&inner) and (outer|inner)==set(game), 'Overlapping or wrong game split')
    ids=[];roles=[];counts=[]
    for key in roster.game_play_id:
        info=cache['data'][key]['i_info_df']; want=info.loc[info.player_to_predict]
        require(set(want.player_role)<= {'Defensive Coverage','Targeted Receiver'}, 'Unexpected role')
        ids.extend(want.nfl_id.astype(int)); roles.extend(want.player_role.eq('Targeted Receiver')); counts.append(len(want))
    del cache
    pairs,summary=paired_prepare(record,ck,model)
    require(np.array_equal(counts,pairs.counts), 'Requested player ordering mismatch')
    # Independent rekeying proves that the saved role bits follow the packed player order.
    import pandas as pd
    keys=pd.MultiIndex.from_arrays([np.repeat(game,counts),np.repeat(roster.play_id.to_numpy('int64'),counts),ids],
                                   names=['game_id','play_id','nfl_id'])
    features=pd.read_parquet(origins.OUTPUT/'train_features.parquet',columns=list(keys.names)+['frame_id','player_role','pred_x','pred_y'])
    first=features.loc[features.frame_id.eq(1)].set_index(list(keys.names),verify_integrity=True).loc[keys]
    require(np.array_equal(first.player_role.eq('Targeted Receiver'),roles) and
            np.array_equal(first[['pred_x','pred_y']],pairs.teacher_xy[:,0].numpy()), 'Independent packed training-key replay failed')
    state={k:v for k,v in vars(pairs).items() if k not in ('teacher_xy','counts')}
    state.update(counts=torch.tensor(counts),receiver=torch.tensor(roles),outer=torch.tensor(np.isin(game,list(outer))))
    torch.save(state,dest)
    split=dict(inner_game_ids=sorted(inner),outer_game_ids=sorted(outer),inner_plays=int((~state['outer']).sum()),
               outer_plays=int(state['outer'].sum()),parent_folds_sha256=FOLD_HASH,training_weeks=sorted(set(map(int,roster.week))))
    (RUNTIME/'split.json').write_text(json.dumps(split,indent=2)+'\n')
    report=dict(summary,protocol_sha256=PROTOCOL,training_state_sha256=sha(dest),bytes=dest.stat().st_size,
                split_sha256=sha(RUNTIME/'split.json'),source_checkpoint_sha256=origins.CHECKPOINT_SHA,
                training_source_manifest_sha256=sha(origins.OUTPUT/'manifest.json'),script_sha256=sha(Path(__file__)),
                total_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)
    (RUNTIME/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
