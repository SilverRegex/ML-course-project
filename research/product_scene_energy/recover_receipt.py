"""Rebuild training inputs in RAM, then verify each artifact and issue the final fit manifest."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from study import (ARMS, CONTROL_SHA, HERE, OUT, PROTOCOL, ROOT, UP, UP_FIT, read, require, serving, setup, sha, state_digest, write_json)
from research.role_corridor_energy.fit import training_data

ORIGINAL='d2be4f1e786bd77b256e63f1515b5ec791ad4331ae92b3f4173cd97ef90d02db'
PRODUCT='3e589f542d8ecc81e6827371be571a4b0e8156c2b5f488eeeab2a278c452e335'


def recover():
    setup(); dest=OUT/'fit';up_path=ROOT/'runtime/role_corridor_energy/fit/fit.json'
    require(sha(up_path)==UP_FIT and sha(UP/'player_energy.pt')==CONTROL_SHA,'Control sources changed')
    original=read(up_path);numerical=read(OUT/'numerical.json');fits={a:read(dest/f'{a}.json') for a in ARMS}
    require(sha(OUT/'original_train_source.txt')==ORIGINAL and (HERE/'train.py').read_bytes().replace(b'from pathlib import Path\n',b'')==(OUT/'original_train_source.txt').read_bytes(),'Original fit source differs')
    require(sha(HERE/'product.py')==PRODUCT and sha(OUT/'numerical.log')==numerical['log_sha256'],'Numerical acceptance identity mismatch')
    for k,v in numerical['sha256'].items():require(sha(HERE/k)==v,'Numerical implementation changed')
    for k,v in original['code_sha256'].items():require(sha(ROOT/k)==v,'Training/release builder differs')
    def verify_states():
        for a,r in fits.items():
            p=dest/f'{a}.pt';require(sha(p)==r['checkpoint_sha256'],'Checkpoint hash mismatch');s=torch.load(p,weights_only=True,map_location='cpu')
            require((s['arm'],s['protocol_sha256'],s['role_sha256'],s['corridor_sha256'])==(a,PROTOCOL,serving.ROLE_SHA,serving.HEAD_SHA),'Wrong checkpoint metadata')
            require(state_digest(s['state_dict'])==r['state_tensor_sha256'] and all(torch.isfinite(t).all() for t in s['state_dict'].values()),'Final state mismatch')
            require((r['parameters'],r['updates'])==(19620,1568) and [e['epoch'] for e in r['epochs']]==list(range(1,9)) and all(e['rows']==498849 and e['updates']==196 and np.isfinite(e['objective']) for e in r['epochs']),'Incomplete history')
            for k in ('initial_sha256','shuffle_sha256'):require(r[k]==original['fits']['player_energy'][k],'Changed training conditions')
        ref=torch.load(UP/'player_energy.pt',weights_only=True,map_location='cpu')['state_dict']; local=torch.load(dest/'player_energy.pt',weights_only=True,map_location='cpu')['state_dict']
        require(ref.keys()==local.keys() and all(torch.equal(local[k],v) for k,v in ref.items()),'Marginal parity failure')
        require(fits['player_energy']['epochs']==original['fits']['player_energy']['epochs'],'Different historical marginal trace')
    verify_states()
    x,y,h,count,info=training_data();require(all(original['training'][k]==v for k,v in info.items() if k!='seconds'),'Independent reconstruction roster mismatch')
    arrays={'features':x.numpy(),'residuals':y.numpy(),'length':h.numpy(),'player_counts':count}; hashes={k:hashlib.sha256(memoryview(np.ascontiguousarray(v)).cast('B')).hexdigest() for k,v in arrays.items()}
    info['fingerprint_reconstruction_seconds']=info.pop('seconds');info['original_feature_generation_seconds_from_log']=132.0
    verify_states()
    paths=[HERE/'train.py',HERE/'product.py',HERE/'test_product.py',HERE/'study.py',UP/'release_data.py',UP/'fit.py',Path(serving.__file__),ROOT/'research/flight_corridor/features.py',ROOT/'research/joint_energy_decoder/scene.py',ROOT/'src/nfl_primary_path_scores.py']
    write_json(dest/'fit.json',dict(protocol_sha256=PROTOCOL,role_sha256=serving.ROLE_SHA,corridor_sha256=serving.HEAD_SHA,normalization_sha256=serving.NORM_SHA,
        published_control_sha256=CONTROL_SHA,training=info,training_tensor_sha256=hashes,training_tensor_shapes={k:list(v.shape) for k,v in arrays.items()},number_of_training_data_copies_on_disk=0,fits=fits,numerical_acceptance=numerical,
        individual_fit_receipts_sha256={a:sha(dest/f'{a}.json') for a in ARMS},code_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},core_affinity=sorted(os.sched_getaffinity(0)),
        recovered=True,original_trainer_sha256=ORIGINAL,original_trainer_log_sha256=sha(OUT/'trainer.log'),
        recovery='Reconstructed tensor fingerprints independently from pinned weekly data. Original in-memory digests were lost on receipt emission. The verified marginal head and per-pass trace match the published reference exactly. No optimizer was invoked during recovery.',recovery_source_sha256=sha(Path(__file__))))
    print('Recovered input fingerprints and fit manifest',hashes,flush=True)

if __name__=='__main__':recover()
