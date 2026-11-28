"""Regenerate all four members from observation-only native releases before scoring."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet
import torch

from fit import (ARMS, GAUSSIAN_SHA, HERE, PROTO, ROOT, FlightRegimeExperts, check, configure, dump, gaussian,
                 native_outputs, native_states, rd, read, sha, source_hashes, tensor_hash)
from research.role_energy_serving.predictor import ENERGY_SHA, RoleEnergyPredictor
from research.seed_objective_ensemble.replay import seal

ARCHIVE = ROOT/'runtime/objective_transport/forecasts.parquet'
REFERENCE = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def fits(root):
    rows = {}; paired = []
    for arm, card in ARMS.items():
        run = root/arm; rec = read(run/'fit.json'); launch = read(run/'launch.json')
        check(rec['launch_sha256']==sha(run/'launch.json') and rec['final_sha256']==sha(run/'experts.pt')
              and launch['sources']==source_hashes() and launch['arm']==rec['arm']==arm and launch['local_gpu']==card
              and launch['parent']==GAUSSIAN_SHA and launch['protocol']==PROTO and rec['updates']==392
              and rec['unchanged_parent_sha256']==launch['parent_tensor_sha256'], 'Incomplete or changed '+arm)
        paired.append((launch['initial_sha256'],rec['unchanged_parent_sha256'],rec['parameters'],launch['seed'],
                       [{name:entry[name] for name in ('data_sha256','original_rows','augmented_rows','shifted_plays','updates')}
                        for entry in rec['passes']]))
        rows[arm] = rec
    check(paired[0]==paired[1], 'Both fits must have identical initial tensors, budgets, data and augmentation')
    return rows


@torch.inference_mode()
def forecast(group, week, parent, norm, adapters, role):
    native = [rd.serving.encode(play,norm) for _,_,play in group]
    observations = {name:torch.cat([item[name] for item in native]).cuda() for name in native[0]}
    horizon = observations['forecast_horizon']; shift = torch.zeros_like(horizon)
    check((observations['static'][:,:,5] == -1).all(), 'Raw replay must be at true release')
    states = native_states(parent,observations); predictions = {'original':native_outputs(parent,states)['mean'].cpu().numpy()}
    for arm, adapter in adapters.items():
        preds = native_outputs(parent,adapter(states,horizon,shift)); predictions[arm] = preds['mean'].cpu().numpy()
    integrated = rd.integrated_batch(role.corridor,group,week)
    features = torch.zeros(len(group),22,269); length = torch.zeros(len(group),22,dtype=torch.long)
    for index, record in enumerate(integrated):
        count = record.inputs.targets; length[index,:count] = record.inputs.horizon
        features[index,:count] = torch.from_numpy(record.features)
    paths, logits, _ = role.energy(features,length); correction=rd.expectation(paths,logits).numpy()
    rows = []
    for index, (game, play_id, play) in enumerate(group):
        record = integrated[index]; count, steps = play.targets, play.horizon; sign = -1 if play.left else 1
        check((record.game,record.play)==(game,play_id) and horizon[index].item()==steps, 'Mismatched release')
        role_xy = record.native + sign*correction[index,:count,:steps]
        entries = dict(game_id=game,play_id=play_id,nfl_id=np.repeat(play.ids[:count],steps),
                       frame_id=np.tile(np.arange(1,steps+1),count),week=week,horizon=steps)
        entries['role_energy_x'],entries['role_energy_y'] = role_xy.reshape(-1,2).T
        for name, normalized in predictions.items():
            physical = play.release[:count,None,:]+sign*(normalized[index,:count,:steps].astype(float)*role.corridor.std+role.corridor.mean)
            entries[name+'_x'], entries[name+'_y'] = physical.reshape(-1,2).T
            entries['pair_'+name+'_x'], entries['pair_'+name+'_y'] = (.5*(physical+role_xy)).reshape(-1,2).T
        rows.append(pd.DataFrame(entries))
    return rows


def replay(root):
    check(root.resolve().is_relative_to(HERE), 'Outputs must be local'); start = time.monotonic(); launch = configure('7')
    models=fits(root); parent,norm=gaussian(); parent.cuda(); adapters={}; tokens={}
    for arm, receipt in models.items():
        check(tensor_hash(parent)==receipt['unchanged_parent_sha256'], 'Different parent at replay')
        run=root/arm; tokens[arm]=sha(run/'fit.json'); ck=rd.serving.load_pinned(run/'experts.pt',receipt['final_sha256'])
        check((ck['arm'],ck['seed'],ck['protocol'],ck['parent'])==(arm,0,PROTO,GAUSSIAN_SHA),'Wrong adapter metadata')
        model=FlightRegimeExperts(arm=='routed'); model.load_state_dict(ck['weights'],strict=True); adapters[arm]=model.cuda().eval()
    role=RoleEnergyPredictor(); check(norm==role.corridor.norm,'Different normalization between frozen members')
    roster,hashes=rd.roster('validation'); relative=[f'data/raw/train/input_2023_w{week}.csv' for week in (17,18)]
    raw_hashes={name:hashes[name] for name in relative}
    deps=[Path(__file__), Path(rd.__file__), Path(rd.serving.__file__), ROOT/'research/role_energy_serving/predictor.py',
          ROOT/'research/joint_energy_decoder/scene.py', ROOT/'research/flight_corridor/features.py',
          ROOT/'research/episodic_release_adapter/predict.py', ROOT/'src/nfl_role_decomposition.py']
    code={str(path.relative_to(ROOT)):sha(path) for path in deps}
    dest=root/'replay'; dest.mkdir(exist_ok=False)
    permitted=[ROOT/name for name in relative]+[dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),
              Path('/usr/share/zoneinfo'),Path('/sys'),Path('/proc/cpuinfo'),Path('/usr/local/cuda')]
    permitted += [path for path in Path('/dev').glob('nvidia*')]
    abi=seal(permitted); denied=[]
    for path in [ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17,18)]+[ARCHIVE,rd.ARCHIVE,ROOT/'data/cache/leading_reference/data.pkl']:
        try:
            with path.open('rb') as stream: stream.read(1)
        except PermissionError:
            denied.append(str(path.relative_to(ROOT)))
        else: raise RuntimeError('Unsealed replay: '+str(path))
    frames=[]; plays=0
    for week,week_plays in roster.groupby('week'):
        raw=rd.raw_table('input',week,week_plays,hashes); chunk=[]
        for item in rd.observed_plays(raw,week_plays):
            chunk.append(item)
            if len(chunk)==32:
                frames.extend(forecast(chunk,week,parent,norm,adapters,role)); plays+=len(chunk); chunk=[]
                if plays%256==0: print('Raw plays:',plays,'/1559',flush=True)
        if chunk: frames.extend(forecast(chunk,week,parent,norm,adapters,role)); plays+=len(chunk)
        print('Week complete:',week,'total plays:',plays,flush=True)
    table=pd.concat(frames,ignore_index=True).sort_values(rd.KEYS,ignore_index=True)
    check((len(table),plays,table.game_id.nunique())==(62758,1559,32) and not table.duplicated(rd.KEYS).any()
          and np.isfinite(table.to_numpy()).all(),'Invalid sealed forecasts')
    path=dest/'forecasts.parquet'; table.to_parquet(path,index=False)
    dump(dest/'seal.json',dict(launch=launch, protocol=PROTO, sources=code, fits_sha256=tokens, raw_sha256=raw_hashes,
              weights=dict(gaussian=GAUSSIAN_SHA,role=rd.serving.ROLE_SHA,corridor=rd.serving.HEAD_SHA,energy=ENERGY_SHA,
                           **{arm:row['final_sha256'] for arm,row in models.items()}), landlock_abi=abi, denied=denied,
              rows=len(table),plays=plays,games=32,forecast_sha256=sha(path),seconds=time.monotonic()-start))
    print('Sealed',len(table),'original release forecasts.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);replay(parser.parse_args().root)
