"""Run the pinned original readouts on each frozen backbone, then seal single-play forecasts."""
import argparse
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ENERGY=ROOT/'research/role_corridor_energy'
sys.path[:0]=[str(ROOT),str(HERE/'release'),str(ENERGY),str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'research/role_corridor'),str(ROOT/'research/flight_corridor')]
historical=HERE/'release'/('seed'+sys.argv[2] if __name__=='__main__' else 'seed0')
sys.path[:0]=[str(historical/'src'),str(historical/'scripts')]
import nfl_role_decomposition, nfl_reference_predict, fit_leading_normalization, nfl_exploration_common
import release_data as data
from research.role_corridor_energy import fit as energy_fit
import features
import run as corridor
import proposals
from nfl_reference_predict import ReferencePredictor
from nfl_route_history import FEATURES,landmark_histories
from research.role_energy_serving import predictor as energy_serving
from research.seed_objective_ensemble.replay import request,seal
from admission import long_encode

PINS={'research/role_corridor_energy/release_data.py':'ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1',
      'research/role_corridor_energy/fit.py':'61d04ad96b60f63eeb4918777a4c445f72c51f5670185cabc4444551536c34ca',
      'research/role_energy_serving/predictor.py':'9d12ccdda00b7eba28a8bc604c6aa995aa489368006fa5cc974e95fdde6b2bb9',
      'research/role_corridor_serving/predictor.py':data.SERVING,'research/joint_energy_decoder/scene.py':data.HEAD_CODE,
      'src/nfl_primary_path_scores.py':data.PRIMITIVE,'research/role_corridor_energy/protocol.md':data.PROTOCOL,
      'research/flight_corridor/run.py':'739c801ae93ef9a922f1aaf163f08672e81332474a08021742db619f29a7d4ac',
      'research/flight_corridor/features.py':'274eeb13c8e563d7ac8d26fdfcfe0c75866395b1c932839067dc114afc03fe0c',
      'research/role_corridor/proposals.py':'c36eea15a03eeff7cc7fae7de02fa9b68821e6c46d227101a49966b37288fdbb',
      'research/origin_innovation/extract.py':'0e7640bdcfcd5df5d8d9b446db8ed85db044a3ee93b7668b58beae74ae2c5f6f',
      'research/episodic_release_adapter/predict.py':'b7b0a5c7d6509f59ee640a353a7dcfaae6890c15f2ee0727ebac2b3e040840d5'}
KEY=data.KEYS
EXTRACT=ROOT/'runtime/origin_innovation/extraction'
RECIPE='f03146e81d6311caac6df50250ee3d3871e529b6bfd8b3a1755d0731e8c66f85'


def read(path): return json.loads(path.read_bytes())
def write(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def bind(seed,fixture):
    release=read(HERE/'release/seal.json'); baseline=release['native'][seed]
    assert sha(Path(energy_fit.__file__))==PINS['research/role_corridor_energy/fit.py']
    assert sha(Path(sys.modules[landmark_histories.__module__].__file__))==release['files']['nfl_route_history.py']
    assert sha(Path(sys.modules[long_encode.__module__].__file__))==release['files']['admission.py']
    assert sha(HERE/'release/nfl_route_history.py')==release['files']['nfl_route_history.py']
    assert sha(HERE/'release/admission.py')==release['files']['admission.py']
    for name in ('src/nfl_role_decomposition.py','src/nfl_champion.py','src/nfl_champion_context.py','src/nfl_exploration_common.py','src/nfl_reference_predict.py','scripts/fit_leading_normalization.py'):
        module=sys.modules[Path(name).stem];assert sha(Path(module.__file__))==baseline['identity']['source_sha256'][name],name
    assert all(sha(ROOT/name)==value for name,value in PINS.items())
    if fixture:
        path=ROOT/baseline['native'];check=baseline['sha256'];out=HERE/'native_fixture';assert seed==0
    else:
        folder=HERE/f'runs/full_cuda_{seed}';receipt=read(folder/'complete.json');assert receipt['epoch']==120 and receipt['cumulative_updates']==23520 and receipt['release']==sha(HERE/'release/seal.json')
        path=folder/'final.pt';check=receipt['final_sha256'];out=HERE/f'heads/seed{seed}'
    assert sha(path)==check
    ck=data.serving.load_pinned(path,check)
    assert (ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],ck['controls'],ck['conditions']['arguments']['seed'])==('discovery_role_decomposition',120,'ema','fixed_final_pass',{'mode':'role'},seed)
    assert ck['conditions']['normalization']['contract_sha256']==data.serving.NORM_SHA
    out.mkdir(exist_ok=True,parents=True)
    return SimpleNamespace(role=path,check=check,out=out,ck=ck,fixture=fixture,seed=seed)


def isolate(ctx,stage):
    blocked=[ROOT/'data/cache/leading_reference/data.pkl',ROOT/'research/role_corridor/forecasts.parquet',*(ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18))]
    weeks=range(1,17) if stage!='predict' else (17,18)
    files=[ROOT/f'data/raw/train/{kind}_2023_w{week:02d}.csv' for week in weeks for kind in (('input','output') if stage!='predict' else ('input',))]
    allowed=[ctx.out,ctx.role,data.SPLIT,data.MANIFEST,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo'),*[ROOT/name for name in PINS],ROOT/'src/nfl_role_decomposition.py',*files]
    if stage=='energy': allowed.append(ROOT/'research/joint_energy_decoder/result.json')
    if stage=='corridor': allowed.extend([EXTRACT/'manifest.json',EXTRACT/'train_labels.parquet',proposals.origins.norm.SOURCE])
    if stage!='predict': blocked.append(ROOT/'data/raw/train/input_2023_w17.csv')
    abi=seal(allowed)
    for path in blocked:
        try: path.open('rb').close()
        except PermissionError: continue
        raise RuntimeError('Forbidden read possible: '+str(path))
    return dict(abi=abi,blocked=[str(path.relative_to(ROOT)) for path in blocked],weeks=list(weeks))


def fit_corridor(ctx):
    norm=ctx.ck['conditions']['normalization'];encoder=proposals.origins.SourceEncoder(norm)
    proposals.MODEL=data.serving.RoleDecompositionModel(hidden_dim=256,mode='role').eval().requires_grad_(False)
    proposals.MODEL.load_state_dict(ctx.ck['state_dict'],strict=True);proposals.ENCODER=encoder
    native_inputs=encoder.inputs
    def clock_inputs(plays):
        batch=native_inputs(plays)
        for index,play in enumerate(plays):
            receiver,=np.flatnonzero(play.info.player_role.eq('Targeted Receiver'))
            offsets=landmark_histories(play.history[...,:2],play.ball,receiver,[norm['feature_mean'][k] for k in FEATURES],[norm['feature_std'][k] for k in FEATURES])
            batch['dynamic'][index,...,4:8]=torch.from_numpy(offsets[...,:4])
        return batch
    if not ctx.fixture:encoder.inputs=clock_inputs
    restriction=isolate(ctx,'corridor');frame,files=data.roster('training');parts=[]
    for week,group in frame.groupby('week'):
        raw=data.raw_table('input',week,group,files)
        _,safe=ReferencePredictor._build_data(SimpleNamespace(reference=encoder.reference),raw)
        obs={k:proposals.origins.observation_fields(v) for k,v in safe.items()};del safe
        part=proposals.week_rows(week,group,obs,files[f'data/raw/train/input_2023_w{week:02d}.csv']);parts.append(part)
        print(f'week {week}: {len(group)} original training releases, {len(part)} rows',flush=True)
    frame=proposals.normalize_keys(pd.concat(parts,ignore_index=True),'training proposals'); assert len(frame)==498849 and frame.game_id.nunique()==240
    dest=ctx.out/'train_features.parquet';frame.to_parquet(dest,index=False);del frame,parts;gc.collect()
    assert sha(EXTRACT/'manifest.json')==corridor.MANIFEST
    manifest=read(EXTRACT/'manifest.json');manifest['artifacts'][dest.name]=sha(dest)
    features.EXTRACT=ctx.out;corridor.OUT=ctx.out;corridor.PROTOCOL=RECIPE
    split=features.load_split('train',manifest);target=corridor.labels(split,'train',manifest);fitted=corridor.fit(split,target,'moving')
    assert (fitted['parameters'],fitted['inputs'],fitted['updates'])==(1026,29,1932)
    write(ctx.out/'corridor.json',dict(fit=fitted,train_proposals=manifest['artifacts'][dest.name],role=ctx.check,restriction=restriction,seed=ctx.seed))


def configure_serving(ctx):
    moving=ctx.out/'moving.pt';receipt=read(ctx.out/'corridor.json');assert receipt['role']==ctx.check and sha(moving)==receipt['fit']['state_sha256']
    serving=data.serving;serving.ROLE_PATH,serving.ROLE_SHA=ctx.role,ctx.check;serving.HEAD_PATH,serving.HEAD_SHA=moving,sha(moving)
    serving.RoleCorridorPredictor=partial(serving.RoleCorridorPredictor,role_path=ctx.role,readout_path=moving)
    if not ctx.fixture: serving.encode=partial(long_encode,serving.encode)
    return moving


def fit_energy(ctx):
    configure_serving(ctx);energy_fit.ARMS=('player_energy',)
    restriction=isolate(ctx,'energy');energy_fit.fit(ctx.out/'energy');write(ctx.out/'energy_restriction.json',restriction)


def forecast(ctx):
    moving=configure_serving(ctx);energy=ctx.out/'energy/player_energy.pt';energy_sha=read(ctx.out/'energy/fit.json')['fits']['player_energy']['checkpoint_sha256'];assert sha(energy)==energy_sha
    energy_serving.ENERGY_SHA=energy_sha
    serving=data.serving
    serving.RoleCorridorPredictor=serving.RoleCorridorPredictor.func
    model=energy_serving.RoleEnergyPredictor(ctx.role,moving,energy);capture=[];original=serving.correct
    def capture_role(play,proposal,weights):
        capture.append(proposal.reshape(-1,2)[play.take]);return original(play,proposal,weights)
    serving.correct=capture_role
    dest=ctx.out/'release';dest.mkdir(exist_ok=False);restriction=isolate(ctx,'predict');frame,files=data.roster('validation');parts=[];rng=np.random.default_rng(764)
    for week,group in frame.groupby('week'):
        raw=data.raw_table('input',week,group,files)
        for (game,play),obs in raw.groupby(KEY[:2],sort=True):
            req,hist=request(game,play,obs,rng);result=model.forecast(req,hist);assert len(capture)==1
            part=req.assign(week=week);part[['role_x','role_y']]=capture.pop();part[['moving_x','moving_y']]=result.native;part[['energy_x','energy_y']]=result.coordinates.to_numpy();parts.append(part)
        print(f'week {week}: {len(group)} single-play raw release calls',flush=True)
    points=pd.concat(parts,ignore_index=True).sort_values(KEY,ignore_index=True)
    assert len(parts)==1559 and len(points)==62758 and not points.duplicated(KEY).any() and np.isfinite(points.to_numpy()).all()
    path=dest/'points.parquet';points.to_parquet(path,index=False);path.chmod(0o444)
    write(dest/'seal.json',dict(role=ctx.check,moving=sha(moving),energy=energy_sha,points=sha(path),plays=len(parts),rows=len(points),restriction=restriction,**ctx.binding))
    (dest/'seal.json').chmod(0o444)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('corridor','energy','predict'));parser.add_argument('seed',type=int,choices=(0,1));parser.add_argument('--native-fixture',action='store_true');cli=parser.parse_args()
    if not cli.native_fixture:
        from lock_readouts import check
        check()
    cpus=sorted(os.sched_getaffinity(0));offset=4*cli.seed;os.sched_setaffinity(0,cpus[offset:offset+4]);assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    torch.use_deterministic_algorithms(True)
    if cli.stage!='energy':torch.set_num_threads(2 if cli.stage=='corridor' else 1);torch.set_num_interop_threads(1)
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=.0005)
    ctx=bind(cli.seed,cli.native_fixture);ctx.binding=dict(implementation=sha(Path(__file__)),release=sha(HERE/'release/seal.json'),seed=cli.seed)
    {'corridor':fit_corridor,'energy':fit_energy,'predict':forecast}[cli.stage](ctx)


if __name__=='__main__':main()
