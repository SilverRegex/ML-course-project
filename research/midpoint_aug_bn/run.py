"""Paired augmented-distribution BatchNorm recalibration on fixed champion weights."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler, default_collate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('src', 'scripts')]
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
from benchmark_leading import stationary_data
from evaluate_discovery_final import file_hash, load_inputs, read_raw, KEYS
import fit_leading_normalization as norm
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate

PROTOCOL = '14b0ddefc157292a0b8029a0a8ab0b05ca4ae406b2551b2b1533cf02c382557b'
SOURCES = {
    'midpoint': ('runtime/weight_interpolation/midpoint/model.pt', '957f38f7ecaf11bfa1a7dcfdbe11b64049f3cc9b91b3ecba9e85773849548f4a'),
    'huber': ('runtime/role_priority/champion_huber_final.pt', '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'),
}
OBS = ('dynamic', 'static', 'player_mask')
THREADS = 6


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pass_order(n):
    # Match the generator consumption of DataLoader(shuffle=True, num_workers=2,
    # persistent_workers=False) at each iteration, without fetching past plays.
    gen = torch.Generator().manual_seed(0)
    sampler = RandomSampler(range(n), generator=gen)
    for _ in range(120):
        torch.empty((), dtype=torch.int64).random_(generator=gen)  # iterator base_seed
        order = list(sampler)
    check(sorted(order) == list(range(n)), 'Pass sampler did not cover every play once')
    return order


def collate_train(samples):
    return default_collate([{k: sample[k] for k in (*OBS, 'forecast_shift', 'index')} for sample in samples])


class Collector:
    def __init__(self, source):
        self.model = ChampionModel().eval().requires_grad_(False)
        self.model.load_state_dict(source, strict=True)
        self.layers = {k: m for k, m in self.model.named_modules() if isinstance(m, torch.nn.BatchNorm1d)}
        self.moments, self.calls = {}, Counter()
        self.handles = ExitStack()
        self.seconds = 0.
        for name, layer in self.layers.items():
            layer.train()
            layer.track_running_stats = False  # Use batch statistics, preserve counters.
            self.handles.callback(layer.register_forward_pre_hook(self.hook(name)).remove)
        check(all(isinstance(m, torch.nn.BatchNorm1d) or not m.training for m in self.model.modules()),
              'Unexpected non-BatchNorm module in training mode')

    def hook(self, name):
        def collect(module, args):
            x = args[0]
            check(x.ndim in (2, 3), 'Unsupported activation rank')
            var, mean = torch.var_mean(x, dim=(0, 2) if x.ndim == 3 else 0, correction=0)
            mean, var = mean.double(), var.double()
            n = x.numel() // x.shape[1]
            if name in self.moments:
                a, old_mean, old_m2 = self.moments[name]
                delta = mean - old_mean
                self.moments[name] = (a+n, old_mean+delta*(n/(a+n)), old_m2+n*var+delta.square()*(a*n/(a+n)))
            else:
                self.moments[name] = (n, mean, n*var)
            self.calls[name] += 1
        return collect

    @torch.inference_mode()
    def observe(self, batch):
        started = time.monotonic()
        self.model(batch)
        self.seconds += time.monotonic() - started

    def finish(self, batches, source):
        self.handles.close()
        self.model.eval()
        buffers = {}
        for name, layer in self.layers.items():
            layer.track_running_stats = True
            check(self.calls[name] == batches, 'Incomplete BN exposure: ' + name)
            n, mean, m2 = self.moments[name]
            for suffix, original, value in [('running_mean',layer.running_mean,mean), ('running_var',layer.running_var,m2/n)]:
                check(torch.isfinite(value).all() and (suffix != 'running_var' or (value >= 0).all()), 'Invalid moments')
                original.copy_(value)
                buffers[f'{name}.{suffix}'] = original.clone()
        changed = {k for k,v in self.model.state_dict().items() if not torch.equal(v,source[k])}
        check(changed and changed <= buffers.keys(), 'Changed weights or counters')
        return buffers, dict(forward_wall_seconds=self.seconds, changed_tensors=sorted(changed),
                             pooled_entries_per_channel={k:v[0] for k,v in self.moments.items()})


def compare(errors, truth, output):
    table = pd.DataFrame({'game_id':truth.game_id,'rows':1,**errors}).groupby('game_id',sort=True).sum()
    table.to_csv(output/'games.csv',float_format='%.17g')
    pairs = [('midpoint_calibrated','huber_source'),('midpoint_calibrated','midpoint_source'),
             ('midpoint_calibrated','huber_calibrated'),('huber_calibrated','huber_source')]
    intervals = {}
    for arm,ref in pairs:
        intervals[f'{arm}_over_{ref}'] = dict(paired_game_bootstrap(errors[arm],errors[ref],truth.game_id,resamples=2000,seed=0),
                                               games_improved=int((table[arm]<table[ref]).sum()))
    draws = np.random.default_rng(0).integers(0,len(table),size=(2000,len(table)))
    def scores(k):
        return np.sqrt(table[k].to_numpy()[draws].sum(1)/(2*table.rows.to_numpy()[draws].sum(1)))
    diff = (scores('midpoint_source')-scores('midpoint_calibrated'))-(scores('huber_source')-scores('huber_calibrated'))
    interaction = (intervals['midpoint_calibrated_over_midpoint_source']['improvement_yards']
                   - intervals['huber_calibrated_over_huber_source']['improvement_yards'])
    return intervals, dict(midpoint_minus_huber_calibration_gain_yards=interaction,
                           ci95_yards=np.quantile(diff,[.025,.975]).tolist())


def run(output):
    started = time.monotonic()
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and file_hash(HERE/'protocol.md') == PROTOCOL, 'Execution/protocol mismatch')
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    checkpoints = {}
    for name,(path,sha) in SOURCES.items():
        check(file_hash(ROOT/path) == sha, 'Wrong checkpoint: '+name)
        checkpoints[name] = torch.load(ROOT/path,map_location='cpu',weights_only=True)
    midpoint, huber = checkpoints['midpoint'], checkpoints['huber']
    cond = huber['conditions']
    check(midpoint['coefficients']==[.5,.5] and midpoint['source_checkpoint_sha256']['champion_temporal_huber']==SOURCES['huber'][1]
          and midpoint['normalization']==cond['normalization'] and huber['epoch']==120 and huber['model_kind']=='ema', 'Wrong source pair')
    for k in ('src/nfl_champion.py','src/nfl_leading_dataset.py','src/nfl_reference_predict.py','scripts/fit_leading_normalization.py'):
        check(file_hash(ROOT/k) == cond['source_sha256'][k], 'Archived dependency differs: '+k)
    check(hashlib.sha256(inspect.getsource(evaluate).encode()).hexdigest() == '4047ef25e8d9872cd892c2f063f1ff3f0b5c43204385ed094d66a1210a8ca336', 'Evaluator changed')
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',cond,norm)
    ref,cfg=_load_reference(norm.SOURCE)
    ref=norm.apply_normalization(ref,contract)
    train=cache['training']; dev=cache['validation']
    check(len(train)==12544 and train.game_play_id.is_unique and set(train.week)==set(range(1,17)) and set(dev.week)=={17,18}, 'Training/validation split')
    check(set(train.game_id).isdisjoint(dev.game_id) and cfg.frame_shift_rate==.675, 'Augmentation or split mismatch')
    split_sha=hashlib.sha256((json.dumps({k:cache[k].to_dict('records') for k in ('training','validation')},indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    frozen_replay=json.loads((ROOT/'runtime/weight_interpolation/huber_final_evaluation.json').read_bytes())
    check(frozen_replay['run_split_sha256']==split_sha and frozen_replay['checkpoint_sha256']==SOURCES['huber'][1], 'Unverified training row order')
    train_ds=LeadingPlayDataset(ref,cfg,train,stationary_data(train,cache['data']),train=True,seed=0)
    train_ds.epoch=120
    order=pass_order(len(train)); order_sha=hashlib.sha256(np.asarray(order,dtype='<i8').tobytes()).hexdigest()
    dl=DataLoader(train_ds,batch_size=64,sampler=order,num_workers=2,collate_fn=collate_train)
    output.mkdir(parents=True,exist_ok=False)
    models={k:Collector(v['state_dict']) for k,v in checkpoints.items()}
    shifts=Counter(); observed=[]; data_digest=hashlib.sha256(); calibration_start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2,initializer=torch.set_num_threads,initargs=(THREADS,)) as workers:
        for i,b in enumerate(dl,1):
            observations={k:b[k] for k in OBS}
            observed.extend(b['index'].tolist()); shifts.update(b['forecast_shift'].tolist())
            for k in OBS:
                data_digest.update(observations[k].numpy().tobytes())
            calls=[workers.submit(m.observe, observations) for m in models.values()]
            for c in calls: c.result()
            if i==1 or i%10==0 or i==len(dl):
                print(f'{i}/{len(dl)} matched augmented batches, {time.monotonic()-calibration_start:.1f}s',flush=True)
    check(observed==order and 0<shifts[0]<12544 and len(dl)==196, 'Incorrect exposure')
    calibration_elapsed=time.monotonic()-calibration_start
    details={};calibrated={}
    for name,collector in models.items():
        calibrated[name], details[name]=collector.finish(len(dl),checkpoints[name]['state_dict'])
        artifact=output/(name+'_bn.pt');torch.save(calibrated[name],artifact);details[name]['buffer_sha256']=file_hash(artifact)
    print('Calibration complete; beginning frozen development scoring.',flush=True)
    val_ds=LeadingPlayDataset(ref,cfg,dev,cache['data'],train=False)
    # Evaluation and scoring stay independent of training calibration.
    val_dl=DataLoader(val_ds,batch_size=64,num_workers=2,collate_fn=leading_collate)
    truth,raw_sha=read_raw(ROOT/'data/raw/train',dev,cond['cache_manifest']['dataset_files'],False)
    check(len(truth)==62758 and len(dev)==1559 and truth.game_id.nunique()==32,'Incomplete raw truth')
    y=truth[['x','y']].to_numpy(dtype=np.float64);scores={};errors={}; replay_seconds={}
    predictions=truth.copy()
    for name,m in models.items():
        state=checkpoints[name]['state_dict']
        for kind in ('source','calibrated'):
            label=f'{name}_{kind}'; t=time.monotonic()
            m.model.load_state_dict(state if kind=='source' else {**state,**calibrated[name]},strict=True)
            trainer_score,frame=evaluate(m.model,val_dl,val_ds,torch.device('cpu'))
            for k in KEYS: frame[k]=frame[k].astype('int64')
            frame=frame.sort_values(KEYS).reset_index(drop=True)
            check(frame[KEYS].equals(truth[KEYS]) and np.array_equal(frame[['x','y']],y),'Raw row or label mismatch')
            xy=frame[['pred_x','pred_y']].to_numpy(dtype=np.float64)
            for j,k in enumerate(('x','y')): predictions[label+'_'+k]=xy[:,j]
            errors[label]=squared_errors(xy-y); scores[label]=pooled_rmse(errors[label]); replay_seconds[label]=time.monotonic()-t
            check(abs(scores[label]-trainer_score)<1e-12,'Raw RMSE mismatch')
            if kind=='source':
                parent = ROOT/('runtime/weight_interpolation/midpoint/predictions.parquet' if name=='midpoint' else 'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet')
                previous=pd.read_parquet(parent)
                for k in KEYS:previous[k]=previous[k].astype('int64')
                previous=previous.sort_values(KEYS).reset_index(drop=True)
                check(previous[KEYS].equals(truth[KEYS]) and np.array_equal(previous[['x','y']],y),'Baseline replay keys/labels')
                delta=float(np.abs(xy-previous[['pred_x','pred_y']].to_numpy()).max())
                check(delta<=2e-4,'Baseline CPU replay drift')
                details[name].update(source_replay_max_coordinate_difference_yards=delta,source_parquet_sha256=file_hash(parent))
            print(label,scores[label],flush=True)
    predictions.to_parquet(output/'predictions.parquet',index=False)
    intervals,interaction=compare(errors,truth,output)
    result=dict(protocol_sha256=PROTOCOL,script_sha256=file_hash(Path(__file__)),software={'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__},
        source_checkpoints=SOURCES, split_sha256=split_sha, cache_sha256=cond['cache_sha256'],normalization_sha256=contract['contract_sha256'],raw_sha256=raw_sha,
        resources=dict(cpu_only=True,threads_per_model=THREADS,models_parallel=2,loader_workers=2),
        calibration=dict(seed=0,pass_number=120,batch_size=64,batches=len(dl),plays=len(train),shift_counts=dict(sorted(shifts.items())),
                         augmented_input_sha256=data_digest.hexdigest(),index_order_sha256=order_sha,paired_wall_seconds=calibration_elapsed,
                         augmentation={k:cfg[k] for k in ('frame_shift_rate','max_shift_size','angle_uni_rate','angle_std_rate','angle_std','flipud_rate','x_bias_std','y_bias_std')},models=details),
        validation=dict(weeks=[17,18],plays=len(dev),games=32,player_frames=len(truth),scored_coordinates=2*len(truth),replay_seconds=replay_seconds),
        pooled_coordinate_rmse_yards=scores,paired_whole_game_intervals=intervals,paired_gain_interaction=interaction,
        meets_practical_gain_vs_original_huber=intervals['midpoint_calibrated_over_huber_source']['improvement_yards']>=.005,
        total_wall_seconds=time.monotonic()-started,predictions_sha256=file_hash(output/'predictions.parquet'),games_sha256=file_hash(output/'games.csv'))
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('PASS',scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'artifacts')
    run(parser.parse_args().output)
