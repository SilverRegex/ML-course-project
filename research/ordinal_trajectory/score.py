"""Lock release-only predictions before raw truth scoring; benchmark the same readout in both arms."""
import importlib.metadata
import json
import os
import resource
import sys
import time
import numpy as np
import pandas as pd
import torch
from ordinal import HERE,ROOT,OUT,PROTOCOL,CACHE_SHA,OrdinalReadout,representation,save_json,sha

sys.path[:0]=[str(ROOT/'research/phase_decoder'),str(ROOT/'research/origin_innovation'),str(ROOT/'scripts'),str(ROOT/'src')]
from model import champion_features
from extract import SourceEncoder,make_plays,observation_fields,load_checkpoint,CHECKPOINT
from extract import REPLAY, REPLAY_SHA, CACHE, RAW
from nfl_champion import ChampionModel
from evaluate_discovery_final import load_inputs,read_raw
import fit_leading_normalization as norm
from analyze_leading import KEYS,paired_game_bootstrap,pooled_rmse,squared_errors

ARMS=('brier','mse')
ORIGIN=ROOT/'runtime/origin_innovation/extraction'


def heads():
    models={}; records={}
    for n in ARMS:
        rec=json.loads((HERE/f'{n}_fit.json').read_text());p=OUT/f'{n}.pt';assert sha(p)==rec['states_sha256']
        state=torch.load(p,weights_only=True,map_location='cpu');assert (state['arm'],state['protocol'],state['cache'])==(n,PROTOCOL,CACHE_SHA)
        m=OrdinalReadout(state['grid']).eval();m.load_state_dict(state['state']);models[n]=m;records[n]=rec
    for k in ['initial_sha256','grid','order_sha256','updates','parameters','representation_train','source_sha256']:
        assert records['brier'][k]==records['mse'][k],k
    return models,records


def benchmark(m,batch,models):
    def embed():return champion_features(m,batch)
    x,_,h=embed()
    methods={'champion_only':embed}
    for n,head in models.items():
        def combined(head=head):
            inputs,base,length=embed();dy,_,i,t=head(inputs,length);return base[i,t]+dy/std
        methods[n+'_head']=lambda head=head:head(x,h)
        methods[n+'_combined']=combined
    std=batch['target_std']; times={n:[] for n in methods}; names=list(methods)
    for rep in range(17):
        for n in names[rep%len(names):]+names[:rep%len(names)]:
            begin=time.perf_counter();methods[n]();duration=(time.perf_counter()-begin)*1000
            if rep>=2:times[n].append(duration)
    return dict(torch_threads=torch.get_num_threads(),plays=len(batch['player_mask']),tracks=len(h),rows=int(h.sum()),warmups=2,repetitions=15,median_p95_ms={n:np.percentile(v,[50,95]).tolist() for n,v in times.items()})


def train_audit(cache,files,origin):
    roster=cache['training']; tracks=[]
    for play in roster.itertuples(index=False):
        info=cache['data'][play.game_play_id]['i_info_df']; ids=info.loc[info.player_to_predict,'nfl_id'].astype('int64')
        tracks.extend((int(play.game_id),int(play.play_id),int(pid)) for pid in ids)
    with np.load(ROOT/'runtime/phase_decoder/training.npz') as z:
        h=z['length']; rr=z['error'][np.arange(48)[None]<h[:,None]]
    meta=pd.DataFrame(np.repeat(tracks,h,axis=0),columns=KEYS[:3]);meta['frame_id']=meta.groupby(KEYS[:3],sort=False).cumcount()+1
    meta[['cached_rx','cached_ry']]=rr;meta=meta.sort_values(KEYS).reset_index(drop=True)
    raw,raw_hashes=read_raw(RAW,roster,files,True)
    p=ORIGIN/'train_features.parquet';assert sha(p)==origin['artifacts'][p.name]
    release=pd.read_parquet(p,columns=KEYS+['week','play_direction','pred_x','pred_y']).sort_values(KEYS).reset_index(drop=True)
    assert len(meta)==498849 and meta[KEYS].equals(raw[KEYS]) and release[KEYS+['week']].equals(raw[KEYS+['week']])
    expected=(raw[['x','y']].to_numpy()-release[['pred_x','pred_y']].to_numpy())*np.where(release.play_direction.eq('left'),-1,1)[:,None]
    diff=float(np.abs(expected-meta[['cached_rx','cached_ry']].to_numpy()).max());assert diff<2e-4,diff
    return dict(rows=len(raw),max_cached_vs_raw_residual_yards=diff,raw_hashes=raw_hashes)


@torch.inference_mode()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL
    torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    start=time.monotonic();cpu=time.process_time();models,records=heads();origin=json.loads((ORIGIN/'manifest.json').read_text())
    ck=load_checkpoint(CHECKPOINT);cache,contract=load_inputs(CACHE,ck['conditions'],norm);files=cache['dataset_files']
    champion=ChampionModel().eval().requires_grad_(False);champion.load_state_dict(ck['state_dict']);encoder=SourceEncoder(contract)
    parts=[]; probs={n:[] for n in ARMS}; monotone={n:0. for n in ARMS}; mass_diff={n:0. for n in ARMS};latency=None
    for week,roster in cache['validation'].groupby('week',sort=True):
        p=RAW/f'input_2023_w{week:02d}.csv';assert sha(p)==origin['raw_sha256'][p.name]
        obs=pd.read_csv(p,usecols=KEYS+['player_to_predict','player_role','play_direction','num_frames_output','x','y'])
        plays=make_plays(obs,roster,{k:observation_fields(cache['data'][k]) for k in roster.game_play_id},int(week))
        for j in range(0,len(plays),64):
            group=plays[j:j+64]; batch=encoder.inputs(group);counts=torch.tensor([len(play.ids) for play in group]);batch['requested_player_mask']=torch.arange(22)[None]<counts[:,None]; batch['forecast_horizon']=torch.tensor([play.horizon for play in group]);batch['target_std']=torch.tensor(encoder.std,dtype=torch.float32)
            x,base,h=champion_features(champion,batch); valid_i,valid_t=torch.where(torch.arange(48)[None]<h[:,None]); direct=base[valid_i,valid_t].double().numpy()*encoder.std+encoder.mean
            ids=np.concatenate([play.ids for play in group]); release=np.concatenate([play.prefix_xy[:,-1] for play in group]); sign=np.repeat([(-1 if play.direction=='left' else 1) for play in group],counts.numpy())[valid_i.numpy()]
            frame=pd.DataFrame(dict(game_id=np.repeat([play.game for play in group],counts.numpy())[valid_i.numpy()],play_id=np.repeat([play.play for play in group],counts.numpy())[valid_i.numpy()],nfl_id=ids[valid_i.numpy()],frame_id=valid_t.numpy()+1,week=int(week),horizon=h[valid_i].numpy(),canonical_sign=sign))
            xy=direct*sign[:,None]+release[valid_i.numpy()];frame[['champion_x','champion_y']]=xy
            for n,head in models.items():
                mean,p,i,t=head(x,h);assert torch.equal(i,valid_i) and torch.equal(t,valid_t)
                monotone[n]=max(monotone[n],p.diff().max().item()); assert p.isfinite().all() and (p>=0).all() and (p<=1).all()
                pdbl=p.double(); masses=torch.cat([1-pdbl[...,:1],-pdbl.diff(),pdbl[...,-1:]],-1); mass_diff[n]=max(mass_diff[n],float((masses@head.atoms.double()-mean).abs().max()))
                assert monotone[n]==0. and mass_diff[n]<4e-6
                probs[n].append(p.numpy());frame[[n+'_x',n+'_y']]=xy+mean.numpy()*sign[:,None]
            parts.append(frame)
            if latency is None:latency=benchmark(champion,batch,models)
        print(f'Week {week} release forecasts ready',flush=True)
    unsorted=pd.concat(parts,ignore_index=True); order=unsorted.sort_values(KEYS).index.to_numpy(); frame=unsorted.iloc[order].reset_index(drop=True)
    dest=OUT/'predictions.parquet';frame.to_parquet(dest,index=False); lock=sha(dest);probfile=OUT/'probabilities.npz'
    probabilities={n:np.concatenate(segments)[order] for n,segments in probs.items()};np.savez_compressed(probfile,**probabilities);plock=sha(probfile)
    print(f'Locked forecasts and probabilities for {len(frame)} rows. Opening raw output CSVs.',flush=True)
    raw,hashes=read_raw(RAW,cache['validation'],files,False);assert not frame.duplicated(KEYS).any() and frame[KEYS+['week']].equals(raw[KEYS+['week']]) and len(frame)==62758 and frame.game_id.nunique()==32
    y=raw[['x','y']].to_numpy();assert sha(REPLAY)==REPLAY_SHA; archive=pd.read_parquet(REPLAY).sort_values(KEYS).reset_index(drop=True);assert archive[KEYS].equals(raw[KEYS]) and np.array_equal(archive[['x','y']],y)
    base=frame[['champion_x','champion_y']].to_numpy(); diff=float(np.abs(base-archive[['pred_x','pred_y']].to_numpy()).max());assert diff<=2e-4
    err=(y-base)*frame.canonical_sign.to_numpy()[:,None];grid=records['brier']['grid']; rep=representation(grid,err);cut=np.asarray(grid['cuts'],np.float32);weights=np.diff(np.asarray(grid['atoms']))/(2*grid['tail_atom_yards']);events=err[...,None]>cut
    brier={n:float(np.mean(((p.astype('float64')-events)**2)@weights)) for n,p in probabilities.items()}; errors={n:squared_errors(frame[[n+'_x',n+'_y']].to_numpy()-y) for n in ['champion',*ARMS]}
    masks={'all':np.ones(len(y),bool),'week17':frame.week==17,'week18':frame.week==18,'horizon_1_8':frame.horizon<=8,'horizon_9_16':frame.horizon.between(9,16),'horizon_17_48':frame.horizon>=17}
    scores={k:{n:pooled_rmse(e[m]) for n,e in errors.items()} for k,m in masks.items()}
    games=pd.DataFrame(errors).assign(game_id=frame.game_id,rows=1).groupby('game_id').sum();games.to_csv(HERE/'games.csv',float_format='%.17g')
    comps={}
    for a,b in [('brier','mse'),('brier','champion'),('mse','champion')]:
        cmp=paired_game_bootstrap(errors[a],errors[b],frame.game_id,resamples=2000,seed=0);cmp['games_won']=int((games[a]<games[b]).sum());comps[a+'_vs_'+b]=cmp
    print('Auditing all cached training residuals against original weekly coordinates.',flush=True)
    audit=train_audit(cache,files,origin);assert sha(dest)==lock and sha(probfile)==plock
    source_paths=[HERE/'fit.py',HERE/'score.py',HERE/'ordinal.py',HERE/'protocol.md',ROOT/'research/phase_decoder/model.py',ROOT/'research/phase_decoder/data.py',ROOT/'research/origin_innovation/extract.py',ROOT/'src/nfl_champion.py',ROOT/'scripts/evaluate_discovery_final.py',ROOT/'scripts/analyze_leading.py',ROOT/'scripts/fit_leading_normalization.py',norm.SOURCE]
    result=dict(protocol_sha256=PROTOCOL,cache_sha256=CACHE_SHA,checkpoint_sha256=sha(CHECKPOINT),archived_prediction_sha256=REPLAY_SHA,normalization_sha256=contract['contract_sha256'],extraction_sha256=sha(ROOT/'research/phase_decoder/extraction.json'),origin_manifest_sha256=sha(ORIGIN/'manifest.json'),training_audit=audit,dev_raw_output_sha256=hashes,dev_raw_input_sha256={p:origin['raw_sha256'][p] for p in ['input_2023_w17.csv','input_2023_w18.csv']},source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_paths},fit_receipt_sha256={n:sha(HERE/f'{n}_fit.json') for n in ARMS},predictions_sha256=lock,probabilities_sha256=plock,game_sse_sha256=sha(HERE/'games.csv'),scores_yards=scores,slice_rows={k:int(m.sum()) for k,m in masks.items()},paired_game_intervals=comps,dev_normalized_ranked_probability_score=brier,representation_train=records['brier']['representation_train'],representation_dev=rep,grid_radius_yards=grid['radius_yards'],tail_atom_yards=grid['tail_atom_yards'],maximum_survival_increase=monotone,max_mass_vs_tail_mean_yards=mass_diff,archive_replay_max_abs_yards=diff,practical_promotion=comps['brier_vs_mse']['ci95_low_yards']>0 and comps['brier_vs_champion']['improvement_yards']>=.005,meets_045=scores['all']['brier']<=.45,latency=latency,score_wall_seconds=time.monotonic()-start,score_cpu_seconds=time.process_time()-cpu,score_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,dependencies={n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','pyarrow']})
    save_json(HERE/'result.json',result);print(json.dumps({k:result[k] for k in ['scores_yards','paired_game_intervals','representation_dev','dev_normalized_ranked_probability_score','latency']}),flush=True)


if __name__=='__main__':main()
