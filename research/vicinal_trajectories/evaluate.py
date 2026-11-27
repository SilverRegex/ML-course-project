"""Reload both decoder EMAs for plain release inference and score sealed weekly forecasts."""
import json
import sys
import time
from pathlib import Path

from study import HERE,OUT,PROTOCOL,ROOT,dump,manifest,np,origins,pd,plays_for,require,setup,sha,torch

sys.path.insert(0,str(HERE.parent/'defender_control_variate'))
from score import predict
from analyze_leading import KEYS,normalize_keys,paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth


def model_for(arm,ck,fit):
    state=ck['state_dict']
    if arm!='champion':
        path=OUT/'fit'/(arm+'.pt');meta=fit['fits'][arm]
        require(sha(path)==meta['state_sha256'],'Wrong fixed decoder checkpoint')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        require(saved['arm']==arm and saved['updates']==meta['updates'] and saved['source_sha256']==origins.CHECKPOINT_SHA and
                saved['protocol_sha256']==PROTOCOL,'Decoder identity mismatch')
        correction=saved['state'];require(sum(v.numel() for v in correction.values())==407362 and
            all(k.startswith(('pred_sequence_layer.','head.model.','head.head_mu.')) and k in state for k in correction),
            'Changed parameters outside decoder')
        state={**state,**correction}
    model=origins.ChampionModel().eval().requires_grad_(False);model.load_state_dict(state,strict=True)
    return model


def main():
    setup();start=time.monotonic();cpu=time.process_time();dest=OUT/'evaluation';dest.mkdir(exist_ok=False)
    fit=json.loads((OUT/'fit/fit.json').read_bytes());require(fit['protocol_sha256']==PROTOCOL and sha(HERE/'study.py')==fit['script_sha256'],'Fit recipe changed')
    ck=origins.load_checkpoint(origins.CHECKPOINT);arms=['champion','native','interpolated']
    models={a:model_for(a,ck,fit) for a in arms};plays,encoder=plays_for('validation',manifest(),ck)
    require({p.week for p in plays}=={17,18} and len(plays)==1559,'Unexpected development roster')
    f=normalize_keys(predict(models,encoder,plays),'final release forecasts')
    fp=dest/'forecasts.parquet';f.to_parquet(fp,index=False);sealed=sha(fp)
    require(not {'x','y','donor'}&set(f.columns) and f.equals(pd.read_parquet(fp)),'Forecast seal failed')
    print(f'Sealed {len(f)} release predictions per arm, SHA-256 {sealed}',flush=True)
    truth,raw_hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    cols=KEYS+['week','player_role','play_direction'];require(f[cols].equals(truth[cols]) and len(truth)==62758 and truth.game_id.nunique()==32,'Raw label/key alignment differs')
    require(sha(origins.REPLAY)==origins.REPLAY_SHA,'Full champion archive changed');ref=normalize_keys(pd.read_parquet(origins.REPLAY),'full source replay')
    require(ref[KEYS].equals(f[KEYS]) and np.array_equal(ref[['x','y']],truth[['x','y']]),'Reference labels or keys differ')
    delta=float(np.abs(ref[['pred_x','pred_y']].to_numpy()-f[['champion_x','champion_y']].to_numpy()).max())
    require(delta<=2e-4,'Source replay differs')
    y=truth[['x','y']].to_numpy();errors={a:squared_errors(f[[a+'_x',a+'_y']].to_numpy()-y) for a in arms}
    late=f.frame_id.gt(10);defender=f.player_role.eq('Defensive Coverage')
    slices=dict(all=np.ones(len(f),bool),week17=f.week.eq(17),week18=f.week.eq(18),defender=defender,receiver=~defender,first_second=~late,
                after_one_second=late,late_defender=late&defender)
    scores={s:{a:pooled_rmse(e[mask]) for a,e in errors.items()} for s,mask in slices.items()}
    require(abs(scores['all']['champion']-.47903334227097266)<=2e-6,'Full champion RMSE mismatch')
    games=pd.DataFrame(dict(game_id=f.game_id,week=f.week,rows=1,**errors)).groupby(['game_id','week']).sum()
    gp=dest/'games.csv';games.to_csv(gp,float_format='%.17g');pairs={}
    for a,b in [('interpolated','native'),('interpolated','champion'),('native','champion')]:
        d=games[b]-games[a];pairs[a+'_vs_'+b]=dict(paired_game_bootstrap(errors[a],errors[b],f.game_id,2000,0),
                            wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
    result=dict(protocol_sha256=PROTOCOL,fit=fit,development_games=32,development_plays=1559,development_rows=len(f),
        full_scores_yards=scores,paired_gains=pairs,slice_rows={k:int(v.sum()) for k,v in slices.items()},
        improvement_above_0_005_vs_native=pairs['interpolated_vs_native']['improvement_yards']>=.005,
        gain_ge_0_005_vs_champion=pairs['interpolated_vs_champion']['improvement_yards']>=.005,meets_point45=scores['all']['interpolated']<=.45,
        raw_sha256=raw_hashes,full_replay_max_coordinate_difference_yards=delta,forecasts_sha256=sealed,game_sums_sha256=sha(gp),
        score_script_sha256=sha(Path(__file__)),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)
    dump(dest/'result.json',result);print(json.dumps(dict(scores=scores['all'],paired=pairs)),flush=True)


if __name__=='__main__':main()
