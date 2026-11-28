import numpy as np
import pandas as pd
import torch

from common import CACHE,CACHE_SHA,HOME,NORM,PROJECT,RUN,check,check_freeze,read,sha,write
from model import ARMS,FilterChampion,FilterDataset,histories
from nfl_leading_dataset import reference_rows
from nfl_route_history import FEATURES
import evaluate_discovery_final as raw_eval
import fit_leading_normalization as normalize

from research.role_corridor_energy import release_data as release

release.ROOT=PROJECT
release.SPLIT=CACHE/'split.json'
release.MANIFEST=CACHE/'manifest.json'
KEYS=release.KEYS
OBS=('dynamic','static','player_mask','history_mask','bands')


@torch.inference_mode()
def predict(models,roster,norm):
    files={record['path']:record['sha256'] for record in read(CACHE/'manifest.json')['dataset_files']}
    center,scale=[np.array([norm[key][name] for name in FEATURES]) for key in ('feature_mean','feature_std')]
    mean,std=[np.array([norm[key][name] for name in ('dx','dy')]) for key in ('target_mean','target_std')]
    tables=[]
    for week,group in roster.astype({'game_id':'int64','play_id':'int64'}).groupby('week'):
        raw=release.raw_table('input',week,group,files)
        scenes=list(release.observed_plays(raw,group))
        for start in range(0,len(scenes),32):
            chunk=scenes[start:start+32];encoded=[]
            for _,_,play in chunk:
                sample=release.serving.encode(play,norm);receiver,=np.flatnonzero(play.roles=='Targeted Receiver')
                sample['bands']=torch.from_numpy(histories(play.motion[...,:2],play.ball,receiver,center,scale))[None];encoded.append(sample)
            batch={name:torch.cat([sample[name] for sample in encoded]) for name in OBS}
            preds={name:model(batch)['mean'].double().numpy() for name,model in models.items()}
            for index,(game,play_id,play) in enumerate(chunk):
                count,horizon=play.targets,play.horizon
                row=dict(game_id=game,play_id=play_id,nfl_id=np.repeat(play.ids[:count],horizon),frame_id=np.tile(np.arange(1,horizon+1),count),week=week,
                         player_role=np.repeat(play.roles[:count],horizon),history=play.motion.shape[1])
                for name,prediction in preds.items():
                    xy=play.release[:count,None,:]+(1-2*int(play.left))*(prediction[index,:count,:horizon]*std+mean)
                    row[name+'_x'],row[name+'_y']=xy.reshape(-1,2).T
                tables.append(pd.DataFrame(row))
    return pd.concat(tables,ignore_index=True).sort_values(KEYS,ignore_index=True)


@torch.inference_mode()
def gate_replay(model,cache,reference,settings,norm):
    val=cache['validation'].head(32);dataset=FilterDataset(reference,settings,val,cache['data'])
    items=[dataset[index] for index in range(len(dataset))]
    prediction=model({name:torch.stack([item[name] for item in items]) for name in OBS})['mean'].numpy()
    cached=reference_rows(dataset,prediction).astype({key:'int64' for key in KEYS}).sort_values(KEYS,ignore_index=True)
    expected=predict({'pred':model},val,norm)
    truth,_=raw_eval.read_raw(PROJECT/'data/raw/train',val,read(CACHE/'manifest.json')['dataset_files'],True)
    check(len(expected)==1205 and expected[KEYS].equals(cached[KEYS]) and expected[KEYS].equals(truth[KEYS]) and np.array_equal(truth[['x','y']],cached[['x','y']]),'Gate raw keys or coordinates')
    xy=lambda frame:frame[['pred_x','pred_y']].to_numpy()
    delta=float(np.abs(xy(expected)-xy(cached)).max()); labels=truth[['x','y']].to_numpy()
    rmse=lambda frame:float(np.sqrt(np.mean((xy(frame)-labels)**2)))
    check(delta<2e-4 and abs(rmse(expected)-rmse(cached))<2e-6,'Original raw input replay mismatch')
    return dict(rows=len(expected),plays=len(val),raw_rmse=rmse(expected),cache_rmse=rmse(cached),max_abs_yards=delta)


def full():
    freeze=check_freeze();torch.set_num_threads(4);torch.set_num_interop_threads(1);models={}
    for arm in ARMS:
        folder=RUN/'full'/arm;receipt=read(folder/'receipt.json');check(receipt['checkpoint']==sha(folder/'final.pt') and receipt['freeze']==freeze,'Checkpoint identity')
        state=torch.load(folder/'final.pt',weights_only=True,map_location='cpu');check((state['epoch'],state['seed'],state['model_kind'],state['arm'],state['freeze'])==(120,0,'ema',arm,freeze),'Not fixed final EMA')
        model=FilterChampion(arm).eval().requires_grad_(False);model.load_state_dict(state['state']);models[arm]=model
    roster,_=release.roster('validation');norm=normalize.load_contract(NORM,cache_sha256=CACHE_SHA)
    frame=predict(models,roster,norm);check(len(frame)==62758 and not frame.duplicated(KEYS).any(),'Raw forecast coverage')
    dest=HOME/'fixed_final';dest.mkdir(exist_ok=False);path=dest/'forecasts.parquet';frame.to_parquet(path,index=False);path.chmod(0o444)
    write(dest/'seal.json',dict(freeze=freeze,forecasts=sha(path),rows=len(frame),receipts={arm:sha(RUN/'full'/arm/'receipt.json') for arm in ARMS}))


if __name__=='__main__':full()
