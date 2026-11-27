"""Apply a sealed prior independently to each play without access to development labels."""
import gzip
import json
import numpy as np
import pandas as pd
from core import (HERE,ROOT,RUN,FROZEN,ARMS,KEY,Prior,check,sha,write,releases,diagnostics)


def forecast():
    seal=json.loads((HERE/'seal.json').read_bytes());check(HERE/'protocol.md',FROZEN);assert seal['protocol_sha256']==FROZEN
    for name,h in seal['source_sha256'].items():check(HERE/name,h)
    check(RUN/'bank.json',seal['bank_sha256']);prior=Prior(json.loads((RUN/'bank.json').read_bytes()));assert prior.maxweek==16 and prior.bank_games==seal['fit_games'] and seal['control_weight']==.1
    # This NPZ contains predictions, key arrays and release metadata. It contains no validation targets.
    source=ROOT/'runtime/champion_formation/validation.npz'
    receipt=ROOT/'research/champion_formation/extraction.json';check(receipt,'a1c459e1749cd9a3f67e5f3f03afc0f0da4481d2d5b514b44f23d6f41a68f5b4');pin=json.loads(receipt.read_bytes())['splits']['validation']['features_sha256'];check(source,pin)
    with np.load(source) as src:keys=src['keys'];champ=src['base']
    frame=pd.DataFrame(keys[:,:4],columns=KEY);frame['defender']=keys[:,4].astype(bool);frame[['champion_x','champion_y']]=champ;frame=frame.sort_values(KEY).reset_index(drop=True)
    if len(frame)!=62758 or frame.duplicated(KEY).any() or frame.game_id.nunique()!=32 or int(frame.defender.sum())!=44792:raise ValueError('Unexpected development roster')
    allplays=releases('validation');group=frame.groupby(KEY[:2],sort=False).indices;assert set(group)==set(allplays)
    base=frame[['champion_x','champion_y']].to_numpy();pred=np.tile(base[None],(len(ARMS),1,1));maps=[];weeks=np.zeros(len(base),dtype=int)
    for key,q in allplays.items():
        ix=group[key];weeks[ix]=q.week;idx=ix[frame.defender.to_numpy()[ix]];h=len(q.b)
        if not np.array_equal(frame.nfl_id.to_numpy()[idx],np.repeat(q.ids,h)) or not np.array_equal(frame.frame_id.to_numpy()[idx],np.tile(np.arange(1,h+1),len(q.ids))):raise ValueError('Play request mismatch')
        paths,mapping=prior.predict(q);maps.append(mapping)
        if len(idx):pred[:,idx]=.9*base[idx]+.1*paths.reshape(len(ARMS),len(idx),2)
    assert np.isfinite(pred).all() and set(weeks)=={17,18};frame['week']=weeks
    for i,arm in enumerate(ARMS):frame[[arm+'_x',arm+'_y']]=pred[i]
    frame.to_parquet(RUN/'predictions.parquet',index=False)
    with gzip.GzipFile(RUN/'development_mappings.json.gz','wb',mtime=0) as f:f.write(json.dumps(maps,separators=(',',':')).encode())
    write(HERE/'forecast_receipt.json',dict(seal_sha256=sha(HERE/'seal.json'),forecasts_sha256=sha(RUN/'predictions.parquet'),
        champion_sha256=pin,mapping_sha256=sha(RUN/'development_mappings.json.gz'),rows=len(frame),mapping=diagnostics(maps)))
    print('Full development forecast frozen',len(frame),'rows',flush=True)


if __name__=='__main__':forecast()
