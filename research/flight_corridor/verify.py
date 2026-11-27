"""Independent numerical checks of contact timing and the stored paired scores."""
import json

import numpy as np
import pandas as pd
from features import ROOT, RAW, KEY, contact, opponent_indices, sha

HERE = ROOT / 'research/flight_corridor'
OUT = ROOT / 'runtime/flight_corridor'


def verify_contact():
    path = np.broadcast_to(np.array([0., 1.]), (1, 5, 2))
    q, land = np.array([[0.,0.]]), np.array([[8., 0.]])
    h = np.array([4])
    for moving in [True,False]:
        ball, z, _, hazard, prob, wait = contact(path, q, land, h, moving)
        np.testing.assert_allclose(ball[0,:,0], [0,2,4,6,8] if moving else [8]*5)
        np.testing.assert_allclose(z[0,[0,2,4]], [2,1.5+10.73*.4**2/8,1] if moving else [1]*3)
        for i in range(5):
            survival = np.cumprod(1-hazard[0,i:])
            np.testing.assert_allclose(prob[0,i], 1-survival[-1])
            np.testing.assert_allclose(wait[0,i], .1*sum(survival))
    p = np.broadcast_to(np.array([[.4],[.4],[.7],[.2]]), (4,5))
    ids = opponent_indices(p, np.array([0,0,0,1]), np.array([False,False,True,True]))
    np.testing.assert_array_equal(ids,np.tile(np.array([[2],[2],[0],[4]]),(1,5)))


def main():
    verify_contact()
    report=json.loads((HERE/'result.json').read_text()); manifest=report['champion_provenance']
    for name,digest in report['source_sha256'].items(): assert sha(ROOT/name)==digest, name
    for arm in ['moving','static']: assert sha(OUT/f'{arm}.pt')==report['training'][arm]['state_sha256']
    p=OUT/'predictions.parquet'; assert sha(p)==report['predictions_sha256']
    table=pd.read_parquet(p); assert not table.duplicated(KEY).any()
    truth=[]
    for w in [17,18]:
        raw=RAW/f'output_2023_w{w:02d}.csv'; assert sha(raw)==manifest['raw_sha256'][raw.name]
        truth.append(pd.read_csv(raw,usecols=KEY+['x','y']))
    frame=pd.concat(truth).merge(table,on=KEY,how='outer',indicator=True,validate='one_to_one')
    assert len(frame)==62758 and frame['_merge'].eq('both').all()
    games=pd.read_csv(HERE/'games.csv').set_index('game_id').sort_index()
    for arm in ['champion','static','moving']:
        err=(frame[[arm+'_x',arm+'_y']].to_numpy()-frame[['x','y']].to_numpy())**2
        np.testing.assert_allclose(np.sqrt(err.mean()),report['scores'][arm]['all'],rtol=0,atol=1e-14)
        actual=pd.Series(err.sum(axis=1),index=frame.game_id).groupby(level=0).sum()
        np.testing.assert_allclose(actual,games[arm+'_sse'],rtol=1e-12,atol=1e-12)
    receipt=dict(raw_forecasts_replayed=len(frame),games=len(games),checks=['parabolic midpoint and endpoints','static constant location and height','survival product and expected wait at every frame','opponent selection, tie and missing opponent','saved states and source hashes','one-to-one full outer join with raw truth','pooled RMSE and all game SSE'],verification_source_sha256=sha(HERE/'verify.py'),result_sha256=sha(HERE/'result.json'))
    (HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':
    main()
