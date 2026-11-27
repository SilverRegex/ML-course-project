"""Independently reduce saved paired forecasts to game totals and bootstrap intervals."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUNTIME=ROOT/'runtime/temporal_gls'
KEYS=['game_id','play_id','nfl_id','frame_id']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report=json.loads((HERE/'result.json').read_text()); paths=[ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18)]
    for p in paths:
        assert sha(p)==report['raw_sha256'][str(p.relative_to(ROOT))]
    raw=pd.concat([pd.read_csv(p,usecols=KEYS+['x','y'],float_precision='round_trip') for p in paths]).set_index(KEYS,verify_integrity=True).sort_index()
    forecasts=pd.read_parquet(RUNTIME/'predictions.parquet').set_index(KEYS,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(raw.index,forecasts.index);np.testing.assert_array_equal(raw[['x','y']],forecasts[['x','y']]);assert len(raw)==62758
    game=raw.index.get_level_values('game_id');ids,inverse=np.unique(game,return_inverse=True);counts=np.bincount(inverse)
    assert len(ids)==32
    sampled=np.random.default_rng(0).integers(0,32,size=(2000,32));den=2*counts[sampled].sum(1)
    truth=raw[['x','y']].to_numpy();boot={};sums={};score={}
    for name in ('gls','mse','native'):
        errors=forecasts[[name+'_x',name+'_y']].to_numpy()-truth
        score[name]=float(np.sqrt(np.mean(errors**2)));sums[name]=np.bincount(inverse,weights=(errors**2).sum(1));boot[name]=np.sqrt(sums[name][sampled].sum(1)/den)
        np.testing.assert_allclose(score[name],report['scores']['all']['rmse_yards'][name],atol=1e-14,rtol=0)
    for candidate,ref in [('gls','mse'),('gls','native'),('mse','native')]:
        saved=report['comparisons'][candidate+'_vs_'+ref];summary=np.quantile(boot[ref]-boot[candidate],[.025,.975])
        np.testing.assert_allclose(summary,[saved['ci95_low_yards'],saved['ci95_high_yards']],atol=1e-14,rtol=0)
        assert saved['wins']==int((sums[candidate]<sums[ref]).sum())
    out=dict(raw_rows=len(raw),games=len(ids),scores=score,score_and_interval_tolerance=1e-14,result_sha256=sha(HERE/'result.json'),verification_code_sha256=sha(Path(__file__)))
    (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
