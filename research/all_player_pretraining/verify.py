"""Check persisted forecasts and game sums independently of model-serving code."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import ARMS, ROOT,HERE,RUN,sha,write_json


def verify():
    r=json.loads((HERE/'result.json').read_text()); p=RUN/'forecasts.parquet'
    if sha(p)!=r['forecast_sha256'] or sha(HERE/'games.csv')!=r['game_sums_sha256']:raise ValueError('Output hash mismatch')
    k=['game_id','play_id','nfl_id','frame_id']; tables=[]
    for name,digest in r['raw_output_sha256'].items():
        raw=ROOT/'data/raw/train'/name
        if sha(raw)!=digest:raise ValueError('Raw target file changed')
        tables.append(pd.read_csv(raw,usecols=k+['x','y']).assign(week=int(name[-6:-4])))
    truth=pd.concat(tables).sort_values(k).reset_index(drop=True); pred=pd.read_parquet(p)
    pd.testing.assert_frame_equal(truth[k+['week','x','y']],pred[k+['week','x','y']],check_exact=True)
    sums=pd.read_csv(HERE/'games.csv').set_index(['game_id','week']); scores={}
    for arm in (*ARMS,'champion'):
        error=truth[['x','y']].to_numpy()-pred[[arm+'_x',arm+'_y']].to_numpy()
        rmse=float(np.mean(error**2)**.5); gs=pd.Series((error**2).sum(1)).groupby([truth.game_id,truth.week]).sum()
        np.testing.assert_allclose(gs,sums[arm],rtol=1e-13); assert abs(rmse-r['scores']['all']['rmse_yards'][arm])<1e-12
        scores[arm]=rmse
    deps=['src/nfl_champion.py','src/nfl_leading_dataset.py','src/nfl_reference_predict.py','scripts/fit_leading_normalization.py','scripts/evaluate_discovery_final.py','scripts/analyze_leading.py']
    write_json(HERE/'verification.json',dict(exact_raw_rows=len(truth),game_count=len(sums),rmse=scores,game_sums_verified=True,
        tests_log=(RUN/'tests.log').read_text().strip().splitlines()[-1],dependencies_sha256={x:sha(ROOT/x) for x in deps},
        versions={'numpy':np.__version__,'pandas':pd.__version__},score_receipt_sha256=sha(HERE/'result.json'),source_sha256=sha(Path(__file__))))

if __name__=='__main__':verify()
