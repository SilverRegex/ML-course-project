"""Run the submitted script through the official gateway on both development weeks."""
import shutil
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from build import DATA, HERE, NB, ROOT, RUN, sha, save

KEY=['game_id','play_id','nfl_id','frame_id']
RAW=ROOT/'data/raw'; ref=json.loads((ROOT/'research/persistent_motion_modes/fixed_final/raw_verification.json').read_bytes())

def predict(w):
    folder=RUN/'verified_gateway'/f'week{w}';fixture=folder/'fixture';fixture.mkdir(parents=True,exist_ok=False);(folder/'tmp').mkdir()
    shutil.copytree(RAW/'kaggle_evaluation',fixture/'kaggle_evaluation',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    raw=RAW/f'train/input_2023_w{w}.csv'; assert sha(raw.read_bytes())==ref['raw'][str(raw.relative_to(ROOT))]
    (fixture/'test_input.csv').symlink_to(raw);obs=pd.read_csv(raw,usecols=KEY[:3]+['player_to_predict','num_frames_output']);players=obs.loc[obs.player_to_predict,KEY[:3]+['num_frames_output']].drop_duplicates();assert not players.duplicated(KEY[:3]).any()
    h=players.num_frames_output.to_numpy();req=players.loc[players.index.repeat(h),KEY[:3]].reset_index(drop=True);req['frame_id']=np.concatenate([np.arange(1,n+1) for n in h]);req['id']=np.arange(len(req));req.to_csv(fixture/'test.csv',index=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NFL_MODEL_BUNDLE=str(DATA),NFL_COMPETITION_DATA=str(fixture),TMPDIR=str(folder/'tmp'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',POLARS_MAX_THREADS='1',OPENBLAS_NUM_THREADS='1');env.pop('KAGGLE_IS_COMPETITION_RERUN',None)
    with (folder/'gateway.log').open('x') as s:subprocess.run([sys.executable,'-I','-Bu',str(NB/'inference.py')],env=env,cwd=folder,stdout=s,stderr=subprocess.STDOUT,check=True,timeout=600)
    p=folder/'submission.parquet';f=pd.read_parquet(p);assert len(f)==len(req) and f.id.is_unique;f=req.merge(f,on='id',validate='one_to_one').sort_values(KEY,ignore_index=True);assert len(f)==len(req) and np.isfinite(f[['x','y']].to_numpy()).all();return w,f,sha(p.read_bytes())

def main():
    # The unmodified gateway uses fixed localhost ports. Isolate each fixture and run serially.
    members=[predict(w) for w in (17,18)]
    sq=0.;n=0;maxdiff=0.;weeks={}
    for w,f,seal in members:
        raw=RAW/f'train/output_2023_w{w}.csv';assert sha(raw.read_bytes())==ref['raw'][str(raw.relative_to(ROOT))];truth=pd.read_csv(raw,float_precision='round_trip').sort_values(KEY,ignore_index=True);assert truth[KEY].equals(f[KEY])
        pts=[]
        for part in ref['shards']:
            if part['week']==w:
                p=ROOT/f'runtime/persistent_motion_modes/from_raw/w{w}_{part["part"]}/points.parquet';assert sha(p.read_bytes())==part['points'];pts.append(pd.read_parquet(p,columns=KEY+['pair_persistent_x','pair_persistent_y']))
        expected=pd.concat(pts).sort_values(KEY,ignore_index=True);assert expected[KEY].equals(f[KEY]);v=f[['x','y']].to_numpy();d=float(np.max(abs(v-expected[['pair_persistent_x','pair_persistent_y']].to_numpy())));sq+=np.square(v-truth[['x','y']].to_numpy()).sum();n+=len(f);maxdiff=max(maxdiff,d);weeks[str(w)]=dict(rows=len(f),max_abs_difference_yards=d,forecast_sha256=seal)
    rmse=float(np.sqrt(sq/(2*n)));assert n==62758 and maxdiff<=.00001 and abs(rmse-ref['scores']['pair_persistent']['rmse'])<.0000002
    r=dict(rows=n,weeks=weeks,pooled_rmse_yards=rmse,archived_raw_serving_rmse=ref['scores']['pair_persistent']['rmse'],max_coordinate_difference_yards=maxdiff,code_sha256=sha((NB/'inference.py').read_bytes()));save(HERE/'packaged_development_replay.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
