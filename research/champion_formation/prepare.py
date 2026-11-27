"""Extract the 22 raw formation inputs, with exact replay of the original endpoint cohort."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import numpy as np
import pandas as pd
from extract import HERE,ROOT,RUN,FROZEN,pinned,sha,write_json
from serving import RAW,KEY,formation_values


def week_table(week,source,plays):
    path=ROOT/f'data/raw/train/input_2023_w{week:02d}.csv';pinned(path,source)
    raw=pd.read_csv(path,usecols=RAW,float_precision='round_trip').merge(plays,on=KEY[:2],validate='many_to_one')
    last=raw[raw.frame_id.eq(raw.groupby(KEY[:2]).frame_id.transform('max'))].sort_values(KEY[:3]).reset_index(drop=True)
    rows=[]
    for _,play in last.groupby(KEY[:2],sort=False):
        role=play.player_role.to_numpy();defenders=role=='Defensive Coverage'
        if defenders.any():
            m=formation_values(play[['x','y']].to_numpy(),role,1 if play.play_direction.iat[0]=='right' else -1,play.ball_land_y.iat[0]); rows.append(m[play.player_to_predict[defenders]])
    mask=last.player_role.eq('Defensive Coverage')&last.player_to_predict
    ids=last.loc[mask,KEY[:3]].reset_index(drop=True);data=np.concatenate(rows)
    if len(ids)!=len(data):raise ValueError('Formation key mismatch')
    ids['week']=week
    return week,ids,data,last if week in (17,18) else None


def prepare():
    pinned(HERE/'protocol.md',FROZEN);shell=ROOT/'research/coverage_shell/features.json'
    pinned(shell,'ff2734104c2d4b03f79e7d83cc32bdfb0e87e803647d391abd3a5e680ee2ae4d');old=json.loads(shell.read_bytes()); cols=old['formation_features']; assert len(cols)==22
    split=ROOT/'data/cache/leading_reference/split.json';pinned(split,'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a');groups=json.loads(split.read_bytes())
    retained=pd.concat([pd.DataFrame(groups[k]) for k in ('training','validation')]).astype({'game_id':'int64','play_id':'int64'})
    if len(retained)!=12544+1559 or retained.duplicated(KEY[:2]).any():raise ValueError('Unexpected retained play roster')
    parent=ROOT/'research/request_context/result.json';pinned(parent,'37a9215a13225c2f6668c5a0c01ff13a039e1330223f912687acff44b087f33f');raw_hashes=json.loads(parent.read_bytes())['raw_input_sha256']
    formed=[]; releases=[]
    with ProcessPoolExecutor(6) as pool:
        jobs=[pool.submit(week_table,int(w),raw_hashes[f'data/raw/train/input_2023_w{w:02d}.csv'],p[KEY[:2]]) for w,p in retained.groupby('week')]
        for job in as_completed(jobs):
            _,ids,arr,release=job.result(); formed.append(pd.concat([ids,pd.DataFrame(arr,columns=cols)],axis=1))
            if release is not None:releases.append(release)
    formed=pd.concat(formed,ignore_index=True).sort_values(KEY[:3]); saved=ROOT/'runtime/coverage_shell/scene.parquet';pinned(saved,old['scene_sha256'])
    shell_table=pd.read_parquet(saved,columns=KEY[:3]+cols).sort_values(KEY[:3]); align=formed.set_index(KEY[:3]).loc[pd.MultiIndex.from_frame(shell_table[KEY[:3]]),cols]
    np.testing.assert_allclose(align.to_numpy(),shell_table[cols].to_numpy(float),rtol=0,atol=1e-12)
    err=float(np.nanmax(abs(align.to_numpy()-shell_table[cols].to_numpy(float))))
    formed.to_parquet(RUN/'formation.parquet',index=False);pd.concat(releases).sort_values(KEY[:3]).to_parquet(RUN/'dev_release.parquet',index=False)
    write_json(HERE/'formation_inputs.json',dict(protocol_sha256=FROZEN,columns=cols,raw_input_hashes=raw_hashes,older_player_tracks_checked=len(align),
               maximum_reconstructed_covariate_difference=err,formation_sha256=sha(RUN/'formation.parquet'),dev_release_sha256=sha(RUN/'dev_release.parquet'),
               source_sha256={p:sha(HERE/p) for p in ['prepare.py','serving.py']},split_sha256=sha(split)))
    print(f'Formations prepared for {len(formed)} requested defenders. Pilot replay maximum difference {err}.',flush=True)


if __name__=='__main__':prepare()
