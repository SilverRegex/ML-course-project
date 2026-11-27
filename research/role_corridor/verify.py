"""Independent keyed CSV, role-routing, checkpoint and whole-game bootstrap replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/role_corridor'
KEY=['game_id','play_id','nfl_id','frame_id']


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check(ok,msg):
    if not ok:raise ValueError(msg)


def main():
    r=json.loads((OUT/'result.json').read_bytes()); path=OUT/'forecasts.parquet'
    check(sha(path)==r['predictions_sha256'] and sha(OUT/'role_final.pt')==r['source_checkpoint_sha256'],'State/forecast hash mismatch')
    for arm in ['moving','static']:
        check(sha(OUT/f'{arm}.pt')==r['fit'][arm]['state_sha256'],'Correction state hash differs')
    f=pd.read_parquet(path).sort_values(KEY).reset_index(drop=True);parts=[]
    for week in (17,18):
        name=f'output_2023_w{week}.csv';raw=ROOT/'data/raw/train'/name
        check(sha(raw)==r['raw_input_sha256'][name], 'Raw label source identity mismatch')
        parts.append(pd.read_csv(raw,usecols=KEY+['x','y']).assign(week=week))
    targets=pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    check(not targets.duplicated(KEY).any() and len(f)==62758 and f[KEY+['week']].equals(targets[KEY+['week']]),'Raw key coverage differs')
    for split in ('train','dev'):
        path=OUT/f'{split}_features.parquet'
        check(sha(path)==r['proposals']['splits'][split]['sha256'],'Release proposal identity mismatch')
        features=pd.read_parquet(path,columns=KEY+['player_role','pred_x','pred_y']);labels=pd.read_parquet(ROOT/f'runtime/origin_innovation/extraction/{split}_labels.parquet',columns=KEY)
        check(features[KEY].equals(labels[KEY]) and not features.duplicated(KEY).any(),'Release proposal/label keys differ')
    np.testing.assert_array_equal(features[['pred_x','pred_y']],f[['role_x','role_y']]);np.testing.assert_array_equal(features.player_role,f.player_role)
    def xy(name):return f[[name+'_x',name+'_y']].to_numpy()
    rx=f.player_role.eq('Targeted Receiver').to_numpy()
    for arm in ('static','moving'):
        np.testing.assert_array_equal(xy(arm+'_receiver_only'),np.where(rx[:,None],xy(arm),xy('role')))
        np.testing.assert_array_equal(xy(arm+'_defender_only'),np.where(rx[:,None],xy('role'),xy(arm)))
    y=targets[['x','y']].to_numpy();errors={arm:np.square(xy(arm)-y).mean(1) for arm in r['full_scores']}
    games=pd.DataFrame(dict(game=f.game_id,rows=1,**errors)).groupby('game').sum()
    idx=np.random.default_rng(0).choice(len(games),size=(2000,len(games)),replace=True)
    denom=games.rows.to_numpy()[idx].sum(1);diffs=[]
    for arm,e in errors.items():diffs.append(abs(np.sqrt(e.mean())-r['full_scores'][arm]['all']))
    for label,v in r['paired'].items():
        a,b=label.split('_vs_');d=games[b]-games[a]
        boot=np.sqrt(games[b].to_numpy()[idx].sum(1)/denom)-np.sqrt(games[a].to_numpy()[idx].sum(1)/denom)
        diffs.extend(abs(np.quantile(boot,[.025,.975])-[v['ci95_low_yards'],v['ci95_high_yards']]))
        diffs.append(abs(np.sqrt(errors[b].mean())-np.sqrt(errors[a].mean())-v['improvement_yards']))
        check(int((d>0).sum())==v['wins'] and int((d==0).sum())==v['ties'], 'Per-game comparison differs')
    check(max(diffs)<1e-12,'Saved scores or intervals differ')
    print(json.dumps(dict(training_proposal_rows=r['proposals']['splits']['train']['rows'],development_rows=len(f),
        games=len(games),raw_keys_exact=True,role_routing_exact=True,paired_contrasts=len(r['paired']),
        max_score_or_interval_difference_yards=float(max(diffs)),result_sha256=sha(OUT/'result.json')),
        indent=2,allow_nan=False))


if __name__=='__main__':main()
