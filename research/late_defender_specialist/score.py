"""Measure the locked forecasts against independently verified unaltered weekly targets."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from extract import HERE,OUT,KEY,PLAY,PROTOCOL,ROOT,ARCHIVE,ARCHIVE_SHA,check,put,setup,sha
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth

NAMES=('energy','shared','specialist','matched','shared_graft')


def main():
    setup();seal=json.loads((OUT/'sealed.json').read_text());check(sha(OUT/'predictions.parquet')==seal['predictions_sha256'] and sha(HERE/'fit.json')==seal['fit_sha256'],'Changed release or fit')
    data=pd.read_parquet(OUT/'predictions.parquet');truth,raw_sha=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(truth[KEY].equals(data[KEY]) and np.array_equal(data.defender,truth.player_role.eq('Defensive Coverage')) and not data.duplicated(KEY).any(),'Raw roles/keys differ');n=len(truth)
    check(sha(ARCHIVE)==ARCHIVE_SHA,'Energy archive changed');archive=pd.read_parquet(ARCHIVE,columns=KEY+['player_energy_x','player_energy_y']).sort_values(KEY,ignore_index=True)
    xy={k:data[[k+'_x',k+'_y']].to_numpy() for k in NAMES};check(data[KEY].equals(archive[KEY]) and np.array_equal(xy['energy'].view('uint64'),archive[['player_energy_x','player_energy_y']].to_numpy().view('uint64')),'Baseline parity failed')
    y=truth[['x','y']].to_numpy();late=(data.frame_id>10).to_numpy()&data.defender.to_numpy();early=(data.frame_id<=10).to_numpy()&data.defender.to_numpy();receiver=~data.defender.to_numpy()
    check(late.sum()==12532 and n==62758 and truth.game_id.nunique()==32,'Wrong evaluation population')
    fallback={a:bool(np.array_equal(xy[a][~late].view('uint64'),xy['energy'][~late].view('uint64'))) for a in ('specialist','matched','shared_graft')};check(all(fallback.values()),'Non-target coordinates changed')
    errors={a:squared_errors(p-y) for a,p in xy.items()}
    masks={'all':np.ones(n,bool),'late_defenders':late,'outside_specialist':~late,'early_defenders':early,'receivers':receiver,'week17':truth.week.eq(17),'week18':truth.week.eq(18)}
    pairs=[('specialist','energy'),('specialist','matched'),('specialist','shared'),('specialist','shared_graft'),('shared','energy'),('matched','energy'),('shared_graft','energy')]
    scores={};game_parts=[]
    for name,mask in masks.items():
        gids=truth.game_id[mask].to_numpy();g=pd.DataFrame(dict(game_id=gids,rows=1,**{a+'_sse':err[mask] for a,err in errors.items()})).groupby('game_id',sort=True).sum();game_parts.append(g.assign(subset=name).reset_index())
        values={a:pooled_rmse(err[mask]) for a,err in errors.items()};contrasts={}
        for a,b in pairs:
            ci=paired_game_bootstrap(errors[a][mask],errors[b][mask],gids,resamples=2000,seed=0);d=g[b+'_sse']-g[a+'_sse'];contrasts[a+'_over_'+b]=dict(ci,wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()))
        scores[name]=dict(rows=int(np.sum(mask)),rmse_yards=values,paired=contrasts)
    gs=HERE/'games.csv';pd.concat(game_parts).to_csv(gs,index=False,float_format='%.17g')
    baseline_sse=errors['energy'].sum();late_sse=errors['energy'][late].sum();outside=baseline_sse-late_sse;required=baseline_sse-2*n*.45**2
    achieved=late_sse-errors['specialist'][late].sum(); all_gain=scores['all']['paired']['specialist_over_energy'];match=scores['all']['paired']['specialist_over_matched']
    budget=dict(native_total_sse_yards2=baseline_sse,native_late_sse_yards2=late_sse,fraction_native_sse_in_late_defenders=late_sse/baseline_sse,
                unaffected_sse_yards2=outside,native_late_rmse=pooled_rmse(errors['energy'][late]),target_overall_rmse=.45,
                required_late_rmse=math.sqrt((2*n*.45**2-outside)/(2*int(late.sum()))),required_late_sse_reduction_yards2=required,
                required_fraction_late_sse_reduction=required/late_sse,achieved_late_sse_reduction_yards2=achieved,
                achieved_fraction_late_sse_reduction=achieved/late_sse,fraction_required_budget_closed=achieved/required,specialist_late_rmse=pooled_rmse(errors['specialist'][late]))
    check(abs(achieved-(baseline_sse-errors['specialist'].sum()))<1e-9,'Non-target rows contributed to gain')
    payload=dict(protocol_sha256=PROTOCOL,scores=scores,error_budget=budget,raw_sha256=raw_sha,seal=seal,fit_sha256=sha(HERE/'fit.json'),
                 native_parity_sha256=sha(HERE/'native_parity.json'),inputs_sha256=sha(HERE/'inputs.json'),games_sha256=sha(gs),
                 source_sha256=sha(Path(__file__)),unchanged_coordinate_bitwise=fallback,unmodified_rows=int((~late).sum()),
                 target_met=scores['all']['rmse_yards']['specialist']<=.45,practical_gain=all_gain['improvement_yards']>=.005,
                 specialization_supported=all_gain['ci95_low_yards']>0 and match['ci95_low_yards']>0)
    put(HERE/'result.json',payload);print(json.dumps(dict(all=scores['all'],late=scores['late_defenders']['rmse_yards'],budget=budget)),flush=True)

if __name__=='__main__':main()
