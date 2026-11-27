"""Recompute physical point scores from sealed release forecasts and raw weekly outcomes."""
import json
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from pilot import ARMS, HERE, KEY, PLAY, OUT, ROOT, PARENT, PROTOCOL, check, cpu, sha, save, verify
sys.path.insert(0,str(ROOT/'research/role_priority'))
from diagnostics_routing import HUBER, SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
from analyze_leading import align_predictions, paired_game_bootstrap, pooled_rmse, squared_errors


def main():
    cpu(); release=OUT/'release'; receipt=json.loads((release/'sealed.json').read_text()); verify(release/'predictions.parquet',receipt['predictions_sha256'])
    fit=json.loads(verify(OUT/'fit.json',receipt['fit_sha256']).read_text());check(fit['protocol_sha256']==receipt['protocol_sha256']==PROTOCOL and len(receipt['denied_paths'])==5,'Protocol or label seal differs')
    calib=fit['role_scale_calibration']; params={}; checks={}
    for arm in ARMS:
        data=torch.load(verify(OUT/(arm+'.pt'),fit['fits'][arm]['final_ema_sha256']),weights_only=True,map_location='cpu'); st=data['state']
        check(data['arm']==arm and data['updates']==588 and data['parent']==PARENT and data['protocol']==PROTOCOL,'EMA artifact identity')
        changed_var=bool(st['head.head_var.0.weight'].abs().sum()>0 or not torch.equal(st['head.head_var.0.bias'],torch.tensor(calib['variance_raw_bias'])))
        check(changed_var==(arm!='all_huber'),'Inactive variance head moved, or active head stationary')
        params[arm]=set(st);checks[arm]=dict(variance_changed=changed_var,ema_elements=sum(t.numel() for t in st.values()))
    check(all(p==params[ARMS[0]] for p in params.values()),'EMA schema mismatch')
    table=pd.read_parquet(release/'predictions.parquet');snap=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));truth,raw_hashes=read_truth(snap);keys=KEY+['week','player_role','play_direction']
    check(table[keys].equals(truth[keys]) and len(truth)==62758 and not table.duplicated(KEY).any(),'Dev keys and roles')
    archive=ROOT/'runtime/discovery_slices'/HUBER/'evaluation/final_predictions.parquet';old,_,label_delta=align_predictions(truth,pd.read_parquet(verify(archive,snap['jobs'][HUBER]['prediction_sha256'])),'parent replay')
    y=truth[['x','y']].to_numpy(); native=table[['native_x','native_y']].to_numpy();max_dev_delta=float(np.abs(old-native).max());check(max_dev_delta<2e-4 and label_delta==0,'Native parent parity')
    errors={a:squared_errors(table[[a+'_x',a+'_y']].to_numpy()-y) for a in ('native',*ARMS)}
    check(abs(pooled_rmse(errors['native'])-snap['jobs'][HUBER]['fixed_pass_rmse_yards'])<2e-6,'Parent raw score')
    defense=truth.player_role.eq('Defensive Coverage').to_numpy();late=truth.frame_id.gt(10).to_numpy()
    masks=dict(all=np.ones(len(y),bool),defender=defense,receiver=~defense,late=late,early=~late,late_defender=defense&late,late_receiver=~defense&late,early_defender=defense&~late,early_receiver=~defense&~late)
    forward='def_huber_rec_gaussian';pairs=[(forward,b) for b in ('all_huber','all_gaussian','def_gaussian_rec_huber')]+[(a,'native') for a in ARMS]+[('all_gaussian','all_huber')]
    result={};games=[]
    for name,keep in masks.items():
        gids=truth.game_id.to_numpy()[keep]; sums=pd.DataFrame(dict(game_id=gids,coords=2,**{a:e[keep] for a,e in errors.items()})).groupby('game_id').sum();games.append(sums.assign(subset=name).reset_index())
        entry=dict(rows=int(keep.sum()),rmse_yards={a:pooled_rmse(e[keep]) for a,e in errors.items()},paired={})
        for a,b in pairs:
            ci=paired_game_bootstrap(errors[a][keep],errors[b][keep],gids,resamples=2000,seed=0);d=sums[b]-sums[a];entry['paired'][a+'_over_'+b]=dict(ci,wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
        result[name]=entry
    pd.concat(games).to_csv(HERE/'games.csv',index=False,float_format='%.17g'); main=result['all']['paired']
    all_positive=all(main[forward+'_over_'+a]['ci95_low_yards']>0 for a in ('all_gaussian','all_huber'))
    record=dict(protocol_sha256=PROTOCOL,source_sha256=PARENT,development=dict(rows=len(y),plays=len(truth[PLAY].drop_duplicates()),games=truth.game_id.nunique(),weeks=[17,18],raw_sha256=raw_hashes),
                scores=result,exceeds_both_common_losses_with_positive_lower_bounds=all_positive,gain_at_least_005=main[forward+'_over_native']['improvement_yards']>=.005,meets_point45=result['all']['rmse_yards'][forward]<=.45,
                fit=fit,variance_checks=checks,analytic_gradients=json.loads((OUT/'gradient_checks.json').read_text()),sealed_predictions=receipt,raw_parent_max_coordinate_delta_yards=max_dev_delta,
                source_files={p.name:sha(p) for p in HERE.glob('*.py')},raw_reader_sha256=sha(ROOT/'research/role_priority/diagnostics_routing.py'),bootstrap_code_sha256=sha(ROOT/'scripts/analyze_leading.py'),
                software={k:version(k) for k in ('torch','numpy','pandas','pyarrow')},games_sha256=sha(HERE/'games.csv'))
    save(HERE/'result.json',record);print(json.dumps(dict(all=result['all'],defender=result['defender']['rmse_yards'],receiver=result['receiver']['rmse_yards'],late_defender=result['late_defender']['rmse_yards'])),flush=True)

if __name__=='__main__':main()
