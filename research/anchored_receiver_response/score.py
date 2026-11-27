"""Reload the two heads and frozen champion. Score against the original weekly rows."""
import json
import resource
import time

from experiment import (ARMS, ARCHIVE, ARCHIVE_SHA, CK, HERE, PROTOCOL, ROOT, RUN, ResponseHead,
                        audit_roles, digest_parameters, leading_collate, load_source, np, observation_inputs,
                        pd, release, sha, torch, write_json)
from evaluate_discovery_final import KEYS, read_raw
from nfl_leading_dataset import reference_rows
from analyze_leading import squared_errors, pooled_rmse, paired_game_bootstrap


def load_heads():
    recs={a:json.loads((HERE/f'{a}_fit.json').read_bytes()) for a in ARMS}
    a,b=recs.values()
    for key in ('initial_sha256','prior_sha256','features_sha256','protocol_sha256','updates','parameters'):
        if a[key]!=b[key]:raise ValueError(f'Unmatched fits: {key}')
    for x,y in zip(a['epochs'],b['epochs'],strict=True):
        for key in ('play_order_sha256','receiver_nll_per_coordinate','defender_rows','receiver_rows'):
            if x[key]!=y[key]:raise ValueError(f'Unmatched passes: {key}')
    heads={}
    for mode,r in recs.items():
        p=RUN/f'{mode}.pt'
        if sha(p)!=r['weight_sha256'] or r['updates']!=1960:raise ValueError('Incomplete fit')
        ck=torch.load(p,map_location='cpu',weights_only=True)
        if (ck['mode'],ck['source_sha256'],ck['protocol_sha256'],ck['feature_sha256'])!=(mode,CK,PROTOCOL,r['features_sha256']):raise ValueError('Checkpoint identity differs')
        head=ResponseHead(mode).eval().requires_grad_(False);head.load_state_dict(ck['state_dict'],strict=True)
        if digest_parameters(head)!=r['final_sha256']:raise ValueError('Reloaded parameters differ')
        heads[mode]=head
    return heads,recs


def apply_delta(proposal,x,delta,std):
    result=proposal.clone()
    result[x['di'],x['dp']]+=delta/std
    return result


def score():
    start=time.monotonic();torch.set_num_threads(8); ds,model,cond,_=load_source('validation'); heads,recs=load_heads()
    role_hashes=audit_roles(ds,cond['cache_manifest']['dataset_files'])
    names=('champion',*ARMS); outputs={k:[] for k in names}; centered=spread=sensitivity=max_gap=0.;rc=dc=0; zero_head=ResponseHead('alternatives').eval();timings={a:[] for a in ARMS}
    with torch.inference_mode():
        for it,b in enumerate(torch.utils.data.DataLoader(ds,batch_size=64,num_workers=3,shuffle=False,collate_fn=leading_collate),1):
            obs=observation_inputs(b);mu=model(obs)['mean'];x=release(obs,mu); valid=x['forecast_mask']
            if not torch.equal(valid,b['target_mask']) or b['forecast_shift'].any():raise ValueError('Expected native release requests')
            update=valid & x['defender'][...,None] & x['present'][:,None,None]
            dmask=valid[x['di'],x['dp']];rmask=valid[torch.arange(len(mu)),x['ri']] & x['present'][:,None]
            outputs['champion'].extend(mu.numpy());dc+=int(dmask.sum());rc+=int(rmask.sum())
            z=apply_delta(mu,x,zero_head(x)['delta'],b['target_std'])
            if not torch.equal(z,mu):raise ValueError('Initial head violates exact proposal identity')
            results={}
            for arm,head in heads.items():
                t=time.perf_counter();o=head(x);timings[arm].append(1000*(time.perf_counter()-t));results[arm]=o
                pred=apply_delta(mu,x,o['delta'],b['target_std'])
                if not torch.equal(pred[~update],mu[~update]):raise ValueError('Changed a receiver, context player or unrequested frame')
                outputs[arm].extend(pred.numpy())
            a=results['alternatives'];m=results['mean_only']
            for key in ('paths','weights','scale','logits'):
                if not torch.equal(a[key],m[key]):raise ValueError(f'Unequal learned {key}')
            w=a['weights'][:,:,None,None];mean=(w*a['paths']).sum(1);off=a['paths']-x['rec_base'][:,None]
            centered=max(centered,float((mean-x['rec_base'])[rmask].abs().max()))
            spread+=float(((off.double()**2)*w.double()).sum(1)[rmask].sum())
            collapsed=heads['alternatives'](x,collapse=True)['delta']; diff=(a['delta']-collapsed)[dmask]
            sensitivity+=float(diff.double().square().sum());max_gap=max(max_gap,float(diff.abs().max()))
            if it==1 or it%8==0: print(f'Reload and identity checks {it}/25 batches',flush=True)
    if centered>1e-5 or spread<=0 or dc+rc!=62758:raise ValueError('Centering, exposure or spread failure')
    raw,raw_hashes=read_raw(ROOT/'data/raw/train',ds.frame,cond['cache_manifest']['dataset_files'],False)
    if len(raw)!=62758 or raw.game_id.nunique()!=32 or len(raw[KEYS[:2]].drop_duplicates())!=1559:raise ValueError('Wrong raw development universe')
    roles=[]
    for w in (17,18):
        cols=KEYS[:3]+['player_role','player_to_predict','num_frames_output'];tbl=pd.read_csv(ROOT/f'data/raw/train/input_2023_w{w}.csv',usecols=cols)
        roles.append(tbl.loc[tbl.player_to_predict,cols].drop_duplicates())
    frame=raw.merge(pd.concat(roles)[KEYS[:3]+['player_role','num_frames_output']],on=KEYS[:3],validate='many_to_one',how='left')
    if frame.player_role.isna().any() or not frame.num_frames_output.equals(frame.groupby(KEYS[:3]).frame_id.transform('max')):raise ValueError('Raw duration or role lookup failed')
    errors={}
    for arm in names:
        f=reference_rows(ds,outputs[arm]).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
        if not raw[KEYS].equals(f[KEYS]) or not np.array_equal(raw[['x','y','week']],f[['x','y','week']]):raise ValueError('Raw keys, weeks or labels differ')
        xy=f[['pred_x','pred_y']].to_numpy();frame[[arm+'_x',arm+'_y']]=xy;errors[arm]=squared_errors(xy-raw[['x','y']].to_numpy())
    arch=pd.read_parquet(ARCHIVE).astype({k:'int64' for k in KEYS}).sort_values(KEYS).reset_index(drop=True)
    if sha(ARCHIVE)!=ARCHIVE_SHA or not raw[KEYS].equals(arch[KEYS]) or not np.array_equal(raw[['x','y']],arch[['x','y']]):raise ValueError('Parent archive differs')
    baseline=frame[['champion_x','champion_y']].to_numpy(); parity=float(abs(baseline-arch[['pred_x','pred_y']].to_numpy()).max())
    if parity>2e-4:raise ValueError('Parent replay outside tolerance')
    defender=frame.player_role.eq('Defensive Coverage');receiver=frame.player_role.eq('Targeted Receiver')
    if (int(defender.sum()),int(receiver.sum()))!=(dc,rc):raise ValueError('Role counts differ')
    for arm in ARMS:np.testing.assert_array_equal(frame.loc[~defender,[arm+'_x',arm+'_y']].to_numpy(),baseline[~defender])
    dest=RUN/'forecasts.parquet';frame.to_parquet(dest,index=False)
    gs=pd.DataFrame(errors).assign(game_id=raw.game_id,week=raw.week,rows=1).groupby(['game_id','week']).sum();gs.to_csv(HERE/'games.csv',float_format='%.17g')
    scores={}
    for label,mask in [('all',raw.frame_id>0),('receiver',receiver),('defender',defender),('late_defender',defender&(raw.frame_id>10)),('week17',raw.week==17),('week18',raw.week==18)]:
        gid=raw.game_id[mask].to_numpy();pairs={}
        for arm,ref in [('alternatives','mean_only'),('alternatives','champion'),('mean_only','champion')]:
            first,second=errors[arm][mask],errors[ref][mask];ci=paired_game_bootstrap(first,second,gid,resamples=2000,seed=0)
            gain=pd.Series(second-first).groupby(gid).sum();ci.update(games_won=int((gain>0).sum()),games_tied=int((gain==0).sum()));pairs[arm+'_vs_'+ref]=ci
        scores[label]=dict(rows=int(mask.sum()),rmse_yards={k:pooled_rmse(e[mask]) for k,e in errors.items()},paired=pairs)
    allscores=scores['all'];decision=allscores['paired']['alternatives_vs_mean_only'];gain=allscores['paired']['alternatives_vs_champion']['improvement_yards']
    result=dict(scores=scores,mechanism_supported=decision['ci95_low_yards']>0,beats_champion=gain>0,practical_005_met=gain>=.005,
        target_045_met=allscores['rmse_yards']['alternatives']<=.45,centering_max_coordinate_error_yards=centered,
        learned_route_between_mean_rms_yards=(spread/(2*rc))**.5,alternatives_head_vs_itself_at_mean_rms_yards=(sensitivity/(2*dc))**.5,
        alternatives_head_vs_itself_at_mean_max_yards=max_gap,uncorrected_nondefender_coordinates_changed=0,initial_identity_rows=dc+rc,
        identical_final_prior=True,prior_sha256=recs['alternatives']['prior_sha256'],champion_archive_max_coordinate_error_yards=parity,
        eval_head_median_ms_per_batch={a:float(np.median(v[:-1])) for a,v in timings.items()},dev_receiver_rows=rc,dev_defender_rows=dc,
        protocol_sha256=PROTOCOL,champion_sha256=CK,raw_input_hashes=role_hashes,raw_target_hashes=raw_hashes,archive_sha256=ARCHIVE_SHA,
        game_sums_sha256=sha(HERE/'games.csv'),forecasts_sha256=sha(dest),scoring_sha256=sha(HERE/'score.py'),
        eval_seconds=time.monotonic()-start,eval_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'experiment.py',HERE/'fit.py',ROOT/'src/nfl_receiver_response.py',ROOT/'src/nfl_champion.py',ROOT/'src/nfl_leading_dataset.py']})
    write_json(HERE/'result.json',result);print(json.dumps(allscores,indent=2),flush=True)


if __name__=='__main__':score()
