"""Replay bank membership and every recorded query from immutable earlier-game rosters."""
import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from core import HERE, RUN, KEY, Prior, check, digest, make_bank, observations, raw_labels, releases, sha, write


def independent_units(plays):
    """Merge intersecting release rosters directly; do not use the fit's component algorithm."""
    by_game=defaultdict(list)
    for q in plays.values():
        groups=by_game[q.week,q.game];new=set(q.roster)
        for j in reversed(range(len(groups))):
            if new & groups[j]:new.update(groups.pop(j))
        groups.append(new)
    return {(w,g):sorted((frozenset(s) for s in groups),key=min) for (w,g),groups in by_game.items()}


def audit_queries(bank_ids,permutation,mappings,queries,units,cutoff):
    game_rows=defaultdict(list);row_rosters=[]
    for i,(game,week,roster) in enumerate(bank_ids):
        s=frozenset(roster)
        assert week<=cutoff and s in units[week,game]
        game_rows[game].append(i);row_rosters.append(s)
    assert sorted(permutation)==list(range(len(bank_ids)))
    for i,j in enumerate(permutation):assert i!=j and bank_ids[i][1]==bank_ids[j][1]
    expected={(q.game,q.play) for q in queries.values()};seen=set();links=0;shuffled_links=0
    for m in mappings:
        k=(m['game'],m['play']);assert k not in seen;seen.add(k);q=queries[k]
        assert q.game not in game_rows and q.week>cutoff and q.week==m['week']
        wanted=[];ties=0
        for g,component in sorted(game_rows.items()):
            overlaps=[len(q.roster & row_rosters[i]) for i in component];best=max(overlaps)
            if best<3 or best*2<len(q.roster):continue
            if overlaps.count(best)>1:ties+=1;continue
            wanted.append(component[overlaps.index(best)])
        assert wanted==m['matched'] and [permutation[i] for i in wanted]==m['shuffled'] and ties==m['ambiguous_games']
        for i in m['matched']+m['shuffled']:
            donor_game,donor_week,_=bank_ids[i];assert donor_game!=q.game and donor_week<q.week and donor_week<=16
        links+=len(wanted);shuffled_links+=len(m['shuffled'])
    assert expected==seen
    return dict(queries=len(seen),historical_unit_links=links,shuffled_response_links=shuffled_links,nuisance_games=len(game_rows))


def verify():
    seal=json.loads((HERE/'seal.json').read_bytes());pre=json.loads((HERE/'preflight.json').read_bytes());fr=json.loads((HERE/'forecast_receipt.json').read_bytes());result=json.loads((HERE/'results.json').read_bytes())
    check(RUN/'bank.json',seal['bank_sha256']);check(HERE/'seal.json',fr['seal_sha256']);check(HERE/'preflight.json',seal['preflight_sha256']);check(RUN/'development_mappings.json.gz',fr['mapping_sha256']);check(RUN/'training_mappings.json.gz',pre['mapping_sha256']);check(RUN/'predictions.parquet',fr['forecasts_sha256']);check(HERE/'games.csv',result['game_sums_sha256'])
    for name,h in seal['source_sha256'].items():check(HERE/name,h)
    train=releases('training');dev=releases('validation');units=independent_units(train);raw,_=raw_labels(range(1,17));group=raw.groupby(KEY[:2],sort=False).indices
    train_labels={k:observations(q,raw.iloc[group[k]]) for k,q in train.items()};del raw,group
    history=json.loads(gzip.decompress((RUN/'training_mappings.json.gz').read_bytes()));audited={}
    for cut,r in zip((4,8,12),history,strict=True):
        assert r['cut']==cut;donors={k:q for k,q in train.items() if q.week<=cut};test={k:q for k,q in train.items() if cut<q.week<=cut+4 and len(q.ids)}
        # Give the fitter only historical responses/rosters. Future games cannot supply any statistic.
        bank=make_bank(donors,{k:train_labels[k] for k in donors});assert digest(bank)==pre['cutoffs'][str(cut)]['bank_sha256']
        assert r['bank_ids']==[[b['game'],b['week'],b['roster']] for b in bank];audited[str(cut)]=audit_queries(r['bank_ids'],r['permutation'],r['queries'],test,units,cut)
    bank=json.loads((RUN/'bank.json').read_bytes());assert bank==make_bank(train,train_labels);devmaps=json.loads(gzip.decompress((RUN/'development_mappings.json.gz').read_bytes()));prior=Prior(bank)
    audited['development']=audit_queries([[b['game'],b['week'],b['roster']] for b in bank],prior.shuf.tolist(),devmaps,dev,units,16)
    # Each query is independent of any previous release. Replay in reverse order from release-only data.
    pred=pd.read_parquet(RUN/'predictions.parquet');groups=pred.groupby(KEY[:2],sort=False).indices;maxerr=0.
    for key in reversed(list(dev)):
        q=dev[key];path,_=prior.predict(q);ix=groups[key];idx=ix[pred.defender.to_numpy()[ix]]
        if len(idx):
            champ=pred.iloc[idx][['champion_x','champion_y']].to_numpy()
            for j,name in enumerate(('pooled','unit','shuffled')):
                observed=pred.iloc[idx][[name+'_x',name+'_y']].to_numpy();maxerr=max(maxerr,float(np.abs(observed-(.9*champ+.1*path[j].reshape(-1,2))).max()))
    assert maxerr==0
    sums=pd.read_csv(HERE/'games.csv',float_precision='round_trip');n=sums.rows.to_numpy();assert len(n)==32 and n.sum()==62758
    mult=np.stack([np.bincount(z,minlength=len(n)) for z in np.random.default_rng(0).integers(0,len(n),(2000,len(n)))]);sampled={};diff=[];scores=result['scores']['all']
    for name,value in scores['rmse_yards'].items():
        ss=sums[name].to_numpy();diff.append(abs(np.sqrt(ss.sum()/(2*n.sum()))-value));sampled[name]=np.sqrt(mult@ss/(2*(mult@n)))
    for names,ci in scores['pairs'].items():
        a,b=names.split('_vs_');diff.extend(np.abs(np.quantile(sampled[b]-sampled[a],[.025,.975])-[ci['ci95_low_yards'],ci['ci95_high_yards']]))
    assert max(diff)<1e-12
    write(HERE/'verification.json',dict(checked=audited,bank_reconstructed_from_training_only=True,each_cut_rebuilt_using_earlier_releases_and_outcomes_only=True,
        every_link_checked_against_raw_release_roster_membership=True,query_order_reverse_replay_max_coordinate_difference_yards=maxerr,
        pooled_rmse_and_game_ci_max_difference_yards=max(diff),results_sha256=sha(HERE/'results.json'),verify_sha256=sha(HERE/'verify.py')))
    print('All chronology checks and donor maps independently replayed.',audited,flush=True)


if __name__=='__main__':verify()
