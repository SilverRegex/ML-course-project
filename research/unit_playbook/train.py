"""Preflight on chronological training games, then seal the training-only donor bank."""
import gzip
import json
from collections import Counter
import numpy as np
from core import (HERE,RUN,PLAY,ARMS,FROZEN,FEATURE_HASH,SPLIT,Prior,releases,raw_labels,
                  observations,make_bank,compare,diagnostics,digest,sha,write)


def screen():
    plays=releases('training');raw,hashes=raw_labels(range(1,17));groups=raw.groupby(PLAY,sort=False).indices
    targets={k:observations(q,raw.iloc[groups[k]]) for k,q in plays.items()};del raw,groups
    bycut={};combined={'individual':[],'collective':[]};mapped=[];pairs=[('unit','pooled'),('unit','shuffled'),('shuffled','pooled')]
    for cut in (4,8,12):
        donor={k:q for k,q in plays.items() if q.week<=cut}; fitlabels={k:targets[k] for k in donor};bank=make_bank(donor,fitlabels);prior=Prior(bank)
        rows={k:[] for k in combined};maps=[]
        for key,q in plays.items():
            if not cut<q.week<=cut+4 or not len(q.ids):continue
            path,m=prior.predict(q);maps.append(m)
            if len(q.b)<=10:continue
            residual=path[:,:,10:]-targets[key][None,:,10:];per_player=np.square(residual).sum(-1).reshape(3,-1);per_group=np.square(residual.mean(axis=1)).sum(-1)
            for label,errors in [('individual',per_player),('collective',per_group)]:
                rows[label].append((q.game,errors))
        entry={}
        for label,chunks in rows.items():
            errors=np.concatenate([c[1] for c in chunks],axis=1); games=np.concatenate([np.full(c.shape[1],g) for g,c in chunks]);entry[label]=compare(dict(zip(ARMS,errors)),games,pairs);combined[label].append((games,errors))
        bycut[cut]=dict(donor_weeks=list(range(1,cut+1)),held_weeks=list(range(cut+1,cut+5)),donor_games=prior.bank_games,bank_sha256=digest(bank),mapping=diagnostics(maps),scores=entry,unit_components=len(bank));mapped.append(dict(cut=cut,bank_ids=[[r['game'],r['week'],r['roster']] for r in bank],permutation=prior.shuf.tolist(),queries=maps)); print('Screen through training week',cut+4,entry['individual']['pairs']['unit_vs_pooled']['improvement_yards'],flush=True)
    pooled={}
    for label,chunks in combined.items():
        pooled[label]=compare(dict(zip(ARMS,np.concatenate([e for _,e in chunks],axis=1))),np.concatenate([g for g,_ in chunks]),pairs)
    pos=all(pooled['individual']['pairs'][k]['improvement_yards']>0 for k in ('unit_vs_pooled','unit_vs_shuffled'))
    with gzip.GzipFile(RUN/'training_mappings.json.gz','wb',mtime=0) as f:f.write(json.dumps(mapped,separators=(',',':')).encode())
    write(HERE/'preflight.json',dict(cutoffs=bycut,combined=pooled,positive_over_both=bool(pos),mapping_sha256=sha(RUN/'training_mappings.json.gz')))
    full=make_bank(plays,targets);pr=Prior(full);write(RUN/'bank.json',full)
    write(HERE/'seal.json',dict(protocol_sha256=FROZEN,bank_sha256=sha(RUN/'bank.json'),fit_games=pr.bank_games,allowed_weeks=sorted(set(map(int,pr.weeks))),
        training_source_hashes=hashes,roster_source_sha256=FEATURE_HASH['training'],split_sha256=sha(SPLIT),unit_components=len(full),
        components_per_game_histogram=dict(Counter(Counter(r['game'] for r in full).values())),
        fitted_unit_play_observations=sum(r['plays'] for r in full),control_weight=.1,preflight_sha256=sha(HERE/'preflight.json'),
        source_sha256={n:sha(HERE/n) for n in ('core.py','train.py','forecast.py','score.py')}))
    print('Train-only signal',pos,'; bank sealed',sha(RUN/'bank.json'),flush=True)


if __name__=='__main__':screen()
