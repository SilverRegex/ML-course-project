"""Exercise fixed weights, nine paired comparisons and diversity using synthetic coordinates."""
import json
from pathlib import Path

from audit import setup


def main():
    cf=setup();import score
    np,pd=cf.np,cf.pd;rng=np.random.default_rng(729);n=32*8
    f=pd.DataFrame(dict(game_id=np.repeat(np.arange(32),8),week=np.repeat([17,18],n//2),
                        player_role=np.resize(['Targeted Receiver','Defensive Coverage'],n),frame_id=np.tile(np.arange(1,17,2),32)))
    truth=f[['week']].copy();truth[['x','y']]=rng.normal(size=(n,2));y=truth[['x','y']].to_numpy()
    values={m:y+rng.normal(size=(n,2))*s for m,s in zip(score.MEMBERS,[1.,1.5,2.,.8],strict=True)}
    for name,m in score.MEANS.items():values[name]=np.stack([values[k] for k in m]).mean(0)
    for name,a in values.items():f[[name+'_x',name+'_y']]=a
    scores,pairs,spread,dis,g=score.bootstrap_report(f,truth);assert len(pairs)==9 and len(dis)==6
    draws=np.random.default_rng(0).choice(32,size=(2000,32),replace=True);delta=[]
    for name,a in values.items():delta.append(abs(np.sqrt(np.mean((a-y)**2))-scores[name]['all']))
    for tag,obj in pairs.items():
        a,b=tag.split('_vs_');sa=np.square(values[a]-y).reshape(32,8,2).sum(axis=(1,2));sb=np.square(values[b]-y).reshape(32,8,2).sum(axis=(1,2))
        den=32*8*2;boot=np.sqrt(sb[draws].sum(1)/den)-np.sqrt(sa[draws].sum(1)/den)
        delta.extend(abs(np.quantile(boot,[.025,.975])-[obj['ci95_low_yards'],obj['ci95_high_yards']]))
        assert obj['wins']==int((sa<sb).sum()) and np.isfinite(obj['improvement_yards'])
    assert max(delta)<1e-12
    return dict(fixture='synthetic coordinates only',member_forecasts=4,fixed_means=2,paired_comparisons=len(pairs),
                diversity_decompositions=len(spread),member_pair_disagreements=len(dis),max_rmse_or_interval_difference=float(max(delta)))


if __name__=='__main__':print(json.dumps(main(),indent=2))
