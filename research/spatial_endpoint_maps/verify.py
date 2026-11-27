"""Independent raw-key and saved-map replay. Also attribute excess squared error by tail status."""
import json
import os
import numpy as np
import pandas as pd
from spatial import ROOT, HERE, OUT, sha, curve

KEY=['game_id','play_id','nfl_id','frame_id']


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    r=json.loads((HERE/'result.json').read_text())
    for name,digest in r['source_sha256'].items():assert sha(ROOT/name)==digest,name
    for name,digest in r['locked_artifacts'].items():assert sha(OUT/name)==digest,name
    for arm,record in r['fit'].items():assert sha(OUT/f'{arm}.pt')==record['state_sha256']
    frame=pd.read_parquet(OUT/'predictions.parquet'); meta=pd.read_parquet(OUT/'map_keys.parquet')
    chunks=[]
    for week in [17,18]:
        p=ROOT/f'data/raw/train/output_2023_w{week}.csv';assert sha(p)==r['raw_dev_truth_sha256'][p.name]
        chunks.append(pd.read_csv(p,usecols=KEY+['x','y']).assign(week=week))
    tab=frame.merge(pd.concat(chunks),on=KEY+['week'],how='outer',validate='one_to_one',indicator=True).sort_values(KEY).reset_index(drop=True)
    assert len(tab)==62758 and tab._merge.eq('both').all() and tab.game_id.nunique()==32
    lookup=pd.MultiIndex.from_frame(meta[KEY[:3]]); assert lookup.is_unique
    ix=lookup.get_indexer(pd.MultiIndex.from_frame(tab[KEY[:3]])); assert ix.min()>=0
    end=tab[tab.frame_id==tab.horizon].set_index(KEY[:3]).loc[lookup]; assert len(end)==5038
    release=meta[['release_x','release_y']].to_numpy(); sign=meta.canonical_sign.to_numpy()[:,None];baseend=end[['champion_x','champion_y']].to_numpy();h=tab.horizon.to_numpy(); u=tab.frame_id.to_numpy()/h; last=(u==1.); wb=(3*u*u-2*u**3)[:,None]
    basis=meta[['forward_x','forward_y','lateral_x','lateral_y']].to_numpy().reshape(-1,2,2)
    np.testing.assert_allclose(basis@basis.transpose(0,2,1),np.broadcast_to(np.eye(2),basis.shape),atol=1e-12)
    target=tab[['x','y']].to_numpy(); base=tab[['champion_x','champion_y']].to_numpy();errors={'champion':((base-target)**2).sum(1)}
    replay={}; scores={}
    with np.load(OUT/'maps.npz') as f:
        grid=f['grid']; np.testing.assert_array_equal(grid,r['training_grid'])
        tru_local=np.einsum('nij,nj->ni',basis,sign*(end[['x','y']].to_numpy()-release)); clipped=np.any(abs(tru_local)>grid[:,-1],axis=1)
        assert int(clipped.sum())==r['dev_grid_audit']['outside_outer_count']
        for arm in ['joint_log','mean_mse']:
            p=f[arm].astype('float64').reshape(-1,15,15);assert np.isfinite(p).all() and np.min(p)>=0;np.testing.assert_allclose(p.sum((1,2)),1,atol=1e-6)
            local=np.column_stack((p.sum(2)@grid[0],p.sum(1)@grid[1]));global_ep=release+sign*np.einsum('nij,ni->nj',basis,local)
            xy=tab[[arm+'_x',arm+'_y']].to_numpy();expected=base+wb*(global_ep-baseend)[ix];replay[arm]=float(abs(expected-xy).max());assert replay[arm]<2e-5
            np.testing.assert_allclose(xy[last],global_ep[ix[last]],rtol=0,atol=2e-5)
            errors[arm]=((xy-target)**2).sum(1)
        for n,sq in errors.items():
            for group,mask in [('all',np.ones(len(tab),bool)),('endpoint',last),('week17',tab.week==17),('week18',tab.week==18),('horizon_1_8',h<=8),('horizon_9_16',(h>=9)&(h<=16)),('horizon_17_48',h>=17)]:
                np.testing.assert_allclose(np.sqrt(sq[mask].mean()/2),r['scores'][group][n],atol=1e-12,rtol=0)
    # Post-run attribution uses truth only after forecasts have been locked.
    long=h>=17;outside=clipped[ix]; excess=errors['joint_log']-errors['champion']
    for name,sel in [('all',np.ones(len(tab),bool)),('long',long)]:
        by={k:float(excess[sel&m].sum()) for k,m in [('inside',~outside),('outside',outside)]}
        scores[name]=dict(rows=int(sel.sum()),outside_rows=int((outside&sel).sum()),excess_sse_by_endpoint=by,outside_share=by['outside']/sum(by.values()))
    for scope,mask in [('all',np.ones(len(tab),bool)),('endpoint',last)]:
        games,index=np.unique(tab.game_id.to_numpy()[mask],return_inverse=True); draws=np.random.default_rng(0).integers(0,len(games),(2000,len(games))); den=2*np.bincount(index)[draws].sum(1)
        boot={n:np.sqrt(np.bincount(index,weights=sq[mask])[draws].sum(1)/den) for n,sq in errors.items()}
        for pair,result in r['paired_intervals'][scope].items():
            a,b=pair.split('_vs_');np.testing.assert_allclose(np.quantile(boot[b]-boot[a],[.025,.975]),[result['ci95_low_yards'],result['ci95_high_yards']],rtol=0,atol=1e-12)
    path=np.array([[4.,8.],[5.,7.],[7.,9.],[6.,11.]])
    np.testing.assert_array_equal(curve(path,[3.,13.],np.array([0.,3.])),[path[0],[3.,13.]])
    eps=1e-5; k=1.; left=(curve(path,np.array([3.,13.]),k)-curve(path,np.array([3.,13.]),k-eps))/eps;right=(curve(path,np.array([3.,13.]),k+eps)-curve(path,np.array([3.,13.]),k))/eps
    np.testing.assert_allclose(left,right,atol=2e-4)
    receipt=dict(raw_keys=len(tab),endpoint_maps_per_arm=len(meta),paired_intervals_replayed=6,max_replay_abs_yards=replay,anchor_and_fractional_smoothness_check=True,post_run_tail_attribution=scores,source_sha256=sha(HERE/'verify.py'),result_sha256=sha(HERE/'result.json'))
    (HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
