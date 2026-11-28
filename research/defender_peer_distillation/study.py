"""Matched supervision on airborne paths of requested and unrequested defenders."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.context_suffix import run as common
from research.comoving_release.study import batched
from research.energy_seed_mean import evaluate as metrics

rd = common.rd
check, sha, dump, read = metrics.check, metrics.sha, metrics.dump, metrics.read
KEY = rd.KEYS
ARMS = ('requested', 'unrequested')
PROTO = '22b842700c7851261043db59b7dc9139f2c2051fc131b1d96dd38f5219f3dd28'
HUBER = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
INCUMBENT = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'


def pins():
    paths = [Path(__file__), Path(common.__file__), Path(rd.__file__), Path(common.serving.__file__),
             ROOT/'src/nfl_champion.py', ROOT/'research/comoving_release/study.py', Path(metrics.__file__),
             ROOT/'scripts/analyze_leading.py', ROOT/'research/role_priority/diagnostics_routing.py']
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def choose(ids, roles, targets, last_xy, landing):
    """Matched sizes on the same play; no outcome, teacher path or future label required."""
    slots = np.arange(len(ids)); defender = np.asarray(roles) == 'Defensive Coverage'
    d2 = ((np.asarray(last_xy, dtype=np.float64) - landing)**2).sum(1)
    order = np.lexsort((ids, d2))
    left, right = [order[m[order]] for m in (defender & (slots < targets), defender & (slots >= targets))]
    k = min(len(left), len(right))
    return left[:k], right[:k]


def teacher(norm):
    ck = common.serving.load_pinned(ROOT/'runtime/role_priority/champion_huber_final.pt', HUBER)
    check((ck['model'], ck['epoch'], ck['model_kind'], ck['selection'], ck['conditions']['arguments']['loss']) ==
          ('champion', 120, 'ema', 'fixed_final_pass', 'temporal_huber') and ck['conditions']['normalization'] == norm,
          'Teacher, selection or scales changed')
    m = common.ChampionModel(hidden_dim=ck['hidden_dim']).eval().requires_grad_(False)
    m.load_state_dict(ck['state_dict']); return m


@torch.no_grad()
def prepare(base, norm):
    mentor = teacher(norm); mu, sd = common.physical(norm); roster, hashes = rd.roster('training'); n = len(roster)
    data = {'z': torch.zeros(n,22,256), 'active': torch.zeros(n,22,dtype=torch.bool),
            'real': torch.zeros(n,22,dtype=torch.bool), 'h': torch.zeros(n,dtype=torch.long),
            'y': torch.zeros(n,22,48,2), 'teacher': torch.zeros(n,22,48,2)}
    for a in ARMS: data[a] = torch.zeros(n,22,dtype=torch.bool)
    offset = 0; gaps = np.zeros(2); max_parity = 0.; clock = torch.arange(48)
    for week, group in roster.groupby('week'):
        raw = rd.raw_table('input',week,group,hashes)
        labels = rd.raw_table('output',week,group,hashes).sort_values(KEY,ignore_index=True)
        loc = labels.groupby(KEY[:2],sort=False).indices
        ids, f, xy = labels.nfl_id.to_numpy(), labels.frame_id.to_numpy(), labels[['x','y']].to_numpy()
        for chunk in batched(raw,group):
            plays = [p for _,_,p in chunk]; b = common.stacked(plays,norm,[0]*len(plays)); active = b['player_mask']
            s = slice(offset,offset+len(plays)); z = common.frozen_features(base,b)
            t = mentor(b)['mean']*sd+mu; pred = common.predict_packed(base,z,active,active)*sd+mu
            if offset == 0:
                max_parity = (pred-(base(b)['mean']*sd+mu)[active]).abs().max().item()
                check(max_parity < .0002, 'Packed physical predictions disagree with full model')
            for name, value in [('z',z),('active',active),('h',b['forecast_horizon']),('real',b['requested_player_mask']),('teacher',t)]:
                data[name][s] = value
            for j,(g,p,play) in enumerate(chunk):
                h,k = play.horizon,play.targets; rows = loc[g,p]; selected = choose(play.ids,play.roles,k,play.motion[:,-1,:2],play.ball)
                for a,slots in zip(ARMS,selected,strict=True): data[a][offset+j,slots] = True
                check(np.array_equal(ids[rows],np.repeat(play.ids[:k],h)) and np.array_equal(f[rows],np.tile(np.arange(1,h+1),k)), 'Training key mismatch')
                data['y'][offset+j,:k,:h] = torch.from_numpy((xy[rows].reshape(k,h,2)-play.release[:k,None])*(-1 if play.left else 1))
            error = (pred-t[active]).square().sum(-1); valid = clock < data['h'][s,None,None].expand(-1,22,1)[active]
            for j,a in enumerate(ARMS): gaps[j] += error[valid & data[a][s][active][:,None]].double().sum().item()
            offset += len(chunk)
        print(f'Prepared week {week}: {offset}/{n} releases',flush=True)
    h = data['h'][:,None]; rows = {a:int((data[a]*h).sum()) for a in ('real',*ARMS)}
    check(offset==n==12544 and rows['real']==498849 and rows[ARMS[0]]==rows[ARMS[1]]>0 and
          torch.equal(data[ARMS[0]].sum(1),data[ARMS[1]].sum(1)) and not (data[ARMS[1]] & data['real']).any() and
          not (data[ARMS[0]] & ~data['real']).any() and not (data[ARMS[1]] & ~data['active']).any(), 'Unmatched teacher exposure')
    return data, dict(rows=rows, eligible_plays=int(data[ARMS[0]].any(1).sum()), tracks_per_arm=int(data[ARMS[0]].sum()),
                      initial_teacher_student_rmse=dict(zip(ARMS,np.sqrt(gaps/(2*rows[ARMS[0]])),strict=True)), native_parity=max_parity)


def losses(pred, truth, pseudo, main_mask, pseudo_mask):
    # Gather first: padding cannot influence a loss/gradient, even for nonfinite sentinels.
    main = (pred[main_mask]-truth[main_mask]).square().mean()
    aux = (pred[pseudo_mask]-pseudo[pseudo_mask]).square().mean() if pseudo_mask.any() else main.new_zeros(())
    return .8*main+.2*aux


def fit_arm(out, arm, base, norm, data, counts):
    model = copy.deepcopy(base).eval(); final = model.encoder.layers[-1]
    decoder = [model.pred_sequence_layer,model.head.model,model.head.head_mu]
    for m in [final,*decoder]: m.requires_grad_(True)
    weights = {k:p for k,p in model.named_parameters() if p.requires_grad}
    ema = {k:p.detach().clone() for k,p in weights.items()}; mu,sd = common.physical(norm)
    opt = torch.optim.AdamW([dict(params=final.parameters(),lr=2e-5),dict(params=[p for m in decoder for p in m.parameters()],lr=5e-5)],weight_decay=.0001)
    epochs = []; digest = hashlib.sha256(); clock = torch.arange(48)
    for epoch in range(2):
        order = np.random.default_rng(20261128+epoch).permutation(len(data['h'])); digest.update(order.astype('<i8').tobytes()); nr=na=0
        for step,ix in enumerate(order.reshape(-1,64),1):
            active=data['active'][ix]; pred=common.predict_packed(model,data['z'][ix],active,active)*sd+mu
            valid=clock<data['h'][ix,None,None].expand(-1,22,1)[active]; main=valid & data['real'][ix][active][:,None]; aux=valid & data[arm][ix][active][:,None]
            loss=losses(pred,data['y'][ix][active],data['teacher'][ix][active],main,aux);check(torch.isfinite(loss),'Nonfinite objective')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(weights.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,p in weights.items(): ema[k].lerp_(p,.01)
            nr+=int(main.sum());na+=int(aux.sum())
            if step%49==0: print(f'{arm}: update {epoch*196+step}/392',flush=True)
        check((step,nr,na)==(196,counts['rows']['real'],counts['rows'][arm]),'Dropped supervision')
        epochs.append(dict(real=nr,pseudo=na,steps=step))
    unchanged=base.state_dict(); state=model.state_dict(); check(all(torch.equal(v,unchanged[k]) for k,v in state.items() if k not in ema),'Frozen parameters or buffers changed')
    path=out/(arm+'.pt');torch.save(dict(arm=arm,protocol=PROTO,delta=ema),path)
    return dict(weights=sha(path),parameters=sum(p.numel() for p in weights.values()),names=sorted(ema),epochs=epochs,order=digest.hexdigest())


def fit(out):
    out.mkdir(parents=True,exist_ok=False); base,norm=common.gaussian(); data,counts=prepare(base,norm); print(counts,flush=True)
    arms={a:fit_arm(out,a,base,norm,data,counts) for a in ARMS}
    check(all(arms[ARMS[0]][k]==arms[ARMS[1]][k] for k in ('parameters','names','epochs','order')),'Fit recipes differ')
    dump(out/'fit.json',dict(protocol=PROTO,code=pins(),teacher=HUBER,student=common.GAUSSIAN_SHA,counts=counts,arms=arms,torch=str(torch.__version__)))


@torch.inference_mode()
def predict(out):
    fit=read(out/'fit.json'); check(fit['code']==pins() and fit['protocol']==PROTO,'Fit source changed');base,norm=common.gaussian(); models={'original':base}
    for a,r in fit['arms'].items():
        path=out/(a+'.pt');check(sha(path)==r['weights'],'Wrong fitted checkpoint');ck=torch.load(path,weights_only=True,map_location='cpu');m=copy.deepcopy(base)
        check((ck['arm'],ck['protocol'],sorted(ck['delta']))==(a,PROTO,r['names']),'Unexpected student delta');state=m.state_dict();state.update(ck['delta']);m.load_state_dict(state);models[a]=m
    roster,hashes=rd.roster('validation');frames=[];mu,sd=(np.array([norm[k][c] for c in ('dx','dy')]) for k in ('target_mean','target_std'))
    for week,group in roster.groupby('week'):
        for chunk in batched(rd.raw_table('input',week,group,hashes),group):
            b=common.stacked([p for _,_,p in chunk],norm,[0]*len(chunk));values={a:m(b)['mean'].numpy() for a,m in models.items()}
            for j,(g,k,p) in enumerate(chunk):
                h,n=p.horizon,p.targets;cols=dict(game_id=g,play_id=k,nfl_id=np.repeat(p.ids[:n],h),frame_id=np.tile(np.arange(1,h+1),n),week=week)
                for a,v in values.items():
                    xy=p.release[:n,None]+(-1 if p.left else 1)*(v[j,:n,:h].astype(float)*sd+mu);cols[a+'_x'],cols[a+'_y']=xy.reshape(-1,2).T
                frames.append(pd.DataFrame(cols))
    f=pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f.to_numpy()).all(),'Incomplete forecasts')
    path=out/'members.parquet';check(not path.exists(),'Existing forecasts');f.to_parquet(path,index=False);dump(out/'seal.json',dict(points=sha(path),fit=sha(out/'fit.json')))


def score(out):
    rec=read(out/'seal.json');check(rec['points']==sha(out/'members.parquet') and rec['fit']==sha(out/'fit.json') and read(out/'fit.json')['code']==pins(),'Unbound forecast')
    reference=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(reference)==INCUMBENT,'Wrong incumbent');r=pd.read_parquet(reference);f=pd.read_parquet(out/'members.parquet')
    truth,raw=metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT,metrics.SNAPSHOT_HASH)));meta=KEY+['week']
    check(f[meta].equals(r[meta]) and f[meta].equals(truth[meta]) and f.game_id.nunique()==32 and len(f[KEY[:2]].drop_duplicates())==1559,'Original roster changed')
    p={a:metrics.xy(f,a) for a in ('original',*ARMS)};parity=float(np.abs(p['original']-metrics.xy(r,'gaussian')).max());check(parity<.0002,'Gaussian replay failed')
    p.update({'pair_'+k:(v+metrics.xy(r,'integrated'))/2 for k,v in list(p.items())});y=truth[['x','y']].to_numpy();e={a:metrics.squared_errors(v-y) for a,v in p.items()};stats={};games=[]
    for scope,mask in dict(all=np.ones(len(f),bool),week17=f.week==17,week18=f.week==18,receivers=truth.player_role=='Targeted Receiver',late_defenders=(truth.player_role=='Defensive Coverage')&(f.frame_id>10)).items():
        ids=f.game_id[mask];ss=pd.DataFrame(dict(game_id=ids,rows=1,**{a:v[mask] for a,v in e.items()})).groupby('game_id').sum();games.append(ss.reset_index().assign(scope=scope))
        pairs=[(pr+a,pr+b) for pr in ('','pair_') for a,b in [(ARMS[1],ARMS[0]),(ARMS[1],'original'),(ARMS[0],'original')]]
        stats[scope]=dict(rows=int(mask.sum()),rmse={a:metrics.pooled_rmse(v[mask]) for a,v in e.items()},pairs={a+'_vs_'+b:dict(**metrics.paired_game_bootstrap(e[a][mask],e[b][mask],ids,2000,0),wins=int((ss[a]<ss[b]).sum())) for a,b in pairs})
    check(abs(stats['all']['rmse']['pair_original']-.4706903013433474)<2e-6,'Wrong reference score'); dest=out/'scored';dest.mkdir(exist_ok=False)
    pd.concat(games,ignore_index=True).to_csv(dest/'games.csv',index=False,float_format='%.17g');dump(dest/'result.json',dict(protocol=PROTO,fit=read(out/'fit.json'),seal=rec,raw=raw,archive=INCUMBENT,scopes=stats,parity=parity,games=sha(dest/'games.csv'),meets_target=stats['all']['rmse']['pair_unrequested']<=.45));print(stats['all'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['fit','predict','score']);p.add_argument('run',type=Path);a=p.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO,'CPU or protocol mismatch');torch.set_num_threads(min(8,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    {'fit':fit,'predict':predict,'score':score}[a.action](a.run)
