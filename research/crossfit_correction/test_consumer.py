"""Small CPU fixtures. No synthetic teacher table is passed off as a full merge."""
import copy
import json
import numpy as np
import pandas as pd
import pytest
import torch
from correction import HERE, KEY, Head, assemble, train_scaler
from consumer import decision, matched, score
from provenance import ASSIGNMENT, NORMALIZATIONS, PRODUCER, envelope, plan, verified_teacher


def small():
    rows=[]
    for g,h,left in [(10,2,False),(20,4,True)]:
        for t in range(1,h+1):
            x,y=(80.,33.3) if left else (40.,20.); sign=-1 if left else 1
            rows.append(dict(game_id=g,play_id=1,nfl_id=3,frame_id=t,week=17 if not left else 18,horizon=h,release_x=x,release_y=y,player_role='Targeted Receiver',play_direction='left' if left else 'right',pred_x=x+sign*t,pred_y=y+2*sign*t))
    return pd.DataFrame(rows)


def test_features_axes_interpolation_release_and_masks():
    f=small(); lay=assemble(f.sample(frac=1,random_state=2),f.iloc[::-1]); x=lay.features
    np.testing.assert_allclose(x[:,2:4],[[40.,20.]]*2,atol=1e-12); np.testing.assert_array_equal(x[0,4:12],[.5,1.,1.,2.,1.5,3.,2.,4.]);np.testing.assert_allclose(x[:,12:],[[1.,2.,1.,2.]]*2)
    np.testing.assert_array_equal(lay.mask.sum(1),[2,4]); assert lay.basis[~lay.mask].count_nonzero()==0
    center,scale=train_scaler(x);model=Head(center,scale);xt=torch.tensor(x,dtype=torch.float32)
    assert model(xt,lay.basis).count_nonzero()==0
    with torch.no_grad(): model.net[-1].bias.copy_(torch.tensor([np.arctanh(1/3),0.]*4))
    out=model(xt,lay.basis).detach().numpy();np.testing.assert_allclose(out[lay.track,lay.step,0],.05*f.frame_id.to_numpy(),rtol=2e-7)
    assert out[...,1].sum()==0


def test_training_base_controls_its_own_features_without_future_labels():
    f=small();teacher=f.copy();teacher.pred_x+=2.;a=assemble(f,f);b=assemble(f.assign(x=np.nan,y='forbidden',earlier_x=1e90),teacher)
    np.testing.assert_array_equal(a.mask,b.mask);np.testing.assert_array_equal(a.play,b.play);assert (a.features[:,4:12]!=b.features[:,4:12]).any()
    np.testing.assert_allclose(b.base[:,0]-a.base[:,0],2.)
    center,scale=train_scaler(a.features);assert np.array_equal(center,a.features.mean(0));assert np.all(scale>0)
    m=Head(center,scale);before=m.center.clone();m(torch.tensor(b.features,dtype=torch.float32),b.basis);assert torch.equal(m.center,before)


@pytest.mark.parametrize('defect',['missing','duplicate','nan','gap','wrong_key','role_drift'])
def test_layout_fails_on_invalid_inputs(defect):
    obs=small();pred=obs.copy()
    if defect=='missing': pred=pred.iloc[1:]
    if defect=='duplicate': pred=pd.concat([pred,pred.iloc[:1]])
    if defect=='nan': pred.loc[0,'pred_x']=np.nan
    if defect=='gap': obs=obs.iloc[1:];pred=pred.iloc[1:]
    if defect=='wrong_key': pred.loc[0,'nfl_id']=4
    if defect=='role_drift':obs.loc[0,'player_role']='Defensive Coverage'
    with pytest.raises(ValueError):assemble(obs,pred)


def summary_fixture():
    frozen=plan();records=[]
    for f in frozen['folds']:
        n=f['fold'];steps=(12544-f['held_out_plays'])//64
        records.append(dict(schema='crossfit-fold-predictions-v1',fold=n,smoke=False,final_pass=120,model_kind='ema',raw_verified=True,held_out_plays=f['held_out_plays'],training_plays=12544-f['held_out_plays'],rows=f['held_out_rows'],prediction_keys_sha256=f['held_out_keys_sha256'],optimizer_updates=120*steps,ema_updates=90*steps,normalization_sha256=NORMALIZATIONS[n],assignment_sha256=ASSIGNMENT,raw_rmse_yards=1.,cached_rmse_yards=1.,identity_sha256=str(n)*64,predictions_sha256=str(n)*64,state_sha256=str(n)*64))
    return dict(rows=498849,games=240,assignment_sha256=ASSIGNMENT,fold_receipts=records),frozen


@pytest.mark.parametrize('field,value',[('smoke',True),('final_pass',2),('normalization_sha256','bad'),('optimizer_updates',0),('raw_verified',False),('prediction_keys_sha256','missing'),('model_kind','best'),('state_sha256','3'*64)])
def test_receipt_rejects_invalid_fold(field,value):
    r,f=summary_fixture();r['fold_receipts'][0][field]=value
    with pytest.raises(ValueError):envelope(r,f)


def test_missing_and_duplicate_folds():
    r,f=summary_fixture();r['fold_receipts'].pop()
    with pytest.raises(ValueError):envelope(r,f)
    r['fold_receipts'].append(copy.deepcopy(r['fold_receipts'][0]))
    with pytest.raises(ValueError):envelope(r,f)


def test_hashing_a_fake_receipt_is_insufficient(tmp_path):
    from provenance import sha
    r,_=summary_fixture();path=tmp_path/'teacher.parquet';df=small();df.assign(fold=1)[KEY+['week','fold','pred_x','pred_y']].to_parquet(path,index=False)
    r['teacher_sha256']=sha(path);rec=tmp_path/'receipt.json';rec.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='exact original keys'):verified_teacher(path,rec,df,df)
    with pytest.raises(ValueError,match='digest differs'):verified_teacher(path,rec,df,df,'0'*64)
    with pytest.raises(ValueError,match='exact original keys'):verified_teacher(path,rec,df,df,sha(rec))
    path.write_bytes(b'altered')
    with pytest.raises(ValueError,match='checksum differs'):verified_teacher(path,rec,df,df,sha(rec))


def test_real_smoke_artifact_cannot_be_accepted():
    smoke=PRODUCER/'runs/smoke';rec=smoke/'receipt.json'
    from provenance import sha
    with pytest.raises(ValueError,match='complete three-fold'):verified_teacher(smoke/'predictions.parquet',rec,None,None,sha(rec))


def test_training_pair_identity_binds_labels_and_order():
    a={k:1 for k in ('rows','tracks','plays','games','updates','initial_parameters_sha256','play_order_sha256','raw_keys_sha256','labels_sha256','parameters')};a['base_xy_sha256']='native';b=dict(a,base_xy_sha256='oof');matched(a,b)
    with pytest.raises(ValueError,match='labels_sha256'):matched(a,dict(b,labels_sha256='unmatched'))
    with pytest.raises(ValueError,match='Identical native'):matched(a,a)


def test_pooled_coordinate_rmse_and_game_cluster_interval(tmp_path):
    f=small();truth=f[KEY+['week']].assign(x=0.,y=0.);frame=f[KEY+['week','horizon']].copy()
    for name in ('champion','native','out_of_game'):
        frame[name+'_x']=0.;frame[name+'_y']=0.
    frame['native_x']=np.where(f.game_id==10,2.,4.)
    res=score(frame,truth,tmp_path);p=res['paired_game_bootstrap']['out_of_game_vs_native']
    assert p['games_won']==2;assert p['gain_yards']==pytest.approx(np.sqrt((2*4+4*16)/12)); assert p['ci95_yards']==pytest.approx([np.sqrt(2),np.sqrt(8)])
    assert 'help_on' in res['teacher_conclusion'];assert 'inconclusive' in decision([-.1,.1]);assert 'native_training_favored' in decision([-.1,-.01])


def test_head_gradients_ignore_padding():
    f=small();lay=assemble(f,f);center,scale=train_scaler(lay.features);model=Head(center,scale)
    y=torch.full((*lay.mask.shape,2),torch.nan);y[lay.mask]=2.;y.requires_grad_()
    pred=model(torch.tensor(lay.features,dtype=torch.float32),lay.basis);err=(pred-y)[lay.mask]
    assert err.isfinite().all();err.square().mean().backward();assert y.grad[~lay.mask].count_nonzero()==0 and torch.isfinite(model.net[-1].weight.grad).all()


def test_production_sized_native_values_with_fabricated_receipt_cannot_pass(tmp_path):
    # Exact key universe + independent checksum is insufficient without the real
    # producer artifacts. This test only calls the verifier, never fit or score.
    import subprocess
    from provenance import EXTRACT,sha
    r,f=summary_fixture();frozen=EXTRACT/'train_features.parquet'; cols=KEY+['week','pred_x','pred_y']; native=pd.read_parquet(frozen,columns=cols)
    fold_map={g:rec['fold'] for rec in f['folds'] for g in rec['held_out_games']};fraud=native.assign(fold=native.game_id.map(fold_map).astype('int64'))[KEY+['week','fold','pred_x','pred_y']]
    teacher=tmp_path/'teacher.parquet';fraud.to_parquet(teacher,index=False);r['teacher_sha256']=sha(teacher);rec=tmp_path/'receipt.json';rec.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='state verification failed|state-verified supervisor release'):
        verified_teacher(teacher,rec,native,native,sha(rec))
