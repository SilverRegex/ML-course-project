"""Contract and numerics of the single-pass four-path gateway callback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.role_energy_serving import gateway
from research.role_energy_serving.predictor import RoleEnergyPredictor, serving


@pytest.fixture(scope='module')
def server():
    torch.set_num_threads(1)
    return RoleEnergyPredictor()


@pytest.fixture(scope='module')
def scene():
    req=pd.read_csv(ROOT/'data/raw/test.csv');obs=pd.read_csv(ROOT/'data/raw/test_input.csv');key=req.iloc[0][serving.KEYS[:2]]
    return tuple(f[(f.game_id==key.game_id)&(f.play_id==key.play_id)].reset_index(drop=True) for f in (req,obs))


def test_one_pass_native_first_weighted_mean_and_order(server,scene):
    req,obs=scene;counts=[];handle=server.corridor.model.backbone.encoder.register_forward_hook(lambda *args: counts.append(1))
    try:
        out=server.forecast(req,obs)
    finally:
        handle.remove()
    assert counts==[1] and out.offsets.shape==(len(req),4,2) and out.probabilities.shape==(4,)
    assert np.all(out.probabilities>0);np.testing.assert_allclose(out.probabilities.sum(),1.,rtol=0,atol=1e-15)
    native=server.corridor.predict(req,obs).to_numpy();np.testing.assert_array_equal(out.native,native)
    expectation=sum(out.probabilities[k]*(native+out.offsets[:,k]) for k in range(4))
    np.testing.assert_allclose(out.coordinates,expectation,rtol=0,atol=1e-12)
    assert (np.abs(out.coordinates.to_numpy()-native)>1e-4).any()
    order=np.random.default_rng(541).permutation(len(req)); shuffled=server.predict(req.iloc[order].assign(x=np.inf),obs.sample(frac=1,random_state=71).assign(future_y=np.nan))
    np.testing.assert_array_equal(shuffled.to_numpy(),out.coordinates.to_numpy()[order])


def test_field_reflection_and_weights(server,scene):
    req,obs=scene;old=server.forecast(req,obs); flipped=obs.copy();flipped['play_direction']='right' if flipped.play_direction.iat[0]=='left' else 'left'
    for col,end in [('x',120.),('y',53.3),('ball_land_x',120.),('ball_land_y',53.3)]:flipped[col]=end-obs[col]
    for col in ('dir','o'):flipped[col]=(obs[col]+180)%360
    new=server.forecast(req,flipped);np.testing.assert_allclose(new.coordinates,serving.FIELD-old.coordinates.to_numpy(),rtol=0,atol=2e-5)
    np.testing.assert_allclose(new.probabilities,old.probabilities,rtol=0,atol=1e-6);np.testing.assert_allclose(new.offsets,-old.offsets,rtol=0,atol=2e-5)


@pytest.mark.parametrize('horizon',[1,48])
def test_supported_horizon_boundaries_and_single_target(server,scene,horizon):
    req,obs=scene;obs=obs.copy();obs['player_to_predict']=obs.player_role.eq('Targeted Receiver');obs['num_frames_output']=horizon
    receiver=obs[obs.player_to_predict].iloc[0];req=pd.DataFrame(dict(game_id=receiver.game_id,play_id=receiver.play_id,nfl_id=receiver.nfl_id,frame_id=np.arange(horizon,0,-1)))
    out=server.forecast(req,obs);assert out.coordinates.shape==(horizon,2) and np.isfinite(out.coordinates).all().all()


def test_invalid_request_precedes_forward(server,scene):
    req,obs=scene;calls=[];handle=server.corridor.model.register_forward_hook(lambda *_:calls.append(1))
    try:
        with pytest.raises(ValueError,match='Missing or unexpected'):server.predict(req.iloc[:-1],obs)
    finally:handle.remove()
    assert not calls


def test_bad_energy_weights_rejected_before_loading(tmp_path):
    p=tmp_path/'bad.pt';p.write_bytes(b'incorrect');
    with pytest.raises(ValueError,match='checksum'):RoleEnergyPredictor(energy_path=p)


def test_isolation_of_overlapping_calls(server,scene):
    req,obs=scene;q=req.iloc[::-1];before=server.predict(req,obs)
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(server.predict,req,obs);b=pool.submit(server.predict,q,obs)
        np.testing.assert_array_equal(a.result(),before);np.testing.assert_array_equal(b.result(),before.iloc[::-1])
    assert not server.corridor.model.backbone.encoder._forward_hooks


def test_gateway_returns_official_polars_schema(monkeypatch,server,scene):
    req,obs=scene;monkeypatch.setattr(gateway,'_predictor',lambda:server)
    out=gateway.predict(pl.from_pandas(req),pl.from_pandas(obs));assert out.schema=={'x':pl.Float64,'y':pl.Float64} and out.height==len(req)
