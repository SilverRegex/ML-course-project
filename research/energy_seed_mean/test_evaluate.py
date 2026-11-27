"""A small final-callback rehearsal: distinct seeds cancel errors in physical coordinates."""
import json

import numpy as np
import pandas as pd
import pytest

import evaluate as ev


def test_three_member_shape_and_finiteness():
    x = np.zeros((3,3,7,2))
    for invalid in (x[:2], x.transpose(0,2,1,3), np.full_like(x,np.nan)):
        with pytest.raises(ValueError): ev.average(invalid)


def test_complete_comparison_seals_before_raw_reads(tmp_path, monkeypatch):
    energy, base, final = [tmp_path/p for p in ('energy','base','score')]
    energy.mkdir(); (base/'final').mkdir(parents=True); final.mkdir()
    monkeypatch.setattr(ev, 'ENERGY', energy); monkeypatch.setattr(ev,'CHAMPION',base)
    games=np.repeat(np.arange(4),3); data=pd.DataFrame(dict(game_id=games,play_id=1,nfl_id=2,frame_id=np.tile([1,10,11],4),week=17+games//2,horizon=11,player_role='Defensive Coverage'))
    y=np.column_stack([games*.4, games-.5]); width=len(y)
    v=np.stack([np.stack([y+shift,y+1.,y+1.5]) for shift in (-.5,0,.5)]); corridor_ids=['a','b','c']
    def member(seed,expected):
        assert expected==str(seed)
        rec={'inputs':{'role_sha256':str(seed),'corridor_result_sha256':corridor_ids[seed]},
             'rmse_yards':{n:float(np.sqrt(((p-y)**2).mean())) for n,p in zip(ev.ARMS,v[seed],strict=True)}}
        return data,v[seed],rec,{}
    monkeypatch.setattr(ev,'member',member); monkeypatch.setattr(ev,'expected_fixture',lambda:'0')
    ev.dump(energy/'confirmation.json',dict(protocol_sha256=ev.ENERGY_PROTO,seeds={str(s):dict(result_sha256=str(s)) for s in (1,2)}))
    bp=base/'final'; c=data.copy();c[['original_champion_x','original_champion_y']]=y+2;c[['moving_x','moving_y']]=v.mean(0)[2]
    c.to_parquet(bp/'forecasts.parquet',index=False); seal=dict(member_result_sha256=corridor_ids,protocol_sha256=ev.ENSEMBLE_PROTO,forecast_sha256=ev.sha(bp/'forecasts.parquet'))
    ev.dump(bp/'seal.json',seal);ev.dump(bp/'result.json',dict(seal=seal,ensemble_scores={'original_champion':{'all':2.}}));ev.dump(base/'status.json',dict(stage='complete',result_sha256=ev.sha(bp/'result.json')))
    def truth(_):
        assert (final/'sealed.json').is_file(); assert ev.read(final/'sealed.json')['physical_forecast_sha256']==ev.sha(final/'forecasts.parquet')
        return data.assign(x=y[:,0],y=y[:,1]),{}
    monkeypatch.setattr(ev,'read_truth',truth);monkeypatch.setattr(ev,'checked_bytes',lambda *args:json.dumps({}).encode())
    ev.run(final);r=ev.read(final/'result.json');s=r['scores']['all'];assert s['rows']==width and s['rmse']['player_energy']<1e-15
    assert s['energy_gains']['mean_mse']['improvement_yards']==pytest.approx(1.)
    assert r['diversity_coordinate_mse']['player_energy']==pytest.approx(1/6)
    assert r['target_reached'] and sum(pd.read_csv(final/'games.csv').query('subset == "all"').rows)==width
