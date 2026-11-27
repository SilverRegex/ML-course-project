"""Checks independent raw-track proxy definitions and risk-row construction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'research/proxy_targets'))
from training_table import first_pair, make_features, make_labels
from screen import design, MOTION, GEOMETRY


def test_constant_motion_zero_even_on_mirrored_field():
    history = np.stack([np.arange(-6,1)*.5,np.zeros(7)],1)[None]
    future = np.stack([np.arange(1,13)*.5,np.zeros(12)],1)[None]
    rh,rf = history*.55+7,future*.55+7
    ball=np.array([[12.,4.]])
    args=history,future,rh,rf,ball
    target=make_labels(*args,np.array([12])); assert np.allclose(target,0)
    future=future.copy();future[0,9:,1]+=3
    args=history,future,rh,rf,ball
    target=make_labels(*args,np.array([12])); assert abs(target.ball_gap.item())>.01
    mirror=[x*np.array([-1,1])+np.array([120,2]) for x in args]
    assert np.allclose(make_labels(*mirror,np.array([12])),target)
    assert np.allclose(make_features(history,rh,ball,np.array([12])),make_features(mirror[0],mirror[2],mirror[-1],np.array([12])))


def test_one_confirmation_frame_and_no_future_feature_columns():
    changed=np.array([[0,1,1,1],[0,0,1,1],[0,1,1,0]],bool)
    assert first_pair(changed,np.array([3,3,2])).tolist()==[2,0,0]
    table=pd.DataFrame(np.ones((2,len(MOTION+GEOMETRY))),columns=MOTION+GEOMETRY).assign(game_id=[10,20],horizon=[4,5],turn=[2,0],brake=[0,3],receiver_gap=1,ball_gap=1)
    _,x,y,game,tracks=design(table,'turn'); assert tracks==2 and game.tolist()==[10,10,20,20,20,20]
    assert y.tolist()==[0,1,0,0,0,0] and x[:,-1].tolist()==[1,2,1,2,3,4]
    altered=table.assign(brake=99,receiver_gap=-2,ball_gap=-2); assert np.array_equal(x,design(altered,'turn')[1])
