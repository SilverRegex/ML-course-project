import numpy as np
import pytest
from screen import Bank,chord


def insert(bank,play,x):
    bank.add(play,np.arange(3),np.array([True,True,False]),np.array(['Defensive Coverage','Defensive Coverage','Other Route Runner']),np.tile(np.array([x,2*x,-x])[:,None],(1,7)))


def test_only_previously_seen_lower_ids_match_and_query_never_mutates_history():
    bank=Bank();insert(bank,11,4);insert(bank,23,1000);n,history=bank.query(20,0,True,np.zeros(7));assert n==1;np.testing.assert_allclose(history[0],1.2);np.testing.assert_allclose(history[1],.8);assert bank.query(20,0,False,np.zeros(7))[0]==0;assert bank.query(10,0,True,np.zeros(7))[0]==0
    with pytest.raises(ValueError):insert(bank,11,5)
    for k in range(30,40):insert(bank,k,1)
    n,x=bank.query(42,0,True,np.zeros(7));assert n==8;np.testing.assert_allclose(x[1],8/12);assert Bank().query(42,0,True,np.zeros(7))[0]==0


def test_chord_starts_from_last_observed_frame():
    t=(np.arange(9)-8)*.1;v=np.stack((t,2*t),1)[None];last,change=chord(v);np.testing.assert_allclose(last[0],[1,2]);np.testing.assert_allclose(change,0,atol=1e-14)
