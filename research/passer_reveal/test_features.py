import numpy as np
from features import cues


def fixture(angles,others=True):
    roles=np.array(['Passer','Targeted Receiver','Other Route Runner','Defensive Coverage']);p=np.tile([[0.,0.],[10.,0.],[0.,10.],[4.,4.]],(12,1,1)).transpose(1,0,2);o=np.zeros((4,12));o[0]=angles
    if not others:roles[2]='Defensive Coverage'
    return cues(p,o,roles,np.array([False,True,False,True]),15,np.array([10.,0.]),1)[1][3][1]


def test_turn_toward_target_only_in_true_history():
    x=fixture([0.]*8+[90.]*4);y=fixture([90.]*12)
    for a in ('uniform','fixed'):np.testing.assert_array_equal(x[a],y[a])
    np.testing.assert_array_equal(y['fixed'],y['sequence']);np.testing.assert_array_equal(x['sequence'][:5],x['fixed'][:5]);assert x['sequence'][4]>.99
    assert abs(x['sequence'][-1]-.4)<1e-12 and abs(x['fixed'][-1]-1.2)<1e-12
    assert x['sequence'][14]<.5<y['sequence'][14]


def test_only_possible_runner_makes_the_three_views_equal():
    x=fixture(np.linspace(0,270,12),False)
    np.testing.assert_array_equal(x['uniform'],x['sequence']);np.testing.assert_array_equal(x['uniform'],x['fixed'])
