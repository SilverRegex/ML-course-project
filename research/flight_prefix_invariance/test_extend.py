from dataclasses import dataclass
import numpy as np
from research.flight_prefix_invariance.predict import extend

@dataclass
class P:
    horizon:int;roles:np.ndarray;targets:int;release:np.ndarray;landing:np.ndarray;ball:np.ndarray;left:bool

def test_real_horizontal_flight_preserved_at_every_original_time_on_both_sides():
    q=np.array([44.,12.]);l=np.array([62.,35.]);p=P(10,np.array(['Defensive Coverage','Passer']),1,np.array([[9.,1.],q]),l,l.copy(),False)
    for left in (False,True):
        p.left=left;f,d=extend(p);t=np.arange(1,p.horizon+1)[:,None];np.testing.assert_allclose(q+t/p.horizon*(l-q),q+t/f.horizon*(f.landing-q));assert (f.horizon,d.horizon)==(13,13);np.testing.assert_array_equal(d.landing,l);np.testing.assert_allclose(f.ball,([120.,53.3]-f.landing) if left else f.landing,rtol=1e-6);assert d.release is p.release and f.release is p.release
    p.horizon=39;assert extend(p) is None
    p.horizon=10;p.landing=np.array([120.,35.]);assert extend(p) is None
    p.landing=l;p.roles[0]='Targeted Receiver';assert extend(p) is None
