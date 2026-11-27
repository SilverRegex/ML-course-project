import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research/origin_innovation'))
from fit import fit,apply_update


def test_linear_update_preserves_basis_change_and_ineligible_rows():
    rng=np.random.default_rng(47)
    x=rng.normal(size=(300,2,3)); weights=np.array([.35,-.22,.17]);y=x@weights
    c=fit(x,y)
    assert np.linalg.norm(c-weights)<.02 and np.linalg.norm(x@c-y)<.025*np.linalg.norm(y)
    q=np.array([[0.,1.],[-1.,0.]])
    rotated=np.einsum('ij,njk->nik',q,x); np.testing.assert_allclose(fit(rotated,y@q.T),c,rtol=0,atol=1e-12)
    b=rng.normal(size=(3,2));x[:2]=0
    np.testing.assert_array_equal(apply_update(b,x[:3],c)[:2],b[:2]); assert apply_update(b,x[:3],c).shape==b.shape


def test_single_control_does_not_consume_prefix_or_development_labels():
    rng=np.random.default_rng(3);x=rng.normal(size=(60,2,3));base=rng.normal(size=(60,2));c=np.array([.25])
    z=apply_update(base,x,c); x[:,:,1:]=np.nan
    np.testing.assert_array_equal(z,apply_update(base,x,c)); np.testing.assert_allclose(z,base+.25*x[:,:,0]); assert np.all(np.isfinite(z))
