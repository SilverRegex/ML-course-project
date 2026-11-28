import numpy as np
from research.route_encounters.geometry import encounter_basis


def test_continuous_crossing_and_no_target_peer_motion():
    # Only an interpolated time puts both players at (0.55,0), at t=.55.
    t=np.arange(11)*.1;path=np.column_stack((t,np.zeros_like(t)));xy=np.array([[.55,5.5]]);vel=np.array([[0.,-10.]])
    a,num=encounter_basis(path,xy,vel,np.array([False]));static,none=encounter_basis(path,xy,0*vel,np.array([False]));assert tuple(num)==(1,0) and not none.any() and not static.any()
    u=np.maximum(0.,t[1:]-.25);np.testing.assert_allclose(a[:,0,0],-(u+.25*np.expm1(-u/.25)),atol=1e-12);np.testing.assert_allclose(a[:,0,1],-.25*np.expm1(-u/.25)**2,atol=1e-12);np.testing.assert_allclose(a[:,:,2:],0,atol=1e-12)


def test_transform_covariance_and_exclusions():
    t=np.arange(13)*.1;path=np.column_stack((4*t,t*t));xy=np.array([[2.,1.3],[3.,-1.]]);v=np.array([[0.,-.5],[-1.,1.4]]);side=np.array([True,False]);a,n=encounter_basis(path,xy,v,side)
    for mat in (np.array([[0.,1.],[-1.,0.]]),np.diag([-1.,1.])):
        b,m=encounter_basis(path@mat+80.,xy@mat+80.,v@mat,side);np.testing.assert_array_equal(m,n);np.testing.assert_allclose(b,np.einsum('hdk,de->hek',a,mat),atol=2e-12)
    z,k=encounter_basis(path[:2],path[:1],np.zeros((1,2)),np.array([False]));assert not k.any() and not z.any()
    slow=np.column_stack((.2*t,0*t));z,k=encounter_basis(slow,slow[-1:],np.zeros((1,2)),np.array([True]));assert not k.any() and not z.any()
