"""Model-implied line of sight from a release-time proposal, in original field yards."""
import numpy as np
from scipy.special import expit


def wrapped(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))


def backward(v):
    return np.diff(v,axis=1,prepend=v[:,:1])/.1


def bounded_vector(v):
    return v/np.maximum(1.,np.linalg.norm(v,axis=-1,keepdims=True))


def features(path,passer,landing,horizons,orientation,diagnostics=False):
    """path[:,0] is observed release. Each subsequent xy is a role+corridor proposal."""
    t=.1*np.arange(path.shape[1])[None,:]; T=horizons[:,None]*.1;u=np.minimum(t/T,1.)
    B=landing[:,None]+(1-u[...,None])*(passer-landing)[:,None]
    z=2*(1-u)+u+.5*10.73*T**2*u*(1-u)
    rel=B-path; distance=np.linalg.norm(rel,axis=-1); orient_ok=np.isfinite(orientation)
    theta=np.deg2rad(np.where(orient_ok,orientation,0.));f=np.stack((np.sin(theta),np.cos(theta)),axis=-1)[:,None]
    az_ok=(distance>=1e-6)&orient_ok[:,None];dot=(f*rel).sum(-1);cross=f[...,0]*rel[...,1]-f[...,1]*rel[...,0]
    b=np.arctan2(cross,dot);e=np.arctan2(z-1.7,distance)
    db=wrapped(np.diff(b,axis=1,prepend=b[:,:1]))/.1
    db=np.where(az_ok & np.concatenate([az_ok[:,:1],az_ok[:,:-1]],1),db,0.)
    cos_b=np.where(az_ok,np.cos(b),0.); de=backward(e)
    factor=np.where(az_ok,expit((cos_b-np.cos(np.deg2rad(80.)))/.15),1.)*expit((e+.35)/.15)*expit((1.22-e)/.20)
    factor=np.where(orient_ok[:,None],factor,1.)
    vel=backward(path);dg=landing[:,None]-path; rr=np.tanh(backward(distance)/10.)
    def stack(*args):return np.stack(np.broadcast_arrays(*args),axis=-1)
    common=stack(t/3,T/3,u,distance/30)
    control=stack(np.exp(-distance/10),np.exp(-t/.5),rr,(T-t)/3)
    view=np.where(orient_ok[:,None,None],stack(cos_b,e/(np.pi/2),np.tanh(np.abs(db)/4),np.tanh(de/4)),0.)
    response=stack(rr,np.linalg.norm(vel,axis=-1)/10,np.linalg.norm(path-path[:,:1],axis=-1)/15,np.linalg.norm(dg,axis=-1)/30)
    vectors=np.concatenate((bounded_vector(rel),bounded_vector(vel/10),bounded_vector(dg)),axis=-1)
    rate=3*expit((35-distance)/8)
    packed=np.concatenate((common,control,view,response,vectors,factor[...,None],rate[...,None]),-1)[:,1:].astype('float32')
    if not np.isfinite(packed).all():raise ValueError('Nonfinite geometric features')
    if diagnostics:return packed,dict(bearing=b,elevation=e,bearing_rate=db,elevation_rate=de,view_factor=factor)
    return packed
