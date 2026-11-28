"""Continuous closest-approach features at release, in the original field axes."""
import numpy as np


def encounter_basis(path, peer_xy, peer_velocity, teammate):
    """Return [H, xy, 8] motion-response vectors and qualifying encounter counts.

    The focal path includes its release at index 0; peer velocities are yards/second.
    Columns are runner, then teammate; within each group brake/sidestep, each
    with a rising and a transient response. No future peer observation is an input.
    """
    path, xy, vel = (np.asarray(v, dtype=np.float64) for v in (path, peer_xy, peer_velocity))
    side = np.asarray(teammate)
    if (path.ndim != 2 or path.shape[1] != 2 or not 2 <= len(path) <= 49 or
            xy.ndim != 2 or xy.shape[1] != 2 or vel.shape != xy.shape or side.shape != (len(xy),) or
            side.dtype != np.bool_ or not all(np.isfinite(v).all() for v in (path,xy,vel))):
        raise ValueError('Expected a finite focal path and aligned peer positions, velocities and sides')
    h=len(path)-1; out=np.zeros((h,2,8)); counts=np.zeros(2, dtype=int)
    if not len(xy):return out,counts
    clock=np.arange(h+1,dtype=float)*.1
    gap=path[None]-xy[:,None]-clock[None,:,None]*vel[:,None]
    a=gap[:,:-1]; d=np.diff(gap,axis=1); d2=np.einsum('mhi,mhi->mh',d,d)
    fraction=np.clip(np.divide(-np.einsum('mhi,mhi->mh',a,d),d2,out=np.zeros_like(d2),where=d2>0),0.,1.)
    closest=a+fraction[:,:,None]*d
    dist2=np.einsum('mhi,mhi->mh',closest,closest)
    # The same boundary can be represented by two adjacent segments. Select its earliest segment.
    ix=(dist2<=dist2.min(axis=1,keepdims=True)+1e-12).argmax(axis=1);m=np.arange(len(xy))
    at=(ix+fraction[m,ix])*.1;dist=np.sqrt(dist2[m,ix]); step=np.diff(path,axis=0)[ix]; norm=np.linalg.norm(step,axis=1)
    keep=(at>0)&(dist<4.5)&(norm>=.05)
    heading=np.divide(step,norm[:,None],out=np.zeros_like(step),where=norm[:,None]>0)
    normal=np.column_stack((-heading[:,1],heading[:,0])); side_slip=normal*np.tanh((closest[m,ix]*normal).sum(1))[:,None]
    direction=np.stack((-heading,side_slip),axis=1);u=np.maximum(0.,clock[None,1:]-np.maximum(0.,at-.3)[:,None]);rise=-np.expm1(-u/.25)
    response=np.stack((u-.25*rise,.25*rise**2),axis=-1)
    for j, group in enumerate((~side,side)):
        active=group&keep;counts[j]=active.sum()
        if not active.any():continue
        w=np.exp(-.5*(dist[active]/1.5)**2);w/=max(w.sum(),1.)
        out[:,:,4*j:4*j+4]=np.einsum('m,mki,mhb->hikb',w,direction[active],response[active]).reshape(h,2,4)
    return out,counts
