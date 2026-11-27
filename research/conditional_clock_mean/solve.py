"""Choose one convex average of timing trajectories by minimizing estimated squared risk."""
import numpy as np


def simplex(x):
    ordered = np.sort(x, axis=1)[:, ::-1]
    offset = (ordered.cumsum(1) - 1.) / np.arange(1, x.shape[1]+1)
    active = (ordered > offset).sum(1) - 1
    return np.maximum(x - offset[np.arange(len(x)), active, None], 0.)


def solve(gram, cross):
    """Regularized quadratic on each simplex, with normalized Frank-Wolfe gap certificate."""
    if gram.ndim!=3 or gram.shape[1]!=gram.shape[2] or cross.shape!=gram.shape[:2]:
        raise ValueError('Expected one square Gram matrix and cross term per query')
    if not np.isfinite(gram).all() or not np.isfinite(cross).all():raise ValueError('Nonfinite inputs')
    size=gram.shape[1];eye=np.eye(size);identity=eye[0];result=np.tile(identity,(len(gram),1));max_gap=0.;max_iter=0
    for start in range(0,len(gram),256):
        g=gram[start:start+256];b=cross[start:start+256];scale=np.diagonal(g,axis1=1,axis2=2).mean(1)
        valid=scale>0
        if not valid.any():continue
        a=g[valid]/scale[valid,None,None]+.1*eye
        q=b[valid]/scale[valid,None]+.1*identity
        # Infinity norm bounds the largest eigenvalue. The .1 identity term
        # lower-bounds the smallest; use the corresponding accelerated step.
        lip=np.abs(a).sum(2).max(1,keepdims=True)
        momentum=(np.sqrt(lip)-np.sqrt(.1))/(np.sqrt(lip)+np.sqrt(.1))
        w=np.tile(identity,(len(q),1));v=w.copy()
        mv=lambda z:(a@z[...,None])[...,0]
        for step in range(1,901):
            nxt=simplex(v-(mv(v)-q)/lip);v=nxt+momentum*(nxt-w);w=nxt
            if step%20==0:
                grad=mv(w)-q;gap=((grad*w).sum(1)-grad.min(1))/np.maximum(1.,np.abs(q).max(1))
                if gap.max()<1e-7:break
        else:raise ArithmeticError(f'Quadratic solver failed its gap criterion: {gap.max()}')
        result[start:start+len(g)][valid]=w;max_gap=max(max_gap,float(gap.max()));max_iter=max(max_iter,step)
    if result.min() < 0 or not np.allclose(result.sum(1),1,atol=1e-12,rtol=0):raise ArithmeticError('Invalid weights')
    return result,dict(max_normalized_gap=max_gap,max_iterations=max_iter)
