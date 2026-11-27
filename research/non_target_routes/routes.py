"""Causal, heading-relative short continuations of Other Route Runner histories."""
import numpy as np


def chord(prefix, lag=3):
    n = min(lag, prefix.shape[1]-1)
    return (prefix[:, -1] - prefix[:, -1-n]) / (.1*n) if n else np.zeros_like(prefix[:, -1])


def features(prefix):
    """prefix[N,T,2] in attack-right yards; output also includes physical heading axes."""
    n, t, _ = prefix.shape
    pos = prefix[:, -1]; v = chord(prefix); speed=np.linalg.norm(v,axis=1)
    direction = v / np.maximum(speed[:,None],.5)
    direction[speed < .5] = (1., 0.)
    axes = np.stack([direction, direction[:,::-1]*[-1.,1.]],axis=1)
    def local(values): return np.einsum('nd,nkd->nk',values,axes)
    vs = [local(chord(prefix, lag))/8 for lag in (1,3,6,10)]
    past = local(chord(prefix[:,:-3]))/8 if t>3 else np.zeros((n,2))
    dv = vs[1]-past
    x=np.column_stack([np.ones(n), pos/[120.,53.3], direction, np.full(n,min(t,48)/48),*vs,past,dv,
                       vs[1][:,0]**2,dv**2,dv[:,0]*dv[:,1],local(np.column_stack([120.-pos[:,0],26.65-pos[:,1]]))/60])
    return x, v, axes


def historical_examples(histories):
    """Vectorize histories of equal observed length. The final frame never supplies a label."""
    groups={}
    for game,xy in histories:
        if not len(xy):continue
        groups.setdefault(xy.shape[1],[]).append((np.full(len(xy),game),xy))
    for steps, chunks in sorted(groups.items()):
        game=np.concatenate([g for g,_ in chunks]);xy=np.concatenate([v for _,v in chunks])
        for cut in range(2,steps-1,5):
            lead=min(12,steps-1-cut)
            x,v,axes=features(xy[:,:cut]);t=np.arange(1,lead+1)*.1
            delta=xy[:,cut:cut+lead]-xy[:,cut-1:cut]
            residual=delta/t[None,:,None]-v[:,None]
            target=np.einsum('nhd,nkd->nhk',residual,axes)
            yield game,x,target,axes,v,delta


def fit_ridges(histories, fold_map):
    d=features(np.zeros((1,2,2)))[0].shape[1]
    gram=np.zeros((4,12,d,d)); cross=np.zeros((4,12,d,2)); count=np.zeros((4,12),int)
    keys=np.array(sorted(fold_map)); folds=np.array([fold_map[k] for k in keys])
    for games,x,y,*_ in historical_examples(histories):
        f=folds[np.searchsorted(keys,games)]
        for fold in np.unique(f):
            use=f==fold; xx=x[use]; yy=y[use];h=yy.shape[1]
            gram[fold,:h] += xx.T@xx
            cross[fold,:h] += (xx.T@yy.reshape(len(xx),-1)).reshape(d,h,2).transpose(1,0,2)
            count[fold,:h] += len(xx)
    models=[]
    for holdout in range(5):  # 0..3 OOF, 4 uses all four training folds
        keep=np.arange(4)!=holdout; g=gram[keep].sum(0);rhs=cross[keep].sum(0)
        # Equivalent to RMS standardization per column and 0.01*n ridge in standardized space.
        penalty=.01*np.diagonal(g,axis1=1,axis2=2).copy();penalty[:,0]=0
        idx=np.arange(d);g[:,idx,idx]+=penalty
        models.append(np.linalg.solve(g,rhs))
    if not np.isfinite(models).all() or np.min(count)==0:raise ValueError('Invalid runner regression')
    return np.stack(models),count


def continue_routes(prefix, weights, horizon):
    x,v,axes=features(prefix);t=np.arange(1,horizon+1)*.1
    constant=v[:,None]*t[None,:,None]; h=min(horizon,12)
    if prefix.shape[1] == 1:
        return constant, constant.copy()
    resid=8*np.tanh(np.einsum('nf,hfd->nhd',x,weights[:h])/8.)
    resid=np.einsum('nhk,nkd->nhd',resid,axes)
    learned=constant.copy();learned[:,:h]+=t[None,:h,None]*resid
    if horizon>12:
        term_v=(learned[:,11]-learned[:,8])/.3
        learned[:,12:]=learned[:,11:12]+term_v[:,None]*(t[12:]-1.2)[None,:,None]
    return constant,learned


def assign(defenders, runners, ids):
    """Nearest runner at release. Numeric ID resolves ties deterministically."""
    if not len(ids):return np.full(len(defenders),-1,int),0
    order=np.argsort(ids);dist=((defenders[:,None]-runners[order][None])**2).sum(-1)
    ties=int(((dist==dist.min(1,keepdims=True)).sum(1)>1).sum())
    return order[dist.argmin(1)],ties
