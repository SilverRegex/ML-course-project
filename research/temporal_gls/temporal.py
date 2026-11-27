"""Train-only temporal correlation estimates and a masked physical GLS objective."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/temporal_gls'
KEYS = ['game_id', 'play_id', 'nfl_id', 'frame_id']
ROLES = ('Defensive Coverage', 'Targeted Receiver')
PROTOCOL = '75b7a80eace388dca29d7698766e9af6bf03fb817c2118965734f6cae4139534'
INPUTS = {'train_features.parquet': '684ed0522b8ab53b1ecf12d08bdefa9c26fda470aaf145cb2f75cb54d9914640',
          'train_labels.parquet': 'd8278292c600d18702150643f95f2d65adf4daca42ad0978352ff02259a73c84'}


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def estimate(errors, valid):
    """Pairwise-complete correlation of two-coordinate residuals, then shrinkage."""
    observed = valid.astype(np.float64)
    if errors.shape != (*valid.shape, 2) or not np.isfinite(errors[valid]).all():
        raise ValueError('Invalid residual table')
    n = observed.T @ observed
    denominator = np.maximum(n, 1)
    cross = np.zeros_like(n)
    variance = np.zeros_like(n)
    for axis in range(2):
        e = np.where(valid, errors[...,axis], 0.)
        sums = e.T @ observed
        cross += e.T @ e - sums*sums.T/denominator
        variance += (e**2).T @ observed - sums**2/denominator
    norm = np.sqrt(np.maximum(variance,0)*np.maximum(variance.T,0))
    raw = np.divide(cross, norm, out=np.zeros_like(n), where=norm>0).clip(-1,1)
    empirical = np.where(n>=32, raw*n/(n+128), 0.)
    np.fill_diagonal(empirical,1.)
    eigen, vectors = np.linalg.eigh(empirical)
    projected = (vectors * np.maximum(eigen,1e-6)) @ vectors.T
    scales = np.sqrt(projected.diagonal())
    corr = .75 * projected/(scales[:,None]*scales[None,:]) + .25*np.eye(n.shape[0])
    return corr, raw, n.astype('int64'), eigen


def training_matrices():
    if digest(HERE/'protocol.md')!=PROTOCOL:raise ValueError('Protocol changed')
    directory=ROOT/'runtime/origin_innovation/extraction'
    for filename,expected in INPUTS.items():
        if digest(directory/filename)!=expected:raise ValueError('Training artifact checksum mismatch')
    features=pd.read_parquet(directory/'train_features.parquet', columns=KEYS+['week','horizon','player_role','play_direction','pred_x','pred_y'])
    labels=pd.read_parquet(directory/'train_labels.parquet',columns=KEYS+['x','y'])
    if not features[KEYS].equals(labels[KEYS]) or features.duplicated(KEYS).any():raise ValueError('Training forecast/label alignment')
    if (set(features.week)!=set(range(1,17)) or features.game_id.nunique()!=240 or len(features)!=498849
        or len(features[KEYS[:2]].drop_duplicates())!=12544 or set(features.player_role)!=set(ROLES)):
        raise ValueError('Wrong training universe')
    if not features.play_direction.isin(['left','right']).all():raise ValueError('Unknown direction')
    for axis in 'xy':
        features['e_'+axis]=(features['pred_'+axis]-labels[axis])*np.where(features.play_direction.eq('right'),1.,-1.)
    matrices={}; details={}; arrays={}
    for role_id,role in enumerate(ROLES):
        part=features[features.player_role.eq(role)]
        tracks=part.groupby(KEYS[:3],sort=False).ngroup().to_numpy(); t=part.frame_id.to_numpy()-1
        if t.min()<0 or t.max()>=48:raise ValueError('Unexpected temporal index')
        err=np.full((tracks.max()+1,48,2),np.nan)
        err[tracks,t]=part[['e_x','e_y']].to_numpy(); valid=np.isfinite(err).all(2)
        lengths=valid.sum(1)
        if (not np.array_equal(valid,np.arange(48)<lengths[:,None]) or not np.array_equal(lengths[tracks],part.horizon)
                or valid.sum()!=len(part)):raise ValueError('Track does not match full request prefix')
        corr,raw,n,eig=estimate(err,valid);matrices[role]=corr
        for label,value in [('raw',raw),('correlation',corr),('pair_count',n)]:arrays[f'role{role_id}_{label}']=value
        details[role]=dict(trajectories=len(err),rows=len(part),empirical_min_eigen_before_projection=float(eig.min()),
                           eigen_range=np.linalg.eigvalsh(corr)[[0,-1]].tolist(),
                           pairs=[dict(frames=[i,j],tracks=int(n[i-1,j-1]),raw=float(raw[i-1,j-1]),regularized=float(corr[i-1,j-1]))
                                  for i,j in [(1,2),(5,6),(5,10),(10,11),(10,20),(20,21),(30,40),(47,48)]])
    file=RUNTIME/'train_correlations.npz';np.savez_compressed(file,**arrays)
    return matrices, dict(roles=details,inputs_sha256=INPUTS,protocol_sha256=PROTOCOL,matrices_sha256=digest(file))


def marginal_precision(corr, selected):
    selected=np.asarray(selected,dtype=int)
    if selected.ndim!=1 or not len(selected) or len(set(selected))!=len(selected):raise ValueError('Need unique valid frames')
    sub=corr[np.ix_(selected,selected)]
    lower=np.linalg.cholesky(sub)
    inverse_lower=np.linalg.solve(lower,np.eye(len(selected)))
    precision=inverse_lower.T @ inverse_lower
    return precision * (len(selected)/np.trace(precision))


class TemporalLoss:
    """The request layout is a prefix. Every role/length uses its own marginal inverse."""
    def __init__(self, matrices):
        capacity = matrices[ROLES[0]].shape[0]
        table=np.zeros((2,capacity+1,capacity,capacity))
        for r,role in enumerate(ROLES):
            for h in range(1,capacity+1):
                table[r,h,:h,:h]=marginal_precision(matrices[role],np.arange(h))
        self.precision=torch.from_numpy(table)

    def __call__(self,mean,target,std,mask,role_ids):
        lengths=mask.sum(1)
        if (mask.dtype!=torch.bool or not lengths.gt(0).all() or not torch.equal(mask,torch.arange(mask.shape[1])<lengths[:,None])
                or role_ids.shape!=lengths.shape or not ((role_ids==0)|(role_ids==1)).all()):raise ValueError('Invalid packed request')
        valid_error=(mean[mask]-target[mask])*std
        error=mean.new_zeros(mean.shape)
        error[mask]=valid_error
        weight=self.precision[role_ids,lengths].to(mean.dtype)
        weighted=torch.bmm(weight,error)
        sse=valid_error.square().sum()
        return (.5*sse+.5*(error*weighted).sum())/valid_error.numel(), sse.detach()
