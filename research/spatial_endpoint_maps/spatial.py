"""Release-centered spatial rasters and joint endpoint maps in physical yards."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/spatial_endpoint_maps'
ROLES=['Defensive Coverage','Targeted Receiver','Passer','Other Route Runner']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def plane(play):
    n=len(play.ids); release=play.history[:n,-1,:2].astype('float64'); motion=play.history[:n,-1]
    ball=play.ball-release; distance=np.linalg.norm(ball,axis=1,keepdims=True)
    angle=np.deg2rad(motion[:,4].astype('float64')); heading=np.column_stack((np.cos(angle),np.sin(angle)))
    slow=np.where(distance>1e-12,ball/np.maximum(distance,1e-12),[1.,0.])
    forward=np.where(motion[:,2:3]>=.5,heading,slow)
    perp=np.column_stack((-forward[:,1],forward[:,0]));perp*=np.where((perp*ball).sum(1,keepdims=True)<0,-1,1)
    return np.stack((forward,perp),1)


def grid_from_training(local_endpoints):
    absxy=np.abs(local_endpoints); radius=np.quantile(absxy,.99,axis=0)
    outer=np.array([v[v>r].mean() for v,r in zip(absxy.T,radius,strict=True)])
    axes=np.vstack((-outer,np.linspace(-radius,radius,13),outer)).T
    assert axes.shape==(2,15) and np.all(np.diff(axes)>0)
    return axes


def atoms(grid):
    return np.stack(np.meshgrid(*grid,indexing='ij'),-1).reshape(225,2)


def cells(coords,grid):
    """Four indices and nonnegative weights. Out-of-support coordinates clamp to edges."""
    coords=np.clip(coords,grid[:,0],grid[:,-1]); left=[];frac=[]
    for j,axis in enumerate(grid):
        low=np.clip(np.searchsorted(axis,coords[...,j],side='right')-1,0,13)
        left.append(low);frac.append((coords[...,j]-axis[low])/(axis[low+1]-axis[low]))
    ll=left[0]*15+left[1];x,y=frac
    return np.stack((ll,ll+1,ll+15,ll+16),-1),np.stack(((1-x)*(1-y),(1-x)*y,x*(1-y),x*y),-1)


def deposit(coords,channels,weights,grid):
    ids,amount=cells(coords,grid)
    index=channels[...,None]*225+ids
    return np.bincount(index.ravel(),(weights[...,None]*amount).ravel(),minlength=13*225).reshape(13,15,15)


def raster(play,champ_disp,grid):
    """Input histories and champion displacement are canonical. Index focal players by source order."""
    axes=plane(play); n=len(play.ids); hist=play.history[:,:,0:2]; players,t=hist.shape[:2]
    roles=np.array([ROLES.index(s) for s in play.info.player_role]); passer,=np.flatnonzero(roles==2)
    # Preserve every observed frame in two normalized time bands, including unrequested players.
    recent=np.arange(t)>=t-3; band=(~recent).astype(int); bandweights=1/np.bincount(band)[band]
    channels=(roles[:,None]*2+band).ravel(); weights=np.broadcast_to(bandweights,(players,t)).ravel()
    features=np.empty((n,13,15,15),'float32'); local_ep=np.einsum('nij,nj->ni',axes,champ_disp); extras=[]
    for i in range(n):
        xy=hist[i,-1].astype('float64'); basis=axes[i]; trails=(hist-xy)@basis.T
        ball=(play.ball-xy)@basis.T; qb=(hist[passer,-1]-xy)@basis.T
        pts=np.concatenate((trails.reshape(-1,2),trails[i],[ball,qb,local_ep[i]]))
        chan=np.r_[channels,8+band,10,11,12]; mass=np.r_[weights,bandweights,1.,1.,1.]
        features[i]=deposit(pts,chan,mass,grid)
        k=min(3,t-1); velocity=((xy-hist[i,-1-k])@basis.T)/(k*.1) if k else np.zeros(2)
        extras.append(np.r_[float(roles[i]==1),play.horizon/48,play.history[i,-1,2]/10,ball/20,local_ep[i]/20,velocity/10])
    return features,np.asarray(extras,'float32'),local_ep,axes


def prior_logits(ends,h,grid):
    ids,w=cells(ends,grid);mat=np.zeros((len(ends),225)); np.add.at(mat,(np.arange(len(ends))[:,None],ids),w)
    step=grid[:,2]-grid[:,1];scale=np.maximum(step,.5+.075*h[:,None]);d=(atoms(grid)[None]-ends[:,None])/scale[:,None]
    logg=-.5*np.square(d).sum(-1);kernel=np.exp(logg-logg.max(1,keepdims=True));kernel/=kernel.sum(1,keepdims=True)
    return np.log(.88*mat+.119*kernel+.001/225).astype('float32')


class MapCNN(nn.Module):
    def __init__(self,grid):
        super().__init__(); self.register_buffer('support',torch.tensor(atoms(grid),dtype=torch.float32))
        self.spatial=nn.Sequential(nn.Conv2d(13,12,3,2,1),nn.SiLU(),nn.Conv2d(12,12,3,2,1),nn.SiLU(),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(201,64),nn.SiLU(),nn.Linear(64,225))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self,image,features,prior):
        scores=self.head(torch.cat((self.spatial(image),features),1))+prior
        logp=scores.log_softmax(1)
        return logp,logp.exp()@self.support


def curve(path,endpoint,frame):
    """Evaluate a smooth path at arbitrary fractional frame times, including release and arrival."""
    h=len(path)-1; v=np.empty_like(path);v[0]=path[1]-path[0];v[-1]=path[-1]-path[-2];v[1:-1]=(path[2:]-path[:-2])/2
    f=np.asarray(frame,dtype='float64');assert np.all((f>=0)&(f<=h)); k=np.minimum(f.astype(int),h-1); s=(f-k)[...,None]
    base=(1-3*s*s+2*s**3)*path[k]+(s-2*s*s+s**3)*v[k]+(3*s*s-2*s**3)*path[k+1]+(s**3-s*s)*v[k+1]
    u=(f/h)[...,None];return base+u*u*(3-2*u)*(endpoint-path[-1])
