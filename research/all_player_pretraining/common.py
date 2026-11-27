"""CPU data access and point-forecast path for the all-player pilot."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runtime/all_player_pretraining'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from evaluate_discovery_final import load_inputs
import fit_leading_normalization as norm

CK = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PROTOCOL = 'e303bbd1409658fbbbfcad3ac37e588ca06cd8963e8ff0c369164cd7bb15c6f3'
PARENT = ROOT/'runtime/role_priority/champion_huber_final.pt'
ARCHIVE = ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
ARCHIVE_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'
ARMS = ('history', 'masked_native', 'ordinary_native')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2)+'\n')


def inputs():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or sha(HERE/'protocol.md') != PROTOCOL or sha(PARENT) != CK:
        raise ValueError('CPU policy, protocol or checkpoint mismatch')
    checkpoint = torch.load(PARENT, weights_only=True, map_location='cpu')
    if (checkpoint['epoch'], checkpoint['selection'], checkpoint['model']) != (120,'fixed_final_pass','champion'):
        raise ValueError('Unexpected initial checkpoint')
    cache, contract = load_inputs(ROOT/'data/cache/leading_reference',checkpoint['conditions'],norm)
    a,b = cache['training'],cache['validation']
    if len(a)!=12544 or len(b)!=1559 or set(a.week)!=set(range(1,17)) or set(b.week)!={17,18} or set(a.game_id)&set(b.game_id):
        raise ValueError('Unexpected dataset split')
    return checkpoint,cache,contract


def native(frame,cache,contract):
    ref,cfg=_load_reference(norm.SOURCE)
    return LeadingPlayDataset(norm.apply_normalization(ref,contract), cfg, frame, cache['data'], train=False)


def packed_point(model, b):
    """Keep all visible players in attention and decode only the requested players."""
    dyn, sta, active = b['dynamic'], b['static'], b['player_mask']
    n,p = active.shape
    d = model.sequence_stem(dyn.permute(0,1,3,2).reshape(n*p,10,20))[:,:,-1:]
    s = model.feature_stem(sta.reshape(n*p,12,1))
    x = model.merge_layer(torch.cat((d,s),1)).reshape(n,p,256).contiguous()
    x = model.encoder(x, key_padding_mask=~active)[b['requested_player_mask']]
    f = model.pred_sequence_layer(x.unsqueeze(-1)).reshape(-1,32,48)
    return model.head.head_mu(model.head.model(f)).transpose(1,2)


def prefix_inputs(prefix, horizon, contract):
    """Everything available at an interior cut. prefix has already been sorted by ID."""
    p,t,k = prefix.shape
    if not (1<=p<=22 and t>=5 and k==6 and 1<=horizon<=48 and np.isfinite(prefix).all()):
        raise ValueError('Invalid observed window or request')
    h=prefix[:,-20:]; seen=h.shape[1]
    feat={'x':h[...,0], 'y':h[...,1],'ori_sin':np.sin(np.deg2rad(h[...,5])),
          'ori_cos':np.cos(np.deg2rad(h[...,5])), 'dir_sin_s':np.sin(np.deg2rad(h[...,4]))*h[...,2],
          'dir_cos_s':np.cos(np.deg2rad(h[...,4]))*h[...,2]}
    dynamic=np.zeros((22,20,10),np.float32); static=np.zeros((22,12),np.float32)
    def scale(key, values):
        return (np.asarray(values,dtype=np.float64)-contract['feature_mean'][key])/contract['feature_std'][key]
    for j,name in enumerate(contract['feature_names']):
        if name in feat: dynamic[:p,-seen:,j]=scale(name,feat[name])
        elif name not in ('receiver_dx','receiver_dy','ball_land_x_dx','ball_land_y_dy'):
            raise ValueError(f'Unknown dynamic feature {name}')
    static[:,4]=scale('num_frame_output', horizon);static[:,5]=-1.
    static[:p,10]=scale('player_last_x',h[:,-1,0]);static[:p,11]=scale('player_last_y',h[:,-1,1])
    return {'dynamic':torch.from_numpy(dynamic),'static':torch.from_numpy(static),'player_mask':torch.arange(22)<p}


def historical(item, cut, horizon, contract):
    # Only ID determines ordering. Prefix inputs are constructed before selecting suffix labels.
    ids=item['i_info_df']['nfl_id'].astype('int64').to_numpy()
    order=np.argsort(ids); data=item['i_data'];p,t,_=data.shape
    if p!=len(np.unique(ids)) or cut<5 or cut+horizon>=t: raise ValueError('Invalid historical cut')
    out=prefix_inputs(data[order,:cut],horizon,contract)
    delta=data[order,cut:cut+horizon,:2]-data[order,cut-1:cut,:2]
    center=np.array([contract['target_mean'][k] for k in ('dx','dy')]);scale=np.array([contract['target_std'][k] for k in ('dx','dy')])
    target=torch.zeros(22,48,2);target[:p,:horizon]=torch.as_tensor((delta-center)/scale,dtype=torch.float32)
    out.update(requested_player_mask=out['player_mask'].clone(),target=target,
               target_mask=out['player_mask'][:,None] & (torch.arange(48)<horizon),index=torch.tensor(0))
    return out


def native_sample(sample,item,masked,contract):
    wanted=('dynamic','static','player_mask','requested_player_mask','target','target_mask','index')
    out={k:sample[k] for k in wanted}
    if masked:
        n=int(out['player_mask'].sum()); ids=item['i_info_df'].nfl_id.astype('int64').to_numpy()
        order=torch.as_tensor(np.r_[np.argsort(ids),np.arange(n,22)])
        for k in wanted[:-1]:out[k]=out[k][order]
        names=contract['feature_names']; idx=[names.index(k) for k in ('receiver_dx','receiver_dy','ball_land_x_dx','ball_land_y_dy')]
        out['dynamic'][...,idx]=0.;out['static'][:,:4]=0.;out['static'][:,6:10]=0.
    return out
