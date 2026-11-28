"""Audit the native recipe using training proposals, trained tensors and previously sealed point exports, never truth."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from score import HERE,ROOT,KEYS,controls,digest,read,xy


def run():
    out=HERE/'native_fixture';seal=read(out/'release/seal.json');keys,controls0,_,_=controls()
    point=pd.read_parquet(out/'release/points.parquet').sort_values(KEYS,ignore_index=True);assert digest(out/'release/points.parquet')==seal['points'] and point[KEYS+['week']].equals(keys)
    errors={stage:float(np.abs(xy(point,stage)-controls0[stage+'0']).max()) for stage in ('role','moving','energy')};assert max(errors.values())<.0002,errors
    def tensors(a,b):
        def load(path): return torch.load(path,map_location='cpu',weights_only=True)['state_dict']
        first,second=load(a),load(b);assert first.keys()==second.keys()
        return all(torch.equal(first[k],second[k]) for k in first)
    same=dict(moving=tensors(out/'moving.pt',ROOT/'research/role_corridor/moving.pt'),energy=tensors(out/'energy/player_energy.pt',ROOT/'research/role_corridor_energy/player_energy.pt'))
    ref=ROOT/'runtime/role_corridor/train_features.parquet';reference=pd.read_parquet(ref).sort_values(KEYS,ignore_index=True);train=pd.read_parquet(out/'train_features.parquet').sort_values(KEYS,ignore_index=True)
    assert train[KEYS].equals(reference[KEYS]);diff=float(np.abs(xy(train,'pred')-xy(reference,'pred')).max())
    report=dict(fitted_tensors_exact=same,training_rows=len(train),training_proposal_max_difference=diff,raw_rows=len(point),max_coordinate_differences=errors,
                accepted=all(same.values()) and diff==0);print(report,flush=True)
    (out/'parity.json').write_text(json.dumps(report,indent=2)+'\n');assert report['accepted'],report


if __name__=='__main__':run()
