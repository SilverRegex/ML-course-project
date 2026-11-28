"""Build tensor-only deterministic inference payload after locked selection."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
from common import ROOT,RUN,HERE,sha,read,require,put,digest


def pick(path,spec):
    tree=ast.parse(path.read_bytes());nodes={n.name:n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    nodes.update({n.targets[0].id:n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)})
    result=[]
    for token in spec.split():
        name,_,methods=token.partition(':');node=nodes[name]
        if methods:
            wanted=methods.split(',');node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
            require(len(node.body)==len(wanted),'Missing extracted method')
        result.append(ast.unparse(node))
    return '\n\n'.join(result)


def packed(files,compress=zipfile.ZIP_DEFLATED):
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w') as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o100644<<16
            archive.writestr(info,data,compress_type=compress,compresslevel=6 if compress==zipfile.ZIP_DEFLATED else None)
    return result.getvalue()


def jsonbytes(obj):return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def build():
    decision=read(RUN/'selection/decision/decision.json')
    require(decision['family_order']==['native','long','role'],'Wrong final family order')
    weights=decision['selected_weights'];require(all(w>=0 for w in weights) and abs(sum(weights)-1)<1e-12,'Invalid fixed weights')
    frozen=RUN/'source';source=read(RUN/'source_seal.json');require(all(sha(frozen/k)==v for k,v in source['files'].items()),'Frozen training source changed')
    network_header='from collections.abc import Mapping\nfrom copy import deepcopy\nimport torch\nfrom torch import Tensor,nn\nfrom torch.nn import functional as F\n'
    groups=[('src/nfl_champion.py','_Block _ResBlock _SequenceStem _PlayerAttentionLayer _PlayerEncoder _Head ChampionModel'),
      ('src/nfl_champion_context.py','ChampionObservationEncoder:_source_padding'),('src/nfl_exploration_common.py','request_mask'),
      ('src/nfl_role_decomposition.py','RoleDecompositionModel:__init__,forward'),('research/joint_energy_decoder/scene.py','require SceneHead')]
    files={'networks.py':(network_header+'\n\n'+'\n\n'.join(pick(frozen/p,s) for p,s in groups)).encode(),'adapter.py':(HERE/'adapter.py').read_bytes()}
    geom_header='from dataclasses import dataclass\nimport numpy as np\nimport pandas as pd\nimport polars as pl\nimport torch\nfrom torch.nn import functional as F\nfrom scipy.special import expit\n'
    geom=[('research/flight_corridor/features.py','AN require contact anchor opponent_indices make_features'),
          ('research/role_corridor_serving/predictor.py','KEYS PHYSICAL META HISTORY ROLES DYNAMIC FIELD select_columns positive_ints Play parse_play encode CorridorInputs correct')]
    files['geometry.py']=(geom_header+'\n\n'+'\n\n'.join(pick(frozen/p,s) for p,s in geom)).encode()
    normalization=None;pins={};members=[]
    for family,weight in zip(decision['family_order'],weights,strict=True):
        for seed in (0,1,2):
            directory=RUN/'all18'/f'{family}_seed{seed}';receipt=read(directory/'fit.json');identity=read(directory/'identity.json')
            require((identity['model'],identity['seed'],identity['fold'])==(family,seed,0),'Wrong final family/seed/cohort')
            require(receipt['final_sha256']==sha(directory/'final.pt') and receipt['updates']==26400 and receipt['ema_updates']==19800 and
               receipt['fit_rows']==561607 and identity['fit_plays']==14103 and len(identity['fit_games'])==272 and identity['held_games']==[] and not identity['smoke'],
               'Missing complete final all-week member')
            checkpoint=torch.load(directory/'final.pt',weights_only=True,map_location='cpu')
            require(checkpoint['conditions']==identity and checkpoint['epoch']==120,'Final checkpoint provenance differs')
            norm=checkpoint['normalization']
            require(norm['split']['training_weeks']==list(range(1,19)) and norm['target_count']['dx']==561607,'Final statistics do not use all data')
            if normalization is None:normalization=norm
            require(norm==normalization,'Family normalization mismatch')
            names={f'{family}_seed{seed}':directory/'final.pt'}
            if family=='role':
                heads=read(directory/'heads/fit.json')
                require((heads['seed'],heads['fold'])==(seed,0),'Wrong final role readout seed/cohort')
                require(heads['role_sha256']==receipt['final_sha256'] and heads['training']['plays']==14103 and heads['training']['rows']==561607 and
                   heads['held_game_ids']==[] and len(heads['fit_game_ids'])==272 and not heads['smoke'],'Role heads are not full-data refits')
                names.update({f'{family}_seed{seed}_moving':directory/'heads/moving.pt',f'{family}_seed{seed}_energy':directory/'heads/player_energy.pt'})
            members.append(dict(family=family,seed=seed,backbone_sha256=receipt['final_sha256'],fit_sha256=sha(directory/'fit.json'),
                       head_sha256=sha(directory/'heads/fit.json') if family=='role' else None))
            for name,path in names.items():
                pins[name]=sha(path)
                if weight==0:continue
                state=torch.load(path,weights_only=True,map_location='cpu')['state_dict'];arrays={}
                for k,v in state.items():
                    b=io.BytesIO();np.save(b,v.detach().numpy(),allow_pickle=False);arrays[k+'.npy']=b.getvalue()
                files[name+'.npz']=packed(arrays,zipfile.ZIP_STORED)
    files['normalization.json']=jsonbytes(normalization)
    manifest=dict(schema='all18-final-ensemble-inference-v1',families=decision['family_order'],weights=weights,seeds=[0,1,2],
       reflection_average=decision['reflection_average'],training_weeks=list(range(1,19)),training_plays=14103,training_games=272,training_rows=561607,
       final_pass=120,normalization_sha256=normalization['contract_sha256'],source_checkpoints=pins,members=members,
       selection_sha256=sha(RUN/'selection/decision/decision.json'),protocol_sha256=sha(HERE/'protocol.md'),
       files={name:hashlib.sha256(value).hexdigest() for name,value in files.items()})
    files['manifest.json']=jsonbytes(manifest);payload=packed(files);require(payload==packed(files),'Nondeterministic packaging')
    output=RUN/'delivery';output.mkdir(exist_ok=False)
    with (output/'final-ensemble.zip').open('xb') as f:f.write(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:archive.extractall(output/'payload')
    put(output/'package.json',dict(archive_sha256=sha(output/'final-ensemble.zip'),archive_bytes=len(payload),manifest_sha256=sha(output/'payload/manifest.json'),
             members=members,selection_sha256=manifest['selection_sha256'],build_source_sha256=sha(Path(__file__))))
    print(read(output/'package.json'),flush=True)


if __name__=='__main__':build()
