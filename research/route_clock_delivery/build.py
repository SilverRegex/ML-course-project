"""Freeze sources once, strip the five checkpoints to plain arrays, and pack twice."""
import argparse
import ast
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=ROOT/'runtime/route_clock_delivery'
ACCEPT='73ec24cb5e9435307e274f72f8ff0ac794d7e703f1789edce0a9f96e3fceb7b3'; SEAL='4dd465b50f7a3f71aa992b4d3395224643cf7c702c01e351505c9199242e9718'
ENERGY='1c96dbf18974bc47718591190770c39149494c5ac8c8a475858e5002d753a64c'
WEIGHTS={'time0':'research/route_clock_serving/seed0.pt','time1':'research/route_clock_serving/seed1.pt','role':'runtime/role_corridor/role_final.pt',
         'corridor':'research/role_corridor/moving.pt','energy':'runtime/role_corridor_energy/fit/player_energy.pt'}
MODULES={
    'networks.py': ('from collections.abc import Mapping\nfrom copy import deepcopy\nimport torch\nfrom torch import Tensor, nn\nfrom torch.nn import functional as F',[
        ('src/nfl_champion.py','_Block _ResBlock _SequenceStem _PlayerAttentionLayer _PlayerEncoder _Head ChampionModel'),
        ('src/nfl_route_clock.py','RouteClockModel:__init__,forward'),('src/nfl_champion_context.py','ChampionObservationEncoder:_source_padding'),
        ('src/nfl_exploration_common.py','request_mask'),('src/nfl_role_decomposition.py','RoleDecompositionModel:__init__,forward'),
        ('research/joint_energy_decoder/scene.py','require SceneHead')]),
    'geometry.py': ('from dataclasses import dataclass\nimport numpy as np\nimport pandas as pd\nimport polars as pl\nimport torch\nfrom torch.nn import functional as F\nfrom scipy.special import expit',[
        ('research/flight_corridor/features.py','AN require contact anchor opponent_indices make_features'),
        ('research/role_corridor_serving/predictor.py','KEYS PHYSICAL META HISTORY ROLES DYNAMIC FIELD select_columns positive_ints Play parse_play encode CorridorInputs correct')]),
    'release.py': ('from dataclasses import dataclass\nimport numpy as np\nimport pandas as pd\nimport polars as pl\nimport torch\nimport geometry as serving\nfrom networks import require\ncheck=require',[
        ('research/role_corridor_energy/release_data.py','Release integrated_batch'),('research/role_energy_serving/predictor.py','Forecast RoleEnergyPredictor:forecast,predict'),
        ('research/route_clock_serving/predictor.py','time_landmarks ReleasePredictor:landmarks,members,predict')])}


def digest(data):return hashlib.sha256(data).hexdigest()


def check(ok,message):
    if not ok:raise ValueError(message)


def text(value):return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def verified(path,token):
    data=(ROOT/path).read_bytes();check(digest(data)==token,'Wrong source: '+str(path));return data


def select(source,spec):
    tree=ast.parse(source);nodes={item.name:item for item in tree.body if isinstance(item,(ast.ClassDef,ast.FunctionDef))}
    nodes.update({item.targets[0].id:item for item in tree.body if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name)})
    chunks=[]
    for word in spec.split():
        name,_,methods=word.partition(':');node=nodes[name]
        if methods:
            keep=methods.split(',');node.body=[item for item in node.body if isinstance(item,ast.FunctionDef) and item.name in keep]
            check(len(node.body)==len(keep),'Missing source method '+name)
        chunks.append(ast.unparse(node))
    return '\n\n'.join(chunks)


def pack(files,compression):
    target=io.BytesIO()
    with zipfile.ZipFile(target,'w') as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o100644<<16
            archive.writestr(info,data,compress_type=compression,compresslevel=6 if compression==zipfile.ZIP_DEFLATED else None)
    return target.getvalue()


def contents():
    accepted=json.loads(verified('research/route_clock_serving/scored/acceptance.json',ACCEPT));check(accepted['accepted'] and accepted['keys']==62758,'Invalid parent')
    seal=json.loads(verified('research/route_clock_serving/raw/seal.json',SEAL));previous=json.loads(verified('research/role_energy_serving/receipt.json',ENERGY))
    campaign=json.loads(verified('research/route_clock_serving/fetch.json',seal['binding']['fetch']))
    pins=previous['upstream_source_sha256'] | previous['local_source_and_diagnostic_sha256'] | campaign['source_blobs'] | seal['binding']['dependencies'];names={path for _,(_,parts) in MODULES.items() for path,_ in parts}
    source={name:verified(name,pins[name]) for name in sorted(names)};files={'adapter.py':(HERE/'adapter.py').read_bytes()}
    for name,(header,parts) in MODULES.items():files[name]=(header+'\n\n'+'\n\n'.join(select(source[path],spec) for path,spec in parts)+'\n').encode()
    norms=[];weights={};tensors={}
    for (name,path),token in zip(WEIGHTS.items(),seal['binding']['weights'],strict=True):
        ck=torch.load(io.BytesIO(verified(path,token)),map_location='cpu',weights_only=True);weights[name]=token;arrays={}
        if name in ('time0','time1','role'):norms.append(ck['conditions']['normalization'])
        for key,value in sorted(ck['state_dict'].items()):
            buffer=io.BytesIO();np.save(buffer,value.detach().numpy(),allow_pickle=False);arrays[key+'.npy']=buffer.getvalue()
        files[name+'.npz']=pack(arrays,zipfile.ZIP_STORED);tensors[name]=len(arrays)
    check(norms[0]==norms[1]==norms[2],'Different original normalizations');files['normalization.json']=text({key:norms[0][key] for key in ('feature_mean','feature_std','target_mean','target_std')})
    versions={name:importlib.metadata.version(name) for name in ('torch','numpy','pandas','polars','scipy','pyarrow','grpcio','protobuf')}
    manifest=dict(format=1,callback='adapter.predict(test, test_input)',model_weights=[.25,.25,.5],source_checkpoints=weights,state_tensor_counts=tensors,
                  python=platform.python_version(),tested_dependencies=versions,required_for_gateway_only=['grpcio','protobuf'],normalization_contract=norms[0]['contract_sha256'],
                  source_generation={name:digest(value) for name,value in source.items()},accepted_replay=SEAL,files={name:digest(value) for name,value in files.items()})
    files['manifest.json']=text(manifest);return files


def build(out):
    check(out.resolve().is_relative_to(OUT) and len(os.sched_getaffinity(0))<=10,'Stay within local budget');out.mkdir(exist_ok=True,parents=True);archive=out/'route-clock.zip';files=contents();first=pack(files,zipfile.ZIP_DEFLATED)
    check(first==pack(files,zipfile.ZIP_DEFLATED),'Non-deterministic archive');dest=out/'payload';dest.mkdir(exist_ok=False)
    with archive.open('xb') as stream:stream.write(first)
    with zipfile.ZipFile(archive) as handle:
        check(set(handle.namelist())==set(files) and len(handle.infolist())==len(files),'Wrong payload');handle.extractall(dest)
    check(all((dest/name).read_bytes()==value for name,value in files.items()),'Wrong extracted bytes')
    rec=dict(archive_sha256=digest(first),archive_bytes=len(first),payload_bytes=sum(map(len,files.values())),files=len(files),manifest_sha256=digest(files['manifest.json']),
             source_read_once=True,two_archives_identical=True,build_source=digest(Path(__file__).read_bytes()),command=sys.argv,accepted=ACCEPT)
    with (out/'build.json').open('xb') as stream:stream.write(text(rec))
    print(rec,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);build(parser.parse_args().out)
