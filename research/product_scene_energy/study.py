"""Shared experiment identities for training, sealed replay, and independent scoring."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/product_scene_energy'
UP=ROOT/'research/role_corridor_energy'
sys.path.insert(0,str(UP))
from release_data import SceneHead, objective, configure, require, sha, write_json, serving, KEYS, HEAD_CODE

PROTOCOL='df1896a53c3cdb9e35107907484f98f6ef42d0b42b8043be15613975025701f8'
ARMS=('player_energy','joint_energy','product_energy')
CONTROL_SHA='6a7ec161ab2b55374875ebe44707b0c444b5bcd50324da29b3f5e4c9be79527d'
UP_FIT='30cd08e64f34f06dda49e0bc2ec57dac5baf549ab7cd2fb61bac782d2f8c0387'

def setup():
    require(1<=len(os.sched_getaffinity(0))<=4 and os.getenv('CUDA_VISIBLE_DEVICES')=='','Four-core local CPU limit')
    require(sha(HERE/'protocol.md')==PROTOCOL,'Registered protocol changed')
    configure()

def read(path):return json.loads(path.read_bytes())

def state_digest(state):
    return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for v in state.values())).hexdigest()
