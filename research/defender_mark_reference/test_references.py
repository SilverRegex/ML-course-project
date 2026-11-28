from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
from research.defender_mark_reference.predict import change_reference, roles_for_defenders

@dataclass
class Play:
    ids: np.ndarray
    roles: np.ndarray
    motion: np.ndarray
    targets: int


def test_only_history_and_numeric_ties_determine_references():
    ids = np.array([100, 5, 9, 7, 40, 50]); roles = np.array(['Defensive Coverage','Targeted Receiver','Other Route Runner','Other Route Runner','Defensive Coverage','Passer'])
    m = np.zeros((6,13,2)); m[:, :, 0] = np.array([0,8,2,-2,7,0])[:,None]; m[:, :3] = 300
    p=Play(ids,roles,m,5); assert roles_for_defenders(p)=={0:(3,2)}
    alternative=change_reference(p,3); assert alternative.motion is m and alternative.ids is ids
    assert roles[1]=='Targeted Receiver' and alternative.roles[3]=='Targeted Receiver' and alternative.roles[1]=='Other Route Runner'
    p.roles=roles.copy();p.roles[[2,3]]='Passer'; assert roles_for_defenders(p)=={}


def test_only_runner_and_two_yard_boundary():
    roles=np.array(['Targeted Receiver','Defensive Coverage','Other Route Runner']); m=np.zeros((3,4,2)); m[0,:,0]=3;m[2,:,0]=1
    p=SimpleNamespace(ids=np.arange(3),roles=roles,motion=m,targets=2)
    assert roles_for_defenders(p)=={1:(2,2)};m[2,:,0]+=0.001; assert roles_for_defenders(p)=={}
