"""Meaningful cohort isolation and observation-transform counterexamples."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pytest
from common import split_keys,play_keys,read,HERE
from train import reflected


def frame(games):
    return pd.DataFrame([dict(game_id=g,play_id=1,week=18,game_play_id=f'{g}_1') for g in games],columns=['game_id','play_id','week','game_play_id'])


def test_empty_final_validation_and_nonchronological_game_fold():
    assert len(split_keys(dict(training=frame([1,2]),validation=frame([])))[0])==2
    assert len(split_keys(dict(training=frame([1]),validation=frame([2])))[1])==1
    with pytest.raises(ValueError):split_keys(dict(training=frame([1]),validation=frame([1])))


def test_fold_partition_covers_all_272_games_exactly_once():
    assignment=read(HERE/'game_folds.json');seen=[]
    for fold in assignment['folds']:
        assert set(fold['fit_games']).isdisjoint(fold['held_games'])
        assert len(fold['fit_games'])+len(fold['held_games'])==272
        seen+=fold['held_games']
    assert len(seen)==len(set(seen))==272
    assert sum(f['held_rows'] for f in assignment['folds'])==561607
    assert sum(f['held_plays'] for f in assignment['folds'])==14103


def test_raw_reflection_is_involution_and_does_not_change_clock_or_keys():
    data=pd.DataFrame(dict(x=[1.,2.],y=[3.,4.],ball_land_y=[12.,14.],dir=[0.,123.],o=[359.,15.],frame_id=[3,4],play_direction=['left','right']))
    restored=reflected(reflected(data))
    for name in data:
        if name in ('play_direction','frame_id'):assert restored[name].equals(data[name])
        else:assert np.allclose(restored[name],data[name],rtol=0,atol=1e-14)
