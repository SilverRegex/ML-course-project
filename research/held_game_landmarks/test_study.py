from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment
import score


def test_independent_long_clock_matches_training_sampler():
    from nfl_route_history import landmark_histories
    generator = np.random.default_rng(84)
    encoder = type('Encoder', (), {'inputs': lambda self, plays: {}})()
    contract = {'feature_mean': dict(zip(experiment.FEATURES, [2.,3.,4.,5.])),
                'feature_std': dict(zip(experiment.FEATURES, [3.,5.,7.,9.]))}
    for length in (5, 9, 20, 21, 39, 62):
        for receiver in (0, 3):
            positions = generator.normal(size=(5,length,2)).astype(np.float32)
            play = type('Play', (), dict(history=np.pad(positions, ((0,0),(0,0),(0,4))),
                ball=np.array([31.,27.], dtype=np.float32),
                info=pd.DataFrame({'player_role': ['Targeted Receiver' if index == receiver
                                                  else 'Defensive Coverage' for index in range(5)]})))()
            independent = experiment.observation(play, encoder, contract)['route_landmarks'][0].numpy()
            expected = landmark_histories(positions, play.ball, receiver,
                np.array([2.,3.,4.,5.]), np.array([3.,5.,7.,9.]))[...,:4]
            np.testing.assert_allclose(independent, expected, rtol=0, atol=1e-6)
            assert not independent[5:].any()
            if length < 20:
                assert not independent[:, :-length].any()


def test_selected_changes_only_registered_four_channels():
    dynamic = torch.randn(2,22,20,10)
    batch = dict(dynamic=dynamic, route_landmarks=torch.randn(2,22,20,8),
                 static=torch.randn(2,22,12), player_mask=torch.ones(2,22,dtype=torch.bool),
                 target=torch.full((2,22,48,2), float('nan')))
    native = experiment.selected(batch, 'native')
    longer = experiment.selected(batch, 'long')
    assert set(native) == {'dynamic','static','player_mask'}
    assert native['dynamic'] is dynamic
    assert torch.equal(longer['dynamic'][...,:4], dynamic[...,:4])
    assert torch.equal(longer['dynamic'][...,8:], dynamic[...,8:])
    assert torch.equal(longer['dynamic'][...,4:8], batch['route_landmarks'][...,:4])
    with pytest.raises(ValueError):
        experiment.selected(batch, 'unregistered')


def test_game_bootstrap_is_stratified_and_coordinate_pooled():
    frame = pd.DataFrame(dict(game_id=[11,11,12,21,22,22], play_id=[1,1,2,1,2,2],
        nfl_id=[1,2,1,1,1,2], frame_id=[1]*6, fold=[1,1,1,2,2,2],
        x=[0.]*6, y=[0.]*6, native_x=[1.,2.,3.,4.,5.,6.], native_y=[0.]*6,
        long_x=[.5,1.,1.5,2.,2.5,3.], long_y=[0.]*6))
    result, games = score.paired_summary(frame)
    assert result['games_won'] == 4
    assert result['rmse_yards']['native'] == pytest.approx(np.sqrt(np.mean(np.arange(1,7)**2)/2))
    assert result['ci95_low_yards'] > 0
    generator = np.random.default_rng(0)
    sums = np.zeros((2000,3))
    for _, group in games.groupby('fold'):
        values = group[['rows','native','long']].to_numpy()
        sums += values[generator.integers(len(group), size=(2000,len(group)))].sum(1)
    gain = np.sqrt(sums[:,1]/sums[:,0])-np.sqrt(sums[:,2]/sums[:,0])
    assert result['ci95_low_yards'] == np.quantile(gain,.025)
    invalid = frame.copy()
    invalid.loc[1,'fold'] = 2
    with pytest.raises(ValueError, match='crosses'):
        score.paired_summary(invalid)
    with pytest.raises(ValueError, match='duplicate'):
        score.paired_summary(pd.concat([frame, frame.iloc[:1]]))


def test_production_score_rejects_smoke_before_opening_forecasts(tmp_path):
    import json
    for filename, value in [('identity.json', {'smoke': True}), ('fit.json', {}),
                            ('seal.json', {'smoke': True})]:
        (tmp_path/filename).write_text(json.dumps(value))
    with pytest.raises(ValueError, match='Smoke'):
        score.validate_run(tmp_path, 1)


def test_game_folds_partition_the_registered_requests():
    memberships = [experiment.cohort(fold, False) for fold in (1,2,3)]
    all_games = set()
    total_rows = 0
    for _, group, fitting, held in memberships:
        fit_games, held_games = set(fitting.game_id), set(held.game_id)
        assert len(fit_games) == 160 and len(held_games) == 80
        assert not fit_games & held_games
        assert not all_games & held_games
        all_games.update(held_games)
        total_rows += group['held_out_rows']
    assert len(all_games) == 240 and total_rows == 498849
