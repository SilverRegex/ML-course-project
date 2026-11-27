import json

import numpy as np
import pandas as pd
import pytest

import probe_route_memory as memory


SCALES = json.loads(memory.PROTOCOL.read_text())['feature_scales']


def releases():
    records = []
    for play in (1, 2):
        for athlete, role in [(1, 'Targeted Receiver'), (2, 'Defensive Coverage'), (3, 'Defensive Coverage')]:
            records.append(dict(game_id=11, play_id=play, nfl_id=athlete + 3 * (play - 1), week=1, player_role=role,
                                player_to_predict=True, play_direction='right', num_frames_output=2,
                                x=float(athlete), y=float(2 * athlete), vx=2., vy=1., ball_land_x=6., ball_land_y=5.,
                                n_5=5, frame_id=8, n_obs=8, dx_net_5=0.6, dy_net_5=0.3))
    return pd.DataFrame(records)[memory.RELEASE]


def test_context_excludes_every_holdout_athlete_in_either_role():
    # Player 1 is also the receiver of play 1. Player 5 is a defender in play 2.
    donors = memory.player_context(releases(), excluded={1, 5})
    assert donors.nfl_id.tolist() == [4, 6]
    assert donors.receiver_nfl_id.tolist() == [4, 4]


def test_absent_receiver_and_duplicate_release_fail_before_query():
    release = releases()
    with pytest.raises(ValueError, match='Missing targeted receiver'):
        memory.player_context(release[release.nfl_id.ne(1)])
    with pytest.raises(ValueError, match='Invalid input player'):
        memory.player_context(pd.concat([release, release]))


def test_alignment_equivariant_under_rotation_reflection_and_translation():
    one = memory.player_context(releases()).iloc[[1]]
    transformed = one.copy()
    mirror = np.array([[0., -1.], [-1., 0.]])
    for pair in [('x', 'y'), ('ball_land_x', 'ball_land_y'), ('receiver_x', 'receiver_y')]:
        transformed[list(pair)] = one[list(pair)].to_numpy() @ mirror + [30., 20.]
    for pair in [('vx', 'vy'), ('dx_net_5', 'dy_net_5'), ('receiver_vx', 'receiver_vy')]:
        transformed[list(pair)] = one[list(pair)].to_numpy() @ mirror
    first, basis = memory.aligned_features(one, SCALES)
    second, mirrored_basis = memory.aligned_features(transformed, SCALES)
    np.testing.assert_allclose(first, second, atol=1e-13)
    correction = np.array([2., -1.])
    np.testing.assert_allclose(correction @ mirrored_basis[0], correction @ basis[0] @ mirror)


def test_feature_allowlist_and_degenerate_motion():
    player = memory.player_context(releases()).iloc[[0]].copy()
    player[['vx', 'vy', 'dx_net_5', 'dy_net_5']] = 0.
    player[['ball_land_x', 'ball_land_y']] = player[['x', 'y']].to_numpy()
    player['play_direction'] = 'left'
    player[['n_5', 'n_obs', 'frame_id']] = 1
    features, basis = memory.aligned_features(player, SCALES)
    poisoned = player.assign(nfl_id=999, game_id=777, play_id=555, receiver_nfl_id=888,
                             week=99, future_x=np.nan, future_y=np.inf, player_name='test')
    np.testing.assert_equal(memory.aligned_features(poisoned, SCALES)[0], features)
    np.testing.assert_allclose(basis[0] @ basis[0].T, np.eye(2))
    np.testing.assert_equal(basis[0, 0], [-1., 0.])
    assert np.isfinite(features).all()
    with pytest.raises(ValueError, match='contiguous'):
        memory.aligned_features(player.assign(frame_id=3), SCALES)


def test_selects_exact_nearest_distinct_plays_with_same_role_and_stable_ties():
    donors = memory.player_context(releases())
    query = donors.iloc[[1]].assign(game_id=12, nfl_id=20, receiver_nfl_id=21)
    # The nearest two defenders both come from play 1. Receivers have even smaller distances.
    features = np.array([[0., 1., 1., 0., 4., 3.]]).T
    neighbor, weight = memory.select_neighbors(donors, query, features, np.zeros((1, 1)), k=2)
    np.testing.assert_equal(neighbor, [[1, 5]])
    expected = 1. / (0.25 + np.array([1., 9.]))
    np.testing.assert_allclose(weight[0], expected / expected.sum())
    with pytest.raises(ValueError, match='Insufficient distinct'):
        memory.select_neighbors(donors, query, features, np.zeros((1, 1)), k=3)


@pytest.mark.parametrize('change,message', [({'game_id': 11}, 'share a game'), ({'nfl_id': 1}, 'share an athlete'),
                                             ({'receiver_nfl_id': 2}, 'share an athlete')])
def test_split_overlap_fails_before_neighbor_search(change, message):
    donors = memory.player_context(releases())
    query = donors.iloc[[1]].assign(game_id=12, nfl_id=20, receiver_nfl_id=21).assign(**change)
    with pytest.raises(ValueError, match=message):
        memory.select_neighbors(donors, query, np.zeros((len(donors), 1)), np.zeros((1, 1)), 1)


def test_time_transfer_interpolates_observed_corrections_in_query_frame():
    donor = memory.player_context(releases()).iloc[[0]].assign(x=5., y=6., vx=0., vy=2.)
    # Donor forward is +y, lateral is +x. Its residual is [0, 1, 4] along local lateral.
    basis = np.array([[[0., 1.], [1., 0.]]])
    target, _ = memory.request_rows(donor)
    target[['x', 'y']] = [[6., 6.2], [9., 6.4]]
    paths = memory.donor_paths(donor, target.iloc[::-1], basis)
    with pytest.raises(ValueError, match='exactly the expected'):
        memory.donor_paths(donor, target.iloc[:-1], basis)
    query = donor.assign(game_id=12, x=10., y=0., vx=3., vy=0., num_frames_output=4)
    predicted = memory.transfer(query, np.eye(2)[None], np.array([2]), paths, np.array([[0]]), np.array([[1.]]))
    np.testing.assert_allclose(predicted.retrieval_y, [1., 2., 5., 8.])
    np.testing.assert_allclose(predicted.retrieval_x, [10.3, 10.6, 10.9, 11.2])
    np.testing.assert_allclose(predicted.cv_y, 0.)
    assert predicted.frame_id.tolist() == [1, 2, 3, 4]


def test_validation_plays_cannot_be_silently_dropped():
    release = releases()
    split = [{'game_id': '11', 'play_id': '1', 'week': 1}]
    with pytest.raises(ValueError, match='play/week keys'):
        memory.retained(release, split, [1], complete=True)
    partial = memory.retained(release, split, [1], complete=False)
    assert partial.play_id.unique().tolist() == [1]
