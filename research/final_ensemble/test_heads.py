"""CPU checks for new role-specific head fitting and held-game raw serving."""

import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.final_ensemble import heads


@pytest.fixture(scope='module', autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _normalization():
    names = list(heads.serving.DYNAMIC)
    static = ['num_frame_output', 'passer_last_x', 'passer_last_y', 'ball_land_x',
              'ball_land_y', 'player_last_x', 'player_last_y']
    value = dict(feature_names=names, feature_mean=dict.fromkeys(names + static, 0.),
                 feature_std=dict.fromkeys(names + static, 10.),
                 target_mean=dict(dx=.1, dy=-.2), target_std=dict(dx=2., dy=3.))
    value['contract_sha256'] = heads._digest(value)
    return value


def _observations(game, play, horizon, left=False):
    rows = []
    for pid, role, requested in [(11, 'Defensive Coverage', True),
                                  (12, 'Targeted Receiver', True), (13, 'Passer', False)]:
        for time in range(4):
            rows.append(dict(game_id=game, play_id=play, nfl_id=pid, frame_id=10 + time,
                play_direction='left' if left else 'right', num_frames_output=horizon,
                player_to_predict=requested, player_role=role,
                x=35.123456789 + pid / 10 + time * .13,
                y=20.987654321 + pid / 7 + time * .07,
                s=2.3, a=.15, dir=75.1, o=64.2, ball_land_x=46.3, ball_land_y=26.2))
    return pd.DataFrame(rows)


def _labels(observed):
    first = observed.iloc[0]
    req = heads._request(first.game_id, first.play_id, observed)
    release = observed.groupby('nfl_id', sort=False).tail(1).set_index('nfl_id')
    req['x'] = release.x.reindex(req.nfl_id).to_numpy() + .27 * req.frame_id
    req['y'] = release.y.reindex(req.nfl_id).to_numpy() - .14 * req.frame_id
    return req


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp('new_role_heads')
    raw = root / 'raw'
    raw.mkdir()
    fit = pd.DataFrame(dict(game_id=[101, 102], play_id=[1, 2], week=[1, 18]))
    held = pd.DataFrame(dict(game_id=[103], play_id=[3], week=[18]))
    episodes = [_observations(101, 1, 3), _observations(102, 2, 2, left=True),
                _observations(103, 3, 4)]
    for week, scenes in [(1, episodes[:1]), (18, episodes[1:])]:
        pd.concat(scenes, ignore_index=True).to_csv(raw / f'input_2023_w{week:02d}.csv', index=False)
        outcomes = pd.concat([_labels(scene) for scene in scenes], ignore_index=True)
        # A held game's outcomes are invalid. They must never become fitting labels.
        outcomes.loc[outcomes.game_id == 103, ['x', 'y']] = np.nan
        outcomes.sample(frac=1, random_state=31).to_csv(raw / f'output_2023_w{week:02d}.csv', index=False)
    hashes = {p.name: heads.sha256(p) for p in raw.iterdir()}
    norm = _normalization()
    controls = dict(mode='role', feature_multiplier=2, decoder_dim=2, layers=1, dropout=0.)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = heads.serving.RoleDecompositionModel(**controls)
    checkpoint = dict(state_dict=model.state_dict(), model='role', normalization=norm,
        seed=0, hidden_dim=256, controls=controls,
        conditions=dict(fit_games=[101, 102], held_games=[103],
                        fit_keys_sha256=heads._cohort_digest(fit), fold=1))
    role = root / 'final.pt'
    torch.save(checkpoint, role)
    events = []
    out = root / 'heads'
    receipt = heads.fit(role, out, fit, held, normalization=norm, raw_root=raw,
                        raw_sha256=hashes, progress=events.append, cpu_threads=1)
    return dict(root=root, raw=raw, fit=fit, held=held, episodes=episodes, role=role,
                norm=norm, out=out, receipt=receipt, events=events, hashes=hashes)


def test_complete_registered_passes_on_arbitrary_weeks(fitted):
    receipt = fitted['receipt']
    assert receipt['training'] == dict(plays=2, games=2, tracks=4, rows=10, weeks=[1, 18])
    assert receipt['fit_game_ids'] == [101, 102] and receipt['held_game_ids'] == [103]
    assert receipt['moving']['updates'] == 12
    assert receipt['moving']['parameters'] == 1026
    assert receipt['player_energy']['updates'] == 8
    assert receipt['player_energy']['parameters'] == 19620
    assert len(receipt['moving']['epochs']) == 12 and len(receipt['player_energy']['epochs']) == 8
    assert all(row['rows'] == 10 and row['updates'] == 1 for arm in ('moving', 'player_energy')
               for row in receipt[arm]['epochs'])
    assert receipt['raw_sha256'] == fitted['hashes']
    assert receipt['role_sha256'] == heads.sha256(fitted['role'])
    assert len(fitted['events']) == 23
    assert set(p.name for p in fitted['out'].iterdir()) == {
        'moving.pt', 'player_energy.pt', 'fit.json', 'fit.log'}


def test_fresh_replay_is_deterministic_and_does_not_change_rng(fitted):
    state = torch.random.get_rng_state().clone()
    other = fitted['root'] / 'second_heads'
    receipt = heads.fit(fitted['role'], other, fitted['fit'].iloc[::-1], fitted['held'],
                       raw_root=fitted['raw'], raw_sha256=fitted['hashes'], cpu_threads=1)
    assert torch.equal(torch.random.get_rng_state(), state)
    for arm, filename in [('moving', 'moving.pt'), ('player_energy', 'player_energy.pt')]:
        assert receipt[arm]['initial_sha256'] == fitted['receipt'][arm]['initial_sha256']
        assert receipt[arm]['shuffle_sha256'] == fitted['receipt'][arm]['shuffle_sha256']
        assert receipt[arm]['epochs'] == fitted['receipt'][arm]['epochs']
        a = torch.load(fitted['out'] / filename, weights_only=True)['state_dict']
        b = torch.load(other / filename, weights_only=True)['state_dict']
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_raw_physical_anchors_and_exact_keyed_labels(fitted):
    observations = fitted['episodes'][0]
    req = heads._request(101, 1, observations)
    parsed = heads.serving.parse_play(req, observations)
    role = heads._RolePredictor(fitted['role'], fitted['norm'])
    release, = role.releases([(101, 1, 1, parsed)])
    labels = _labels(observations)
    actual = heads._align_labels(release, labels.sample(frac=1, random_state=37))
    np.testing.assert_array_equal(actual.reshape(-1, 2), labels[['x', 'y']].to_numpy())
    scene, _ = heads._corridor_inputs(release)
    np.testing.assert_array_equal(scene.path[:, 0], parsed.release[:parsed.targets])
    assert np.max(np.abs(scene.path[:, 0] - parsed.motion[:parsed.targets, -1, :2])) > 1e-7
    with pytest.raises(ValueError, match='exact input-derived request'):
        heads._align_labels(release, labels.iloc[:-1])
    corrupted = labels.copy()
    corrupted.loc[0, 'frame_id'] = 9
    with pytest.raises(ValueError, match='exact input-derived request'):
        heads._align_labels(release, corrupted)
    with pytest.raises(ValueError, match='exact input-derived request'):
        heads._align_labels(release, pd.concat([labels, labels.iloc[:1]]))


def test_gateway_order_weighted_mean_and_observation_allowlist(fitted):
    server = heads.ForecastPredictor(fitted['role'], fitted['out'])
    observations = fitted['episodes'][2]
    request = heads._request(103, 3, observations)
    captured = []
    hook = server.role_model.model.backbone.encoder.register_forward_hook(lambda *_: captured.append(1))
    try:
        actual = server.forecast(request, observations)
    finally:
        hook.remove()
    assert captured == [1]
    assert actual.offsets.shape == (8, 4, 2)
    np.testing.assert_allclose(actual.probabilities.sum(), 1., rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual.coordinates,
        actual.corridor + np.einsum('k,rkd->rd', actual.probabilities, actual.offsets))
    permutation = np.random.default_rng(77).permutation(len(request))
    reordered = server.predict(request.assign(x=np.inf, y=np.nan).iloc[permutation],
                               observations.sample(frac=1, random_state=21).assign(future_y=np.inf))
    np.testing.assert_array_equal(reordered, actual.coordinates.iloc[permutation])
    np.testing.assert_array_equal(server.predict(request, observations), actual.coordinates)


def test_batched_held_forecast_uses_no_outputs_and_restores_reflection(fitted, monkeypatch):
    server = heads.ForecastPredictor(fitted['role'], fitted['out'])
    observed = fitted['episodes'][2]
    req = heads._request(103, 3, observed)
    raw_reader = heads._read_week
    reads = []

    def input_only(kind, *args):
        reads.append(kind)
        assert kind == 'input', 'Serving attempted to read outcome CSVs'
        return raw_reader(kind, *args)

    monkeypatch.setattr(heads, '_read_week', input_only)
    table = heads.forecast_roster(server, fitted['held'], raw_root=fitted['raw'],
                                  raw_sha256=fitted['hashes'], reflection=True)
    assert reads == ['input']
    direct = server.forecast(req, observed)
    np.testing.assert_allclose(table[['role_x', 'role_y']], direct.role, rtol=0, atol=1e-12)
    np.testing.assert_allclose(table[['moving_x', 'moving_y']], direct.corridor, rtol=0, atol=1e-12)
    np.testing.assert_allclose(table[['energy_x', 'energy_y']], direct.coordinates, rtol=0, atol=1e-12)
    reflected = server.forecast(req, heads.reflect_history(observed)).coordinates.to_numpy()
    reflected[:, 1] = heads.serving.FIELD[1] - reflected[:, 1]
    np.testing.assert_allclose(table[['energy_reflected_x', 'energy_reflected_y']], reflected, rtol=0, atol=1e-12)
    assert table.attrs['game_excluded'] is True
    with pytest.raises(ValueError, match='overlaps head fitting games'):
        heads.forecast_roster(server, fitted['fit'], raw_root=fitted['raw'])


def test_full18_fit_accepts_empty_holdout(fitted):
    checkpoint = torch.load(fitted['role'], weights_only=True)
    checkpoint['conditions']['held_games'] = []
    checkpoint['conditions']['fold'] = 0
    role = fitted['root'] / 'all_data_role.pt'
    torch.save(checkpoint, role)
    result = heads.fit(role, fitted['root'] / 'all_data_heads',
                       cache_view=dict(training=fitted['fit'], validation=fitted['held'].iloc[:0],
                                       manifest=dict(dataset_files=[dict(path=p, sha256=d)
                                                                    for p, d in fitted['hashes'].items()])),
                       raw_root=fitted['raw'], cpu_threads=1)
    assert result['training']['weeks'] == [1, 18] and result['held_game_ids'] == []


@pytest.mark.parametrize('change, message', [
    ('overlap', 'overlap'), ('fit_games', 'fitting games'),
    ('missing_play', 'play roster'), ('wrong_norm', 'normalization differs'),
    ('raw_hash', 'checksum'),
])
def test_fit_binding_fails_early(fitted, tmp_path, change, message):
    fit, held = fitted['fit'].copy(), fitted['held'].copy()
    norm = copy.deepcopy(fitted['norm'])
    hashes = dict(fitted['hashes'])
    if change == 'overlap': held = fit.iloc[:1]
    elif change == 'fit_games': fit = fit.iloc[:1]
    elif change == 'missing_play':
        # All fitting game IDs remain present, but the within-game cohort differs.
        fit.loc[0, 'play_id'] = 9
    elif change == 'wrong_norm': norm['target_mean']['dx'] += 1
    elif change == 'raw_hash': hashes['input_2023_w01.csv'] = '0' * 64
    with pytest.raises(ValueError, match=message):
        heads.fit(fitted['role'], tmp_path / 'heads', fit, held, normalization=norm,
                  raw_root=fitted['raw'], raw_sha256=hashes, cpu_threads=1)


def test_changed_role_or_heads_rejected_before_deserialization(fitted, tmp_path, monkeypatch):
    bad_role = tmp_path / 'role.pt'
    bad_role.write_bytes(b'not a torch checkpoint')
    calls = []
    load = torch.load

    def record(*args, **kwargs):
        calls.append(args[0])
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', record)
    with pytest.raises(ValueError, match='checksum'):
        heads.ForecastPredictor(bad_role, fitted['out'])
    assert calls == []
    with pytest.raises(ValueError, match='overwrite'):
        heads.fit(fitted['role'], fitted['out'], fitted['fit'], fitted['held'], cpu_threads=1)


def test_partial_final_minibatches_include_all_tracks_and_scenes(fitted):
    role = heads._RolePredictor(fitted['role'])
    observed = fitted['episodes'][0]
    req = heads._request(101, 1, observed)
    parsed = heads.serving.parse_play(req, observed)
    release, = role.releases([(101, 1, 1, parsed)])
    release.truth = _labels(observed)[['x', 'y']].to_numpy().reshape(2, 3, 2)
    # 129 two-target scenes = 258 tracks: both registered batch sizes have tails.
    releases = [release] * 129
    moving, moving_fit = heads._fit_corridor(releases, lambda _: None)
    _, energy_fit = heads._fit_energy(releases, moving.state_dict(), role.norm, lambda _: None)
    assert moving_fit['updates'] == 12 * 2
    assert energy_fit['updates'] == 8 * 3
    assert all(row['rows'] == 129 * 6 for arm in (moving_fit, energy_fit) for row in arm['epochs'])


def test_request_validation_precedes_forward(fitted):
    server = heads.ForecastPredictor(fitted['role'], fitted['out'])
    observed = fitted['episodes'][2]
    req = heads._request(103, 3, observed)
    calls = []
    hook = server.role_model.model.register_forward_hook(lambda *_: calls.append(1))
    try:
        with pytest.raises(ValueError, match='Missing or unexpected'):
            server.forecast(req.iloc[:-1], observed)
    finally:
        hook.remove()
    assert calls == []


@pytest.mark.skipif(os.environ.get('FINAL_HEADS_REAL_SMOKE') != '1',
                    reason='Explicit real-data 128-play CPU smoke only')
def test_real_128_play_role_head_smoke():
    """Retain actual head states, raw held forecasts and an auditable gate receipt."""
    from research.final_ensemble import common

    started = time.monotonic()
    manifest, fit, held, data, norm, reference, config = common.load_view(0, True)
    del data, reference, config
    role_path = common.RUN / 'gates/cpu_role/final.pt'
    out = common.RUN / 'gates/heads_smoke'
    receipt = heads.fit(role_path, out, fit, held, normalization=norm,
                        raw_sha256=manifest, cpu_threads=4)
    assert receipt['smoke'] is True and receipt['training']['plays'] == 128
    assert len(held) == 4 and set(fit.game_id).isdisjoint(held.game_id)
    torch.set_num_threads(4)
    server = heads.ForecastPredictor(role_path, out, normalization=norm)
    table = heads.forecast_roster(server, held, raw_sha256=manifest, reflection=True)
    dest = out / 'held_predictions.parquet'
    table.to_parquet(dest, index=False)
    label_reads = []
    original_reader = heads._read_week

    def only_observations(kind, *args):
        label_reads.append(kind)
        assert kind == 'input'
        return original_reader(kind, *args)

    heads._read_week = only_observations
    try:
        replay = heads.forecast_roster(server, held, raw_sha256=manifest, reflection=True)
    finally:
        heads._read_week = original_reader
    np.testing.assert_array_equal(table.to_numpy(), replay.to_numpy())
    worst = {name: 0. for name in ('role', 'moving', 'energy', 'reflected')}
    shuffle = np.random.default_rng(1327)
    forward_calls = 0
    for week, roster in held.groupby('week'):
        raw = heads._read_week('input', week, roster, common.RAW, heads._hashes(manifest), {})
        for (game, play), observed in raw.groupby(heads.PLAY_KEYS, sort=True):
            request = heads._request(game, play, observed)
            order = shuffle.permutation(len(request))
            observed = observed.sample(frac=1, random_state=561)
            request = request.iloc[order].assign(x=np.nan, y=np.inf)
            calls = []
            hook = server.role_model.model.backbone.encoder.register_forward_hook(lambda *_: calls.append(1))
            try:
                point = server.forecast(request, observed)
            finally:
                hook.remove()
            assert calls == [1]
            forward_calls += len(calls)
            keyed = table.set_index(heads.KEYS).reindex(pd.MultiIndex.from_frame(request[heads.KEYS]))
            for name, values in [('role', point.role), ('moving', point.corridor),
                                 ('energy', point.coordinates.to_numpy())]:
                delta = float(np.max(np.abs(keyed[[name + '_x', name + '_y']].to_numpy() - values)))
                worst[name] = max(worst[name], delta)
                np.testing.assert_allclose(keyed[[name + '_x', name + '_y']], values, rtol=0, atol=2e-4)
            flipped = server.predict(request, heads.reflect_history(observed)).to_numpy()
            flipped[:, 1] = heads.serving.FIELD[1] - flipped[:, 1]
            worst['reflected'] = max(worst['reflected'], float(np.max(np.abs(
                keyed[['energy_reflected_x', 'energy_reflected_y']].to_numpy() - flipped))))
            np.testing.assert_allclose(keyed[['energy_reflected_x', 'energy_reflected_y']],
                                       flipped, rtol=0, atol=2e-4)
    report = dict(schema='final-heads-real-cpu-smoke-v1', smoke=True,
        fitting_plays=len(fit), fitting_games=int(fit.game_id.nunique()),
        fitting_rows=receipt['training']['rows'], held_plays=len(held), held_rows=len(table),
        fit_game_ids=sorted(map(int, fit.game_id.unique())),
        held_game_ids=sorted(map(int, held.game_id.unique())),
        moving_passes=12, moving_seed=731, moving_updates=receipt['moving']['updates'],
        energy_passes=8, energy_seed=37, energy_updates=receipt['player_energy']['updates'],
        role_sha256=heads.sha256(role_path), normalization_sha256=norm['contract_sha256'],
        receipt_sha256=heads.sha256(out / 'fit.json'), points_sha256=heads.sha256(dest),
        batch_single_play_max_abs_yards=worst, exact_batched_replay=True,
        label_free_replay_reads=label_reads, single_encoder_passes=forward_calls,
        source_sha256=heads._sources(), elapsed_seconds=time.monotonic() - started)
    (out / 'acceptance.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True), flush=True)
