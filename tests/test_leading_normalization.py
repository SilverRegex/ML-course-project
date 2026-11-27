"""CPU contracts for train-only fitting; synthetic values, no GPU or remote."""
import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import fit_leading_normalization as normalization
from nfl_leading_dataset import LeadingPlayDataset
from nfl_reference_predict import SOURCE, _load_reference


@pytest.fixture(scope='module')
def reference():
    return _load_reference(SOURCE)


@pytest.fixture
def cache(reference):
    _, cfg = reference
    data, rows = {}, []
    for index, (game, week, frames, horizon) in enumerate([(101, 1, 3, 2), (102, 2, 24, 3), (201, 17, 4, 2)]):
        key = f'{game}_1'
        time = np.arange(frames, dtype=np.float32)[None, :]
        player = np.arange(3, dtype=np.float32)[:, None]
        history = np.empty((3, frames, 6), dtype=np.float32)
        history[..., 0] = 10 + 7 * player + (index + 1) * time
        history[..., 1] = 4 + 3 * player + 0.25 * time**2
        history[..., 2] = 2 + player + 0.1 * time
        history[..., 3] = 0.2
        history[..., 4] = 30 + player * 45 + time
        history[..., 5] = 90 + player * 20 + time
        steps = np.arange(1, horizon + 1, dtype=np.float32)[None, :, None]
        future = history[:1, -1:, :2] + steps * np.array([0.3, -0.2], np.float32)
        future += steps**2 * np.array([0.1, 0.03], np.float32)
        data[key] = dict(i_data=history, o_data=future,
                         i_info_df=pd.DataFrame(dict(player_role=['Targeted Receiver', 'Passer', 'Defensive Coverage'],
                                                      player_to_predict=[True, False, False])),
                         ball_land_xy=np.array([40 + index, 20 - index], dtype=np.float32),
                         o_df=pd.DataFrame(dict(frame_id=np.arange(1, horizon + 1))))
        rows.append(dict(game_id=str(game), play_id='1', game_play_id=key, week=week))
    return dict(training=pd.DataFrame(rows[:2]), validation=pd.DataFrame(rows[2:]), data=data,
                source_sha256=normalization.SOURCE_SHA256,
                source_configuration=json.loads(json.dumps(dict(cfg))))


def fit(cache, reference):
    ref, cfg = reference
    return normalization.fit_contract(cache, ref, cfg, 'test-cache')


@pytest.fixture
def contract(cache, reference):
    return fit(cache, reference)


def test_fitting_split_and_configuration_binding(contract, cache):
    normalization.verify_cache_binding(contract, cache)
    changed = copy.deepcopy(contract)
    changed['split']['training_keys_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='fitting split'):
        normalization.verify_cache_binding(normalization.seal(changed), cache)
    changed = copy.deepcopy(contract)
    changed['source_configuration_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='source configuration'):
        normalization.verify_cache_binding(normalization.seal(changed), cache)


def expected_vectors(cache, cfg):
    dynamic = {name: [] for name in cfg.ext_feat_names}
    target = {name: [] for name in normalization.TARGET_KEYS}
    static = {name: [] for name in normalization.STATIC_KEYS}
    for key in ['101_1', '102_1']:
        item = cache['data'][key]
        h, f, ball = item['i_data'], item['o_data'], item['ball_land_xy']
        window = h[:, -20:]
        values = dict(x=window[..., 0], y=window[..., 1],
                      ori_sin=np.sin(np.deg2rad(window[..., 5])),
                      ori_cos=np.cos(np.deg2rad(window[..., 5])),
                      dir_sin_s=np.sin(np.deg2rad(window[..., 4])) * window[..., 2],
                      dir_cos_s=np.cos(np.deg2rad(window[..., 4])) * window[..., 2],
                      ball_land_x_dx=ball[0] - window[..., 0],
                      ball_land_y_dy=ball[1] - window[..., 1],
                      receiver_dx=window[0:1, :, 0] - window[..., 0],
                      receiver_dy=window[0:1, :, 1] - window[..., 1])
        for name in dynamic:
            dynamic[name].extend(values[name].flatten())
        for dim, axis in enumerate(('x', 'y')):
            static['player_last_' + axis].extend(h[:, -1, dim])
            static['passer_last_' + axis].append(h[1, -1, dim])
            static['ball_land_' + axis].append(ball[dim])
        static['num_frame_output'].append(f.shape[1])
        displacement = f - h[:len(f), -1:, :2]
        first = np.diff(np.concatenate([h[:len(f), -2:, :2], f], axis=1), axis=1)
        second = np.diff(first, axis=1)
        for dim, axis in enumerate(('x', 'y')):
            target['d' + axis].extend(displacement[..., dim].flatten())
            target['s' + axis].extend(first[:, 1:, dim].flatten())
            target['a' + axis].extend(second[..., dim].flatten())
    return {**dynamic, **static}, target


def test_exact_population_statistics_exclude_padding_and_old_history(cache, reference, contract):
    features, targets = expected_vectors(cache, reference[1])
    for prefix, values in [('feature', features), ('target', targets)]:
        for name, raw in values.items():
            raw = np.asarray(raw, dtype=np.float64)
            assert contract[prefix + '_count'][name] == raw.size
            assert contract[prefix + '_mean'][name] == pytest.approx(raw.mean(), abs=1e-12)
            assert contract[prefix + '_std'][name] == pytest.approx(max(raw.std(), normalization.MIN_STD), abs=1e-12)
    assert contract['feature_count']['x'] == 3 * (3 + 20)
    assert contract['feature_count']['passer_last_x'] == 2
    assert contract['target_count']['dx'] == 5


def test_deterministic_under_row_dictionary_and_rng_order(cache, reference, contract):
    changed = copy.deepcopy(cache)
    changed['training'] = changed['training'].iloc[::-1]
    changed['data'] = dict(reversed(list(changed['data'].items())))
    np.random.seed(781)
    before = np.random.get_state()
    assert fit(changed, reference) == contract
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_validation_values_never_read(cache, reference, contract):
    changed = copy.deepcopy(cache)
    changed['data']['201_1'] = object()  # Any validation-value read would fail.
    assert fit(changed, reference) == contract


@pytest.mark.parametrize('failure', ['game_overlap', 'week_overlap', 'duplicate', 'identity', 'empty'])
def test_invalid_split_metadata_fails(cache, reference, failure):
    changed = copy.deepcopy(cache)
    if failure == 'game_overlap':
        changed['validation'].loc[0, ['game_id', 'game_play_id']] = ['101', '101_1']
    elif failure == 'week_overlap':
        changed['validation'].loc[0, 'week'] = 2
    elif failure == 'duplicate':
        changed['training'] = pd.concat([changed['training'], changed['training'].iloc[:1]])
    elif failure == 'identity':
        changed['training'].loc[0, 'game_play_id'] = 'wrong'
    else:
        changed['training'] = changed['training'].iloc[:0]
    with pytest.raises(ValueError):
        fit(changed, reference)


@pytest.mark.parametrize('failure', ['nan_history', 'nan_future', 'nan_ball', 'short', 'roles', 'layout', 'config', 'source'])
def test_invalid_training_values_fail_before_source_nan_replacement(cache, reference, failure):
    changed = copy.deepcopy(cache)
    item = changed['data']['101_1']
    if failure == 'nan_history':
        item['i_data'][0, 0, 0] = np.nan
    elif failure == 'nan_future':
        item['o_data'][0, 0, 0] = np.nan
    elif failure == 'nan_ball':
        item['ball_land_xy'][0] = np.nan
    elif failure == 'short':
        item['i_data'] = item['i_data'][:, :1]
    elif failure == 'roles':
        item['i_info_df'].loc[1, 'player_role'] = 'Targeted Receiver'
    elif failure == 'layout':
        item['i_info_df'].loc[2, 'player_to_predict'] = True
    elif failure == 'config':
        changed['source_configuration']['input_sequence_size'] = 19
    else:
        changed['source_sha256'] = 'bad'
    with pytest.raises(ValueError):
        fit(changed, reference)


def test_constant_feature_has_explicit_floor():
    moments = normalization.Moments()
    moments.add([7, 7, 7])
    moments.add([7])
    assert moments.statistics() == (7, normalization.MIN_STD)


def test_binding_matches_source_and_physical_inverse_without_mutation(cache, reference, contract):
    ref, cfg = reference
    old = copy.deepcopy({key: ref[key] for key in ['feature_mean', 'feature_std', 'target_mean', 'target_std']})
    bound = normalization.apply_normalization(ref, contract)
    dataset = LeadingPlayDataset(bound, cfg, cache['training'], cache['data'], train=False)
    expected, _ = expected_vectors(cache, cfg)
    sample = dataset[0]
    h = cache['data']['101_1']['i_data']
    physical = sample['dynamic'][:3, -3:, 0].numpy() * contract['feature_std']['x'] + contract['feature_mean']['x']
    np.testing.assert_allclose(physical, h[..., 0], atol=1e-6)
    disp = sample['target'][:1, :2].numpy() * dataset.target_std + dataset.target_mean
    np.testing.assert_allclose(disp, cache['data']['101_1']['o_data'] - h[:1, -1:, :2], atol=2e-7)
    aux = sample['auxiliary_target'][:1, :2].numpy() * dataset.auxiliary_std + dataset.auxiliary_mean
    f = cache['data']['101_1']['o_data']
    first = np.diff(np.concatenate([h[:1, -2:, :2], f], axis=1), axis=1)
    np.testing.assert_allclose(aux, np.concatenate([first[:, 1:], np.diff(first, axis=1)], axis=-1), atol=2e-7)
    np.testing.assert_allclose(dataset.source.feat_mean, [contract['feature_mean'][name] for name in cfg.ext_feat_names])
    for name in old:
        assert ref[name] == old[name]
    # A second contract must not change the first bound class or original source.
    altered = copy.deepcopy(contract)
    altered['feature_mean']['x'] += 100
    altered = normalization.seal(altered)
    second = normalization.apply_normalization(ref, altered)
    assert second['TrainDataset'].__init__.__globals__['feature_mean']['x'] != bound['feature_mean']['x']
    assert bound['TrainDataset'].__init__.__globals__['feature_mean']['x'] == contract['feature_mean']['x']


@pytest.mark.parametrize('failure', ['checksum', 'parent', 'zero_std', 'nan', 'missing', 'schema', 'source'])
def test_contract_integrity_validation(contract, failure):
    changed = copy.deepcopy(contract)
    if failure == 'checksum':
        changed['target_mean']['dx'] += 1
    elif failure == 'parent':
        with pytest.raises(ValueError, match='parent cache'):
            normalization.validate_contract(changed, 'other-cache')
        return
    else:
        if failure == 'zero_std':
            changed['target_std']['dx'] = 0
        elif failure == 'nan':
            changed['target_mean']['dx'] = float('nan')
            with pytest.raises(ValueError):
                normalization.seal(changed)
            return
        elif failure == 'missing':
            del changed['feature_std']['x']
        elif failure == 'schema':
            changed['schema'] = 'other'
        else:
            changed['source_sha256'] = 'other'
        changed = normalization.seal(changed)
    with pytest.raises(ValueError):
        normalization.validate_contract(changed)


def test_new_output_never_overwrites(tmp_path, contract):
    path = tmp_path / 'normalization.json'
    normalization.write_new_contract(path, contract)
    assert normalization.load_contract(path, 'test-cache') == contract
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        normalization.write_new_contract(path, contract)
    assert path.read_bytes() == before


def write_cache(tmp_path, cache):
    path = tmp_path / 'data.pkl'
    path.write_bytes(pickle.dumps(cache, protocol=5))
    checksum = normalization.sha256(path)
    manifest = dict(cache_sha256=checksum, source_sha256=normalization.SOURCE_SHA256,
                    cache_bytes=path.stat().st_size, training_plays=2, validation_plays=1,
                    source_configuration=cache['source_configuration'])
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    return checksum


def test_verified_cache_and_no_parent_mutation(tmp_path, cache):
    checksum = write_cache(tmp_path, cache)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    contract = normalization.fit_verified_cache(tmp_path, checksum)
    assert contract['parent_cache_sha256'] == checksum
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert normalization.fit_verified_cache(tmp_path, checksum) == contract


def test_checksum_failure_never_unpickles(tmp_path, cache, monkeypatch):
    write_cache(tmp_path, cache)
    def forbidden(*args):
        raise AssertionError('Unverified pickle read')
    monkeypatch.setattr(normalization.pickle, 'load', forbidden)
    with pytest.raises(ValueError, match='checksum mismatch'):
        normalization.fit_verified_cache(tmp_path, 'wrong')


def test_manifest_size_and_source_are_checked(tmp_path, cache):
    checksum = write_cache(tmp_path, cache)
    path = tmp_path / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['cache_bytes'] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='source/size'):
        normalization.fit_verified_cache(tmp_path, checksum)


def test_archived_statistics_do_not_influence_fit(cache, reference, contract):
    ref, cfg = reference
    changed = dict(ref)
    for name in ('feature_mean', 'target_mean'):
        changed[name] = dict.fromkeys(ref[name], 100000.0)
    for name in ('feature_std', 'target_std'):
        changed[name] = dict.fromkeys(ref[name], 100.0)
    assert normalization.fit_contract(cache, changed, cfg, 'test-cache') == contract


def test_fitting_preserves_training_arrays_and_source_stats(cache, reference):
    raw_before = pickle.dumps(cache, protocol=5)
    ref, _ = reference
    source_before = copy.deepcopy({key: ref[key] for key in
                                   ['feature_mean', 'feature_std', 'target_mean', 'target_std']})
    fit(cache, reference)
    assert pickle.dumps(cache, protocol=5) == raw_before
    assert {key: ref[key] for key in source_before} == source_before


def test_manifest_payload_mismatch_rejected(tmp_path, cache):
    checksum = write_cache(tmp_path, cache)
    path = tmp_path / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['training_plays'] = 3
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='payload/manifest'):
        normalization.fit_verified_cache(tmp_path, checksum)


def test_rebound_datasets_have_finite_training_and_masked_padding(cache, reference, contract):
    ref, cfg = reference
    dataset = LeadingPlayDataset(normalization.apply_normalization(ref, contract), cfg,
                                 cache['training'], cache['data'], train=True, seed=9)
    for index in range(len(dataset)):
        sample = dataset[index]
        for name in ('dynamic', 'static', 'target', 'auxiliary_target'):
            assert torch.isfinite(sample[name]).all()
        assert not sample['target_mask'][1:].any()
        assert not sample['dynamic'][3:].any()
