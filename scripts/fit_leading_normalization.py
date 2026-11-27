"""CPU-only, train-only normalization contract for the immutable leading cache.

CLI writes a NEW JSON sidecar, never a cache or source file. Trainer integration:
verify/load_contract(path, cache_sha256=manifest['cache_sha256']), then replace
reference = apply_normalization(reference, contract) BEFORE constructing either
LeadingPlayDataset. Save contract and contract_sha256 in the new cache manifest,
checkpoints, source snapshot and serving configuration. Never reuse old weights
or compare old scores as though preprocessing were unchanged.

Statistics use canonical, unaugmented source samples, last 20 observed frames,
all real input players, and actual requested output players/frames only. Static
player positions count once/player; passer, ball and horizon count once/play.
Auxiliary sx/sy are yards/frame, ax/ay yards/frame**2 (NOT SI velocities).
The source's fixed frame-shift transform (shift-3)/3 and role one-hots remain.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from types import FunctionType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference

SCHEMA = 'leading-normalization-v1'
PINNED_CACHE_SHA256 = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
STATIC_KEYS = ('player_last_x', 'player_last_y', 'passer_last_x', 'passer_last_y',
               'ball_land_x', 'ball_land_y', 'num_frame_output')
TARGET_KEYS = ('dx', 'dy', 'sx', 'sy', 'ax', 'ay')
MIN_STD = 1e-6


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha256(path):
    with Path(path).open('rb') as stream:
        return _stream_sha256(stream)


def _stream_sha256(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        result.update(chunk)
    return result.hexdigest()


def seal(contract):
    contract = dict(contract)
    contract.pop('contract_sha256', None)
    contract['contract_sha256'] = hashlib.sha256(canonical(contract)).hexdigest()
    return contract


def validate_contract(contract, cache_sha256=None):
    """Reject changed, incompatible, partial or nonfinite contracts."""
    if contract.get('schema') != SCHEMA or seal(contract) != contract:
        raise ValueError('Invalid normalization contract checksum/schema')
    if contract.get('source_sha256') != SOURCE_SHA256:
        raise ValueError('Normalization source checksum mismatch')
    if cache_sha256 is not None and contract.get('parent_cache_sha256') != cache_sha256:
        raise ValueError('Normalization parent cache mismatch')
    features = contract['feature_names']
    if not features or len(set(features)) != len(features):
        raise ValueError('Invalid feature names')
    for prefix, keys in [('feature', set(features) | set(STATIC_KEYS)), ('target', set(TARGET_KEYS))]:
        for suffix in ('mean', 'std'):
            values = contract[prefix + '_' + suffix]
            if set(values) != keys or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                                          or not math.isfinite(v) for v in values.values()):
                raise ValueError('Invalid normalization statistics')
            if suffix == 'std' and any(v <= 0 for v in values.values()):
                raise ValueError('Normalization standard deviations must be positive')
    return contract


def load_contract(path, cache_sha256=None):
    return validate_contract(json.loads(Path(path).read_text()), cache_sha256)


def verify_cache_binding(contract, cache):
    """Require the exact training/validation membership used for statistics."""
    validate_contract(contract)
    training, validation = split_keys(cache)
    actual = contract.get('split', {})
    expected = {'training_keys_sha256': hashlib.sha256(canonical(training)).hexdigest(),
                'validation_keys_sha256': hashlib.sha256(canonical(validation)).hexdigest()}
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError('Normalization fitting split differs from current cache')
    config_hash = hashlib.sha256(canonical(cache['source_configuration'])).hexdigest()
    if contract.get('source_configuration_sha256') != config_hash:
        raise ValueError('Normalization source configuration differs from cache')
    return contract


def apply_normalization(reference, contract):
    """Return isolated source namespace/class; do not mutate archived globals.

    Pinned __init__ reads feature_mean/std and target_mean/std from its function
    globals. Updating a returned reference dict alone is insufficient. Rebind
    __init__ to an isolated globals copy; all other pinned methods are inherited.
    Both source and LeadingPlayDataset then read the exact same statistics.
    """
    validate_contract(contract)
    result = dict(reference)
    for name in ('feature_mean', 'feature_std', 'target_mean', 'target_std'):
        result[name] = dict(contract[name])
    original = reference['TrainDataset']
    namespace = dict(original.__init__.__globals__)
    namespace.update({key: result[key] for key in ('feature_mean', 'feature_std', 'target_mean', 'target_std')})
    initializer = FunctionType(original.__init__.__code__, namespace,
                               original.__init__.__name__, original.__init__.__defaults__,
                               original.__init__.__closure__)
    result['TrainDataset'] = type('NormalizedTrainDataset', (original,), {'__init__': initializer})
    return result


class Moments:
    """Float64 Chan merge in deterministic play order, population variance."""
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise ValueError('Empty/nonfinite training values')
        n = values.size
        mean = float(values.mean())
        m2 = float(np.square(values - mean).sum())
        delta = mean - self.mean
        total = self.n + n
        self.m2 += m2 + delta * delta * self.n * n / total
        self.mean += delta * n / total
        self.n = total

    def statistics(self):
        if not self.n:
            raise ValueError('No training observations')
        return self.mean, max(math.sqrt(max(self.m2 / self.n, 0.0)), MIN_STD)


def split_keys(cache):
    """Validate metadata only; never index validation feature/target values."""
    splits = []
    for label in ('training', 'validation'):
        frame = cache[label]
        required = ['game_id', 'play_id', 'game_play_id', 'week']
        if frame.empty or frame[required].isna().any().any():
            raise ValueError('Empty/null split metadata')
        keys = []
        for game, play, identity, week in frame[required].itertuples(index=False, name=None):
            if any(str(int(value)) != str(value) or int(value) < 1 for value in (game, play, week)):
                raise ValueError('Invalid numeric split identities')
            if str(identity) != f'{int(game)}_{int(play)}':
                raise ValueError('Split game/play identity mismatch')
            keys.append((int(game), int(play), str(identity), int(week)))
        if len({key[2] for key in keys}) != len(keys):
            raise ValueError('Duplicate split plays')
        splits.append(sorted(keys))
    train, validation = splits
    if {x[0] for x in train} & {x[0] for x in validation}:
        raise ValueError('Overlapping training/validation games')
    if max(x[3] for x in train) >= min(x[3] for x in validation):
        raise ValueError('Training must precede validation weeks')
    return train, validation


def fit_contract(cache, reference, configuration, parent_cache_sha256, progress=None):
    """Fit every training play once; no random sampling, augmentation or CUDA."""
    train, validation = split_keys(cache)
    config = json.loads(json.dumps(dict(configuration)))
    if cache['source_configuration'] != config or cache['source_sha256'] != SOURCE_SHA256:
        raise ValueError('Cache/source configuration mismatch')
    names = list(configuration.ext_feat_names)
    feature_keys = sorted(set(names) | set(STATIC_KEYS))
    identity = seal(dict(schema=SCHEMA, source_sha256=SOURCE_SHA256, feature_names=names,
                         feature_mean=dict.fromkeys(feature_keys, 0.0),
                         feature_std=dict.fromkeys(feature_keys, 1.0),
                         target_mean=dict.fromkeys(TARGET_KEYS, 0.0),
                         target_std=dict.fromkeys(TARGET_KEYS, 1.0)))
    neutral = apply_normalization(reference, identity)
    # Pass only training entries to the pinned dataset; validation values are never read.
    data = {key[2]: cache['data'][key[2]] for key in train}
    frame = cache['training'].set_index('game_play_id').loc[[key[2] for key in train]].reset_index()
    dataset = neutral['TrainDataset'](frame, data, configuration, is_train=False)
    features = {key: Moments() for key in feature_keys}
    targets = {key: Moments() for key in TARGET_KEYS}
    for index, key in enumerate(train):
        item = data[key[2]]
        history, future = np.asarray(item['i_data']), np.asarray(item['o_data'])
        ball = np.asarray(item['ball_land_xy'])
        if (history.ndim != 3 or history.shape[2] != 6 or not 1 <= history.shape[0] <= 22
                or history.shape[1] < 2 or future.ndim != 3 or future.shape[2] != 2
                or not 1 <= future.shape[0] <= history.shape[0] or not 1 <= future.shape[1] <= 48
                or ball.shape != (2,) or not all(np.isfinite(v).all() for v in (history, future, ball))):
            raise ValueError(f'Invalid/nonfinite training grid: {key[2]}')
        info = item['i_info_df']
        if (len(info) != history.shape[0] or info['player_role'].eq('Passer').sum() != 1
                or info['player_role'].eq('Targeted Receiver').sum() != 1
                or not np.array_equal(info.index, np.arange(len(info)))
                or not np.array_equal(info['player_to_predict'].to_numpy(),
                                      np.arange(len(info)) < future.shape[0])):
            raise ValueError(f'Invalid training player layout: {key[2]}')
        sample = dataset[index]
        players, length = history.shape[0], min(history.shape[1], 20)
        for channel, name in enumerate(names):
            features[name].add(sample['dynamic_feat'][channel, :players, -length:].numpy())
        static = sample['static_feat'].numpy()
        for channel, name in enumerate(('player_last_x', 'player_last_y'), 10):
            features[name].add(static[:players, channel])
        for channel, name in ((4, 'num_frame_output'), (6, 'passer_last_x'),
                              (7, 'passer_last_y'), (8, 'ball_land_x'), (9, 'ball_land_y')):
            features[name].add(static[0, channel])
        out_players, horizon = future.shape[:2]
        for field, keys in [('target_xy', TARGET_KEYS[:2]), ('target_sa', TARGET_KEYS[2:])]:
            for channel, name in enumerate(keys):
                targets[name].add(sample[field][channel, :out_players, :horizon].numpy())
        if progress and ((index + 1) % 1000 == 0 or index + 1 == len(train)):
            progress(index + 1, len(train))
    contract = dict(schema=SCHEMA, source_sha256=SOURCE_SHA256,
                    parent_cache_sha256=parent_cache_sha256,
                    feature_names=names, source_configuration_sha256=hashlib.sha256(canonical(config)).hexdigest(),
                    split=dict(training_plays=len(train), validation_plays=len(validation),
                               training_games=len({x[0] for x in train}),
                               training_weeks=sorted({x[3] for x in train}),
                               validation_weeks=sorted({x[3] for x in validation}),
                               training_keys_sha256=hashlib.sha256(canonical(train)).hexdigest(),
                               validation_keys_sha256=hashlib.sha256(canonical(validation)).hexdigest()),
                    recipe=dict(augmentation=False, history_frames=20, padding=False,
                                variance='population_ddof_0', minimum_std=MIN_STD,
                                order='numeric game_id, play_id; source player/frame order',
                                dynamic_weight='each real player/history frame',
                                static_weight='player positions once/player; other fields once/play',
                                targets_weight='each requested player/future frame',
                                auxiliary_units='yards/frame; yards/frame**2; frame=0.1 seconds',
                                shift_transform='(shift-3)/3 unchanged',
                                archived_statistics_provenance='unknown; not used in fitting'),
                    integration=dict(loader='load_contract(path, cache_sha256=manifest[cache_sha256])',
                                     reference='reference = apply_normalization(reference, contract) before both datasets',
                                     manifest='New independent manifest must pin parent cache, this contract and implementation hashes',
                                     checkpoint='Persist contract and hash; restore for training/evaluation/serving',
                                     comparison='Retrain matched champion; old normalization scores are a different protocol'))
    for prefix, moments in [('feature', features), ('target', targets)]:
        contract[prefix + '_mean'] = {key: value.statistics()[0] for key, value in moments.items()}
        contract[prefix + '_std'] = {key: value.statistics()[1] for key, value in moments.items()}
        contract[prefix + '_count'] = {key: int(value.n) for key, value in moments.items()}
    return validate_contract(seal(contract), parent_cache_sha256)


def fit_verified_cache(cache_dir, expected_cache_sha256=PINNED_CACHE_SHA256, progress=None):
    """Only load a trusted local pickle after hashing the SAME open stream."""
    cache_dir = Path(cache_dir)
    manifest_path, data_path = cache_dir / 'manifest.json', cache_dir / 'data.pkl'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    with data_path.open('rb') as stream:
        checksum = _stream_sha256(stream)
        if checksum != expected_cache_sha256 or checksum != manifest['cache_sha256']:
            raise ValueError('Cache checksum mismatch (pickle not loaded)')
        if manifest['source_sha256'] != SOURCE_SHA256 or data_path.stat().st_size != manifest['cache_bytes']:
            raise ValueError('Cache source/size mismatch')
        stream.seek(0)
        cache = pickle.load(stream)  # Trusted locally built, checksum-verified cache only.
    reference, configuration = _load_reference(SOURCE)
    if (cache['source_configuration'] != manifest['source_configuration']
            or len(cache['training']) != manifest['training_plays']
            or len(cache['validation']) != manifest['validation_plays']):
        raise ValueError('Cache payload/manifest mismatch')
    result = fit_contract(cache, reference, configuration, checksum, progress)
    result['parent_manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
    result['implementation_sha256'] = {str(path.relative_to(ROOT)): sha256(path)
                                       for path in (Path(__file__).resolve(), ROOT / 'src/nfl_reference_predict.py')}
    if sha256(data_path) != checksum or manifest_path.read_bytes() != manifest_bytes:
        raise ValueError('Parent cache changed during fitting')
    return seal(result)


def write_new_contract(path, contract):
    """Exclusive create; refuse overwrites, remove incomplete output on errors."""
    validate_contract(contract)
    path = Path(path)
    with path.open('x') as stream:
        try:
            stream.write(json.dumps(contract, sort_keys=True, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            path.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/cache/leading_reference')
    parser.add_argument('--expected-cache-sha256', default=PINNED_CACHE_SHA256)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT) or args.output.exists():
        raise ValueError('Output must be a NEW file within the project workspace')
    import torch
    torch.set_num_threads(1)
    result = fit_verified_cache(args.cache, args.expected_cache_sha256,
                                lambda done, total: print(f'fit {done}/{total} training plays', flush=True))
    write_new_contract(args.output, result)
    print(json.dumps(dict(output=str(args.output), contract_sha256=result['contract_sha256'],
                          split=result['split'])), flush=True)


if __name__ == '__main__':
    main()
