"""Refit the registered corridor and energy heads for one newly trained role model.

``fit(role_path, outdir, fit_roster, held_roster, normalization=..., ...)`` reads
only the fitting roster's raw observations/outcomes. It makes its own role
proposals, keeps original CSV release coordinates, and joins labels by all four
request keys. No archived proposals, heads, extraction tables or split counts
are used. The fixed recipes include the last incomplete minibatch.

``ForecastPredictor(role_path, outdir).forecast(request, observations)`` serves
one complete play. ``forecast``/``forecast_roster`` batch a game-excluded roster
without opening output CSVs. All coordinates use original field yards.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
from threading import Lock
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from research.flight_corridor.features import make_features
from research.joint_energy_decoder.scene import SceneHead, objective
from research.role_corridor_serving import predictor as serving


ROOT = Path(__file__).resolve().parents[2]
KEYS = serving.KEYS
PLAY_KEYS = KEYS[:2]
SCHEMA = 'final-ensemble-heads-v1'
RECIPE = {
    'moving': dict(seed=731, passes=12, batch_size=256, learning_rate=.001,
                   weight_decay=.0001, gradient_norm=1., inputs=29, hidden=32),
    'player_energy': dict(seed=37, passes=8, batch_size=64, learning_rate=.0005,
                          weight_decay=.0001, gradient_norm=10., inputs=269,
                          atoms=4, context=256),
    'partial_minibatch': 'include',
    'track_order': 'game_id,play_id,nfl_id',
    'scene_order': 'game_id,play_id',
    'physical_release': 'original raw input float64 xy',
}
SOURCE_FILES = (
    'research/final_ensemble/heads.py',
    'research/flight_corridor/features.py',
    'research/flight_corridor/run.py',
    'research/role_corridor_energy/fit.py',
    'research/role_corridor_serving/predictor.py',
    'research/joint_energy_decoder/scene.py',
    'src/nfl_role_decomposition.py',
    'src/nfl_champion.py',
    'src/nfl_champion_context.py',
    'src/nfl_exploration_common.py',
    'src/nfl_primary_path_scores.py',
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _sources():
    return {name: sha256(ROOT / name) for name in SOURCE_FILES}


def _load(path, expected):
    # Check the exact bytes that are deserialized, before torch.load is called.
    with Path(path).open('rb') as stream:
        _require(hashlib.file_digest(stream, 'sha256').hexdigest() == expected,
                 f'Checkpoint checksum mismatch: {path}')
        stream.seek(0)
        return torch.load(stream, map_location='cpu', weights_only=True)


def _roster(frame, *, allow_empty=False):
    if frame is None:
        frame = pd.DataFrame(columns=PLAY_KEYS + ['week'])
    _require(isinstance(frame, pd.DataFrame), 'Roster must be a pandas DataFrame')
    _require(set(PLAY_KEYS + ['week']).issubset(frame), 'Roster needs game_id, play_id, week')
    frame = frame[PLAY_KEYS + ['week']].copy()
    _require(allow_empty or not frame.empty, 'Empty fitting/prediction roster')
    if frame.empty:
        return frame.astype('int64')
    for key in frame:
        frame[key] = serving.positive_ints(frame[key], f'roster.{key}')
    _require(not frame.duplicated(PLAY_KEYS).any(), 'Duplicate roster play')
    _require(frame.week.between(1, 18).all(), 'Roster week must be in 1..18')
    _require(frame.groupby('game_id').week.nunique().eq(1).all(), 'Game spans multiple weeks')
    return frame.sort_values(PLAY_KEYS, ignore_index=True)


def _roster_digest(frame):
    return _digest(frame[PLAY_KEYS + ['week']].to_numpy(dtype='int64').tolist())


def _cohort_digest(frame):
    return _digest([(int(g), int(p), f'{int(g)}_{int(p)}', int(w))
                    for g, p, w in frame.itertuples(index=False, name=None)])


def _game_ids(checkpoint, name):
    conditions = checkpoint.get('conditions', {})
    value = checkpoint.get(name + '_game_ids', conditions.get(name + '_game_ids'))
    if value is None:
        value = checkpoint.get(name + '_games', conditions.get(name + '_games'))
    _require(isinstance(value, (list, tuple)), f'Role checkpoint needs explicit {name}_game_ids')
    _require(all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in value),
             f'Invalid role {name}_game_ids')
    _require(len(value) == len(set(value)), f'Duplicate role {name}_game_ids')
    return sorted(value)


def _normalization(checkpoint, supplied):
    stored = checkpoint.get('normalization', checkpoint.get('conditions', {}).get('normalization'))
    _require(isinstance(stored, dict), 'Role checkpoint has no normalization')
    norm = json.loads(_canonical(stored if supplied is None else supplied))
    _require(norm == stored, 'Supplied normalization differs from role checkpoint')
    _require(norm.get('feature_names') == serving.DYNAMIC, 'Wrong dynamic feature contract')
    if 'contract_sha256' in norm:
        body = {k: v for k, v in norm.items() if k != 'contract_sha256'}
        _require(_digest(body) == norm['contract_sha256'], 'Normalization contract checksum mismatch')
    required = {
        'feature': set(serving.DYNAMIC) | {'num_frame_output', 'passer_last_x', 'passer_last_y',
                                         'ball_land_x', 'ball_land_y', 'player_last_x', 'player_last_y'},
        'target': {'dx', 'dy'},
    }
    for prefix, names in required.items():
        for suffix in ('mean', 'std'):
            values = norm.get(prefix + '_' + suffix, {})
            _require(names <= set(values), f'Missing {prefix} normalization statistics')
            _require(all(isinstance(values[k], (int, float)) and not isinstance(values[k], bool)
                         and math.isfinite(values[k]) for k in names), 'Nonfinite normalization')
            if suffix == 'std':
                _require(all(values[k] > 0 for k in names), 'Nonpositive normalization scale')
    return norm


class Correction(nn.Module):
    """The unchanged 29 -> 32 -> 2 moving-corridor anchor readout."""

    def __init__(self, inputs=29):
        super().__init__()
        self.hidden = nn.Linear(inputs, 32)
        self.coeff = nn.Linear(32, 2)
        nn.init.zeros_(self.coeff.weight)
        nn.init.zeros_(self.coeff.bias)

    def forward(self, x, basis):
        velocity = 1.5 * self.coeff(nn.functional.silu(self.hidden(x))).tanh()
        return torch.bmm(basis, velocity)


@dataclass
class _Release:
    game: int
    play: int
    week: int
    inputs: serving.Play
    role: np.ndarray
    context: np.ndarray
    truth: np.ndarray | None = None


class _RolePredictor:
    def __init__(self, role_path, normalization=None, *, expected=None):
        self.role_sha256 = expected or sha256(role_path)
        checkpoint = _load(role_path, self.role_sha256)
        _require(checkpoint.get('model') == 'role', 'Need a newly trained final-ensemble role checkpoint')
        self.smoke = bool(checkpoint.get('conditions', {}).get('smoke', False))
        self.fold = checkpoint.get('conditions', {}).get('fold')
        self.seed = checkpoint.get('seed')
        source_pins = checkpoint.get('conditions', {}).get('source_sha256', {})
        for name in SOURCE_FILES:
            if name in source_pins:
                _require(sha256(ROOT / name) == source_pins[name],
                         f'Role checkpoint inference source mismatch: {name}')
        self.fit_games = _game_ids(checkpoint, 'fit')
        self.held_games = _game_ids(checkpoint, 'held')
        self.fit_cohort_sha256 = checkpoint.get('conditions', {}).get('fit_keys_sha256')
        _require(not set(self.fit_games).intersection(self.held_games), 'Role fitting/held games overlap')
        self.norm = _normalization(checkpoint, normalization)
        self.normalization_sha256 = _digest(self.norm)
        declared_norm = checkpoint.get('conditions', {}).get('normalization_sha256')
        if declared_norm is not None:
            _require(declared_norm == self.norm.get('contract_sha256', self.normalization_sha256),
                     'Role normalization metadata mismatch')
        controls = dict(checkpoint.get('controls', {}))
        controls.setdefault('mode', 'role')
        _require(controls['mode'] == 'role', 'Role readouts require role-specialized routing')
        controls.setdefault('hidden_dim', checkpoint.get('hidden_dim', 256))
        _require(controls['hidden_dim'] == 256, 'Energy head needs 256 role context channels')
        with torch.random.fork_rng(devices=[]):
            self.model = serving.RoleDecompositionModel(**controls).cpu().eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.mean = np.array([self.norm['target_mean'][k] for k in ('dx', 'dy')])
        self.std = np.array([self.norm['target_std'][k] for k in ('dx', 'dy')])
        self._capture_lock = Lock()

    @torch.inference_mode()
    def releases(self, chunk):
        encoded = [serving.encode(p, self.norm) for _, _, _, p in chunk]
        batch = {key: torch.cat([item[key] for item in encoded]) for key in encoded[0]}
        captured = []
        with self._capture_lock:
            handle = self.model.backbone.encoder.register_forward_hook(
                lambda _module, _args, output: captured.append(output))
            try:
                mean = self.model(batch)['mean'].numpy()
            finally:
                handle.remove()
        _require(len(captured) == 1, 'Expected one role representation capture')
        context = captured[0].numpy()
        result = []
        for index, (game, play, week, parsed) in enumerate(chunk):
            n, h = parsed.targets, parsed.horizon
            sign = -1. if parsed.left else 1.
            role = parsed.release[:n, None] + sign * (mean[index, :n, :h].astype('float64') * self.std + self.mean)
            features = context[index, :n].copy()
            _require(role.shape == (n, h, 2) and features.shape == (n, 256)
                     and np.isfinite(role).all() and np.isfinite(features).all(), 'Invalid role proposal/context')
            result.append(_Release(game, play, week, parsed, role, features))
        return result


def _hashes(value):
    if value is None:
        return None
    if 'dataset_files' in value:
        value = value['dataset_files']
    if isinstance(value, list):
        value = {row['path']: row['sha256'] for row in value}
    _require(isinstance(value, dict), 'Raw hashes need a mapping or dataset_files manifest')
    result = {}
    for path, digest in value.items():
        name = Path(path).name
        _require(name not in result or result[name] == digest, 'Conflicting raw-file hashes')
        result[name] = digest
    return result


def _read_week(kind, week, roster, raw_root, expected, observed_hashes):
    path = Path(raw_root) / f'{kind}_2023_w{int(week):02d}.csv'
    # Hash the full immutable file, but materialize only fitting/requested plays.
    # No held feature or outcome row is parsed into a training DataFrame.
    allowed = {f'{int(g)},{int(p)}'.encode()
               for g, p in roster[PLAY_KEYS].itertuples(index=False, name=None)}
    selected = io.BytesIO()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        header = stream.readline()
        _require(header.startswith(b'game_id,play_id,'), 'Unexpected raw CSV key layout')
        digest.update(header)
        selected.write(header)
        for line in stream:
            digest.update(line)
            end = line.find(b',', line.find(b',') + 1)
            if line[:end] in allowed:
                selected.write(line)
    actual = digest.hexdigest()
    if expected is not None:
        _require(path.name in expected, f'Missing pinned raw-file hash: {path.name}')
        _require(actual == expected[path.name], f'Raw checksum mismatch: {path.name}')
    observed_hashes[path.name] = actual
    columns = serving.HISTORY if kind == 'input' else KEYS + ['x', 'y']
    selected.seek(0)
    frame = pd.read_csv(selected, usecols=columns)
    frame = frame.merge(roster[PLAY_KEYS], on=PLAY_KEYS, how='inner', validate='many_to_one')
    _require(not frame.duplicated(KEYS).any(), f'Duplicate raw {kind} key')
    found = frame[PLAY_KEYS].drop_duplicates().sort_values(PLAY_KEYS, ignore_index=True)
    _require(found.equals(roster[PLAY_KEYS].sort_values(PLAY_KEYS, ignore_index=True)),
             f'Incomplete raw {kind} play coverage')
    return frame


def _request(game, play, observed):
    metadata = observed.sort_values(['player_to_predict', 'nfl_id', 'frame_id'],
                                    ascending=[False, True, True]).drop_duplicates('nfl_id')
    selected = metadata.loc[metadata.player_to_predict]
    h = int(metadata.num_frames_output.iloc[0])
    return pd.DataFrame(dict(game_id=int(game), play_id=int(play),
                             nfl_id=np.repeat(selected.nfl_id.to_numpy(), h),
                             frame_id=np.tile(np.arange(1, h + 1), len(selected))))


def _observed_plays(raw, roster):
    indices = raw.groupby(PLAY_KEYS, sort=False).indices
    for row in roster.itertuples(index=False):
        observed = raw.iloc[indices[row.game_id, row.play_id]]
        request = _request(row.game_id, row.play_id, observed)
        yield row.game_id, row.play_id, row.week, serving.parse_play(request, observed)


def _chunks(iterator, size=64):
    queue = []
    for item in iterator:
        queue.append(item)
        if len(queue) == size:
            yield queue
            queue = []
    if queue:
        yield queue


def _align_labels(release, labels):
    p = release.inputs
    expected = pd.MultiIndex.from_arrays([
        np.full(p.targets * p.horizon, release.game),
        np.full(p.targets * p.horizon, release.play),
        np.repeat(p.ids[:p.targets], p.horizon),
        np.tile(np.arange(1, p.horizon + 1), p.targets),
    ], names=KEYS)
    actual = pd.MultiIndex.from_frame(labels[KEYS])
    _require(not actual.has_duplicates and len(actual) == len(expected)
             and actual.difference(expected).empty and expected.difference(actual).empty,
             f'Training labels differ from exact input-derived request: {release.game}/{release.play}')
    xy = labels.set_index(KEYS).reindex(expected)[['x', 'y']].to_numpy(dtype='float64')
    _require(np.isfinite(xy).all(), 'Nonfinite training labels')
    return xy.reshape(p.targets, p.horizon, 2)


def _collect(role, roster, raw_root, expected, hashes, emit):
    result = {}
    for week, group in roster.groupby('week', sort=True):
        raw = _read_week('input', week, group, raw_root, expected, hashes)
        labels = _read_week('output', week, group, raw_root, expected, hashes)
        label_groups = labels.groupby(PLAY_KEYS, sort=False).indices
        rows = 0
        for chunk in _chunks(_observed_plays(raw, group)):
            for release in role.releases(chunk):
                release.truth = _align_labels(release, labels.iloc[label_groups[release.game, release.play]])
                result[release.game, release.play] = release
                rows += release.inputs.targets * release.inputs.horizon
        _require(rows == len(labels), 'Unmatched weekly training rows')
        emit(dict(stage='proposals', week=int(week), plays=len(group), rows=rows))
    _require(len(result) == len(roster), 'Incomplete fitting proposals')
    return [result[key] for key in roster[PLAY_KEYS].itertuples(index=False, name=None)]


def _corridor_inputs(release):
    p, proposal = release.inputs, release.role
    n, h = p.targets, p.horizon
    attack = -1. if p.left else 1.
    lateral = np.sign(p.landing[1] - p.release[:n, 1])
    lateral[lateral == 0] = attack
    axes = np.column_stack([np.full(n, attack), lateral])
    clock = np.arange(1, h + 1)[None] * .1
    progress = np.minimum(clock / (h * .1), 1.)
    basis = np.stack([c * (1 - progress) ** (4 - k) * progress ** k
                      for k, c in enumerate([1, 4, 6, 4, 1])], -1) * clock[..., None]
    scene = serving.CorridorInputs(
        np.full(n, h), np.concatenate((p.release[:n, None], proposal), axis=1),
        np.broadcast_to(p.release[p.roles == 'Passer'], (n, 2)),
        np.broadcast_to(p.landing, (n, 2)), axes, np.zeros(n, dtype=int),
        p.roles[:n] == 'Targeted Receiver')
    return scene, np.broadcast_to(basis, (n, h, 5)).astype('float32')


def _corridor_data(releases):
    tracks = sum(r.inputs.targets for r in releases)
    max_h = max(r.inputs.horizon for r in releases)
    x = np.empty((tracks, 5, 29), dtype='float32')
    y = np.zeros((tracks, max_h, 2), dtype='float32')
    basis = np.zeros((tracks, max_h, 5), dtype='float32')
    mask = np.zeros((tracks, max_h), dtype=bool)
    start = 0
    for release in releases:
        n, h = release.inputs.targets, release.inputs.horizon
        scene, b = _corridor_inputs(release)
        x[start:start + n] = make_features(scene, moving=True)
        y[start:start + n, :h] = (release.truth - release.role) * scene.axes[:, None]
        basis[start:start + n, :h] = b
        mask[start:start + n, :h] = True
        start += n
    return tuple(torch.from_numpy(a) for a in (x, y, basis, mask))


def _initial(model):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()
                                  for v in model.state_dict().values())).hexdigest()


def _fit_corridor(releases, emit):
    x, y, basis, mask = _corridor_data(releases)
    config = RECIPE['moving']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'])
        model = Correction()
    initial = _initial(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    rng = np.random.default_rng(config['seed'])
    orders = hashlib.sha256()
    history = []
    started = time.monotonic()
    for epoch in range(1, config['passes'] + 1):
        order = rng.permutation(len(x))
        orders.update(order.astype('<i8').tobytes())
        coordinates, sse, updates = 0, 0., 0
        for start in range(0, len(order), config['batch_size']):
            ids = order[start:start + config['batch_size']]
            err = (model(x[ids], basis[ids]) - y[ids])[mask[ids]]
            loss = err.square().mean()
            _require(bool(torch.isfinite(loss)), 'Nonfinite corridor objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config['gradient_norm'], error_if_nonfinite=True)
            optimizer.step()
            coordinates += err.numel()
            sse += float(loss.detach()) * err.numel()
            updates += 1
        _require(coordinates == 2 * int(mask.sum()), 'Lost corridor training coordinates')
        row = dict(epoch=epoch, updates=updates, rows=coordinates // 2, objective=sse / coordinates)
        history.append(row)
        emit(dict(stage='moving', **row))
    return model.eval().requires_grad_(False), dict(
        epochs=history, updates=sum(row['updates'] for row in history),
        parameters=sum(p.numel() for p in model.parameters()), initial_sha256=initial,
        shuffle_sha256=orders.hexdigest(), seconds=time.monotonic() - started)


def _integrated_features(release, moving, norm):
    p = release.inputs
    mean = np.array([norm['target_mean'][k] for k in ('dx', 'dy')])
    std = np.array([norm['target_std'][k] for k in ('dx', 'dy')])
    normalized = ((moving - p.release[:p.targets, None]) * (-1 if p.left else 1) - mean) / std
    times = np.minimum([0, 7, 15, 31, 47, p.horizon - 1], p.horizon - 1)
    x = np.column_stack((release.context, normalized[:, times].reshape(p.targets, 12),
                         np.full(p.targets, p.horizon / 48))).astype('float32')
    _require(x.shape == (p.targets, 269) and np.isfinite(x).all(), 'Invalid integrated features')
    return x


def _energy_data(releases, moving_weights, norm):
    count = np.array([r.inputs.targets for r in releases])
    shape = (len(releases), int(count.max()))
    max_h = max(r.inputs.horizon for r in releases)
    x = torch.zeros(*shape, 269)
    y = torch.zeros(*shape, max_h, 2)
    length = torch.zeros(shape, dtype=torch.long)
    with torch.inference_mode():
        for index, release in enumerate(releases):
            p = release.inputs
            moving = serving.correct(p, release.role, moving_weights)
            x[index, :p.targets] = torch.from_numpy(_integrated_features(release, moving, norm))
            residual = (release.truth - moving) * (-1 if p.left else 1)
            y[index, :p.targets, :p.horizon] = torch.from_numpy(residual.astype('float32'))
            length[index, :p.targets] = p.horizon
    return x, y, length, count


def _fit_energy(releases, moving_weights, norm, emit):
    x, y, length, count = _energy_data(releases, moving_weights, norm)
    config = RECIPE['player_energy']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'])
        model = SceneHead()
    initial = _initial(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    rng = np.random.default_rng(config['seed'])
    orders = hashlib.sha256()
    history = []
    started = time.monotonic()
    for epoch in range(1, config['passes'] + 1):
        order = rng.permutation(len(count))
        orders.update(order.astype('<i8').tobytes())
        rows, loss_sum, updates = 0, 0., 0
        for start in range(0, len(order), config['batch_size']):
            ids = order[start:start + config['batch_size']]
            players = int(count[ids].max())
            atoms, logits, mask = model(x[ids, :players], length[ids, :players])
            target = y[ids, :players, :mask.shape[2]]
            loss = objective('player_energy', atoms, logits, target, mask)
            _require(bool(torch.isfinite(loss)), 'Nonfinite energy objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config['gradient_norm'], error_if_nonfinite=True)
            optimizer.step()
            n = int(mask.sum())
            rows += n
            loss_sum += float(loss.detach()) * n
            updates += 1
        _require(rows == int(length.sum()), 'Lost energy training rows')
        row = dict(epoch=epoch, updates=updates, rows=rows, objective=loss_sum / rows)
        history.append(row)
        emit(dict(stage='player_energy', **row))
    return model.eval().requires_grad_(False), dict(
        epochs=history, updates=sum(row['updates'] for row in history),
        parameters=sum(p.numel() for p in model.parameters()), initial_sha256=initial,
        shuffle_sha256=orders.hexdigest(), seconds=time.monotonic() - started)


@contextmanager
def _cpu_settings(threads):
    previous = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if threads is not None:
        _require(type(threads) is int and threads > 0, 'CPU threads must be a positive integer')
        torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        if threads is not None:
            torch.set_num_threads(previous)


def fit(role_path, outdir, fit_roster=None, held_roster=None, *, normalization=None,
        raw_root=ROOT / 'data/raw/train', raw_sha256=None, cache_view=None,
        progress=None, cpu_threads=4):
    """Fit both heads from scratch; never select against held outcomes.

    ``raw_sha256`` accepts filename/path hashes or a manifest with
    ``dataset_files`` records. ``cache_view`` may supply training/validation
    rosters, fitrows/heldrows, and manifest; cached features/labels are ignored.
    Checkpoints must declare their explicit fit_game_ids/held_game_ids and their
    own normalization. A final all-18-week fit has an empty held-game list.
    """
    cache_view = {} if cache_view is None else cache_view
    if fit_roster is None:
        fit_roster = cache_view.get('fitrows', cache_view.get('training'))
    if held_roster is None:
        held_roster = cache_view.get('heldrows', cache_view.get('validation'))
    if raw_sha256 is None:
        raw_sha256 = cache_view.get('manifest', cache_view.get('dataset_files'))
    roster = _roster(fit_roster)
    held = _roster(held_roster, allow_empty=True)
    fit_games = sorted(map(int, roster.game_id.unique()))
    held_games = sorted(map(int, held.game_id.unique()))
    _require(not set(fit_games).intersection(held_games), 'Head fitting/held games overlap')
    expected = _hashes(raw_sha256)
    role = _RolePredictor(role_path, normalization)
    _require(fit_games == role.fit_games, 'Head roster differs from role fitting games')
    if role.fit_cohort_sha256 is not None:
        _require(_cohort_digest(roster) == role.fit_cohort_sha256,
                 'Head play roster differs from role fitting cohort')
    _require(not set(held_games).difference(role.held_games), 'Head held games differ from role holdout')
    output = Path(outdir)
    output.mkdir(parents=True, exist_ok=True)
    for name in ('moving.pt', 'player_energy.pt', 'fit.json', 'fit.log'):
        _require(not (output / name).exists(), f'Refusing to overwrite head artifact: {output / name}')
    started = time.monotonic()
    hashes = {}
    sources = _sources()
    bindings = dict(schema=SCHEMA, recipe_sha256=_digest(RECIPE),
                    role_sha256=role.role_sha256, normalization_sha256=role.normalization_sha256,
                    fit_roster_sha256=_roster_digest(roster), source_sha256=sources)
    with (output / 'fit.log').open('x') as log:
        def emit(event):
            event = dict(event, elapsed_seconds=time.monotonic() - started)
            line = json.dumps(event, sort_keys=True, allow_nan=False)
            print(line, flush=True)
            log.write(line + '\n')
            log.flush()
            if progress is not None:
                progress(event)

        with _cpu_settings(cpu_threads):
            releases = _collect(role, roster, raw_root, expected, hashes, emit)
            moving, moving_fit = _fit_corridor(releases, emit)
            moving_path = output / 'moving.pt'
            torch.save(dict(state_dict=moving.state_dict(), inputs=29, arm='moving',
                            bindings=bindings), moving_path)
            moving_sha = sha256(moving_path)
            # The energy fit consumes the newly saved/reloaded moving state.
            moving_state = _load(moving_path, moving_sha)['state_dict']
            energy, energy_fit = _fit_energy(releases, moving_state, role.norm, emit)
            energy_path = output / 'player_energy.pt'
            torch.save(dict(state_dict=energy.state_dict(), arm='player_energy',
                            corridor_sha256=moving_sha, bindings=bindings), energy_path)
            training = dict(plays=len(roster), games=len(fit_games),
                            tracks=sum(r.inputs.targets for r in releases),
                            rows=sum(r.inputs.targets * r.inputs.horizon for r in releases),
                            weeks=sorted(map(int, roster.week.unique())))
        receipt = dict(**bindings, recipe=RECIPE, role_path=str(Path(role_path).resolve()),
                       smoke=role.smoke, fold=role.fold, seed=role.seed,
                       fit_game_ids=fit_games, held_game_ids=held_games,
                       held_roster_sha256=_roster_digest(held), training=training,
                       raw_sha256=hashes, cpu_threads=cpu_threads,
                       moving=dict(**moving_fit, checkpoint_sha256=moving_sha),
                       player_energy=dict(**energy_fit, checkpoint_sha256=sha256(energy_path)),
                       elapsed_seconds=time.monotonic() - started)
        receipt['receipt_sha256'] = _digest(receipt)
        with (output / 'fit.json').open('x') as stream:
            stream.write(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')
        emit(dict(stage='complete', **training, moving_sha256=moving_sha,
                  energy_sha256=receipt['player_energy']['checkpoint_sha256']))
    return receipt


@dataclass
class Forecast:
    coordinates: pd.DataFrame
    role: np.ndarray
    corridor: np.ndarray
    probabilities: np.ndarray
    offsets: np.ndarray

    @property
    def native(self):
        return self.corridor

    @property
    def moving(self):
        return self.corridor


class ForecastPredictor:
    """Load only the new, mutually bound role/moving/energy checkpoint trio."""

    def __init__(self, role_path, outdir, *, normalization=None, receipt_path=None,
                 expected_receipt_sha256=None):
        output = Path(outdir)
        path = output / 'fit.json' if receipt_path is None else Path(receipt_path)
        if expected_receipt_sha256 is not None:
            _require(sha256(path) == expected_receipt_sha256, 'Head receipt file checksum mismatch')
        self.receipt = json.loads(path.read_bytes())
        receipt = self.receipt
        body = {k: v for k, v in receipt.items() if k != 'receipt_sha256'}
        _require(_digest(body) == receipt.get('receipt_sha256'), 'Head receipt checksum mismatch')
        _require(receipt.get('schema') == SCHEMA and receipt.get('recipe') == RECIPE
                 and receipt.get('recipe_sha256') == _digest(RECIPE), 'Head recipe mismatch')
        _require(receipt['source_sha256'] == _sources(), 'Head source checksum mismatch')
        self.role_model = _RolePredictor(role_path, normalization, expected=receipt['role_sha256'])
        self.norm = self.role_model.norm
        _require(self.role_model.normalization_sha256 == receipt['normalization_sha256'],
                 'Head normalization binding mismatch')
        _require(self.role_model.fit_games == receipt['fit_game_ids'], 'Head fitting-game binding mismatch')
        moving = _load(output / 'moving.pt', receipt['moving']['checkpoint_sha256'])
        energy = _load(output / 'player_energy.pt', receipt['player_energy']['checkpoint_sha256'])
        bindings = {key: receipt[key] for key in ('schema', 'recipe_sha256', 'role_sha256',
                    'normalization_sha256', 'fit_roster_sha256', 'source_sha256')}
        _require(moving.get('bindings') == energy.get('bindings') == bindings
                 and moving.get('arm') == 'moving' and moving.get('inputs') == 29
                 and energy.get('arm') == 'player_energy'
                 and energy.get('corridor_sha256') == receipt['moving']['checkpoint_sha256'],
                 'Head checkpoint provenance mismatch')
        self.moving_weights = moving['state_dict']
        with torch.random.fork_rng(devices=[]):
            self.energy = SceneHead().cpu().eval().requires_grad_(False)
        self.energy.load_state_dict(energy['state_dict'], strict=True)

    @torch.inference_mode()
    def _forecast_release(self, release):
        p = release.inputs
        moving = serving.correct(p, release.role, self.moving_weights)
        x = torch.from_numpy(_integrated_features(release, moving, self.norm))[None]
        length = torch.full((1, p.targets), p.horizon, dtype=torch.long)
        atoms, logits, _ = self.energy(x, length)
        probabilities = logits[0].double().softmax(-1).numpy()
        offsets = ((-1 if p.left else 1) * atoms[0].numpy()).reshape(4, -1, 2).transpose(1, 0, 2)
        native = moving.reshape(-1, 2)
        point = native + np.einsum('k,rkd->rd', probabilities, offsets)
        _require(np.isfinite(point).all() and np.isfinite(offsets).all()
                 and np.isfinite(probabilities).all(), 'Nonfinite head forecast')
        return Forecast(pd.DataFrame(point[p.take], columns=['x', 'y']),
                        release.role.reshape(-1, 2)[p.take], native[p.take],
                        probabilities, offsets[p.take])

    def forecast(self, test, test_input):
        parsed = serving.parse_play(test, test_input)
        release, = self.role_model.releases([(None, None, None, parsed)])
        return self._forecast_release(release)

    def predict(self, test, test_input):
        return self.forecast(test, test_input).coordinates


def reflect_history(observations):
    """Mirror the sideline axis using raw NFL angles; retain request metadata."""
    result = observations.copy()
    for key in ('y', 'ball_land_y'):
        result[key] = serving.FIELD[1] - result[key]
    for key in ('dir', 'o'):
        result[key] = (180. - result[key]) % 360.
    return result


def forecast_roster(predictor, roster, *, raw_root=ROOT / 'data/raw/train',
                    raw_sha256=None, reflection=False, require_game_excluded=True,
                    progress=None):
    """Return keyed role/moving/energy means; read input CSVs only.

    With ``reflection=True``, also return ``{role,moving,energy}_reflected_x/y``
    after restoring raw field coordinates. Callers can choose reflection weights
    using their sealed selection protocol. Fitting-game replay requires the
    explicit ``require_game_excluded=False`` option.
    """
    roster = _roster(roster)
    if require_game_excluded:
        _require(not set(map(int, roster.game_id)).intersection(predictor.receipt['fit_game_ids']),
                 'Prediction roster overlaps head fitting games')
    expected = _hashes(raw_sha256)
    hashes = {}
    parts = []
    for week, group in roster.groupby('week', sort=True):
        raw = _read_week('input', week, group, raw_root, expected, hashes)
        reflected = reflect_history(raw) if reflection else None
        reflected_indices = None if reflected is None else reflected.groupby(PLAY_KEYS, sort=False).indices
        for chunk in _chunks(_observed_plays(raw, group)):
            releases = predictor.role_model.releases(chunk)
            mirrored = None
            if reflection:
                reflected_chunk = []
                for game, play, w, _parsed in chunk:
                    obs = reflected.iloc[reflected_indices[game, play]]
                    req = _request(game, play, obs)
                    reflected_chunk.append((game, play, w, serving.parse_play(req, obs)))
                mirrored = predictor.role_model.releases(reflected_chunk)
            for index, release in enumerate(releases):
                p = release.inputs
                point = predictor._forecast_release(release)
                part = pd.DataFrame(dict(game_id=release.game, play_id=release.play,
                    nfl_id=np.repeat(p.ids[:p.targets], p.horizon),
                    frame_id=np.tile(np.arange(1, p.horizon + 1), p.targets), week=release.week))
                for name, values in [('role', point.role), ('moving', point.corridor),
                                     ('energy', point.coordinates.to_numpy())]:
                    part[[name + '_x', name + '_y']] = values
                if mirrored is not None:
                    flipped = predictor._forecast_release(mirrored[index])
                    for name, values in [('role', flipped.role), ('moving', flipped.corridor),
                                         ('energy', flipped.coordinates.to_numpy())]:
                        restored = values.copy()
                        restored[:, 1] = serving.FIELD[1] - restored[:, 1]
                        part[[name + '_reflected_x', name + '_reflected_y']] = restored
                parts.append(part)
        if progress is not None:
            progress(dict(stage='forecast', week=int(week), plays=len(group)))
    table = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    _require(not table.duplicated(KEYS).any() and np.isfinite(table.to_numpy()).all(),
             'Invalid keyed roster forecasts')
    table.attrs['raw_sha256'] = hashes
    table.attrs['role_sha256'] = predictor.receipt['role_sha256']
    table.attrs['head_receipt_sha256'] = predictor.receipt['receipt_sha256']
    table.attrs['game_excluded'] = require_game_excluded
    return table


def forecast(role_path, outdir, roster, *, normalization=None, **kwargs):
    """Convenience entry point for batched, label-free roster forecasting."""
    return forecast_roster(ForecastPredictor(role_path, outdir, normalization=normalization),
                           roster, **kwargs)
