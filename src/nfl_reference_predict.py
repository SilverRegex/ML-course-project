"""Label-free serving for checksum-pinned, source-faithful champion checkpoints.

The allowlist matches scripts/train_champion_reference.py. Only its selected
definitions and literal configuration are loaded from the archived notebook.
Original TrainDataset/Model numerics, including broadcast static padding and
float64 displacement rescaling, are preserved. Raw angles are converted from
NFL headings to mathematical angles before canonicalizing leftward plays.
"""

import ast
import copy
import hashlib
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from nfl_neural_predict import _positive_integers, _require_columns


SOURCE = (Path(__file__).resolve().parents[1]
          / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py')
SOURCE_SHA256 = '6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2'
CONSTANTS = (
    'FIELD_WIDTH', 'FIELD_HEIGHT', 'MAX_PLAYER_NUM', 'MAX_IN_PLAYER_NUM',
    'MAX_OUT_PLAYER_NUM', 'player_roles', 'src_feat_names',
    'feature_mean', 'feature_std', 'target_mean', 'target_std',
)
DEFINITIONS = (
    'fix_seed', 'calc_score', 'unify_play_direction_input',
    'unify_play_direction_output', 'read_csvs', 'make_data_dict', 'TrainDataset',
    'seed_worker', 'Block', 'ResBlock', 'SequenceStem',
    'MyTransformerEncoderLayer', 'MyTransformerEncoder', 'Head', 'Model',
    'DictDotNotation',
)
PLAY_KEY = ['game_id', 'play_id']
PLAYER_KEY = PLAY_KEY + ['nfl_id']
KEYS = PLAYER_KEY + ['frame_id']
PHYSICAL_COLUMNS = ['x', 'y', 's', 'a', 'dir', 'o', 'ball_land_x', 'ball_land_y']
METADATA = ['player_role', 'player_to_predict', 'num_frames_output', 'play_direction']
HISTORY_COLUMNS = KEYS + PHYSICAL_COLUMNS + METADATA
MODEL_INPUTS = ('dynamic_feat', 'static_feat', 'num_player_input')


def _load_reference(source_path):
    """Compile the runner's exact allowlist after verifying immutable source bytes."""
    source_path = Path(source_path)
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'Archived source checksum mismatch: {source_path}')
    tree = ast.parse(source, filename=str(source_path))
    namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, np=np,
                     pd=pd, os=os, random=random, copy=copy,
                     tqdm=lambda iterable, *args, **kwargs: iterable)
    constants, definitions, config_nodes, feature_nodes = {}, [], [], []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) != 1:
                continue
            target = targets[0]
            if isinstance(target, ast.Name) and target.id in CONSTANTS:
                if target.id in constants:
                    raise ValueError(f'Duplicate source constant {target.id}')
                constants[target.id] = ast.literal_eval(node.value)
            elif isinstance(target, ast.Name) and target.id == 'CFG':
                config_nodes.append(node.value)
            elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                  and target.value.id == 'CFG' and target.attr == 'ext_feat_names'):
                feature_nodes.append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFINITIONS:
            definitions.append(node)
    if set(constants) != set(CONSTANTS) or tuple(node.name for node in definitions) != DEFINITIONS:
        raise ValueError('Archived source allowlist is incomplete, duplicated, or reordered')
    if len(config_nodes) != 1 or len(feature_nodes) != 1:
        raise ValueError('Expected exactly one active configuration and feature selection')
    namespace.update(constants)
    namespace['player_role_to_idx'] = {role: i for i, role in enumerate(constants['player_roles'])}
    namespace['src_feat_idx'] = {name: i for i, name in enumerate(constants['src_feat_names'])}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), 'exec'), namespace)

    def literal_config(node):
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id != 'DictDotNotation'
                    or node.args or any(keyword.arg is None for keyword in node.keywords)):
                raise ValueError('Only literal DictDotNotation keyword configuration is allowed')
            return namespace['DictDotNotation'](**{
                keyword.arg: literal_config(keyword.value) for keyword in node.keywords
            })
        return ast.literal_eval(node)

    cfg = literal_config(config_nodes[0])
    cfg.ext_feat_names = ast.literal_eval(feature_nodes[0])
    return namespace, cfg


def _key_table(rows, name):
    """Normalize numeric/decimal-string IDs to the source CSV string convention."""
    _require_columns(rows, KEYS, name)
    result = rows[KEYS].copy().reset_index(drop=True)
    for column in KEYS:
        numeric = pd.to_numeric(result[column], errors='coerce')
        integers = _positive_integers(numeric, f'{name} {column}')
        result[column] = integers.astype(str) if column in PLAYER_KEY else integers
    if result.duplicated(KEYS).any():
        raise ValueError(f'{name} must have non-null, unique player-frame keys')
    return result


def _checkpoint_config(configuration, reference, source_cfg):
    if not isinstance(configuration, dict) or not set(source_cfg) <= set(configuration):
        raise ValueError('Checkpoint source_configuration is missing source configuration fields')

    def convert(value):
        if isinstance(value, dict):
            return reference['DictDotNotation'](**{key: convert(item) for key, item in value.items()})
        return value

    cfg = convert(configuration)
    if (cfg.input_sequence_size != 20 or cfg.output_sequence_size != 48
            or cfg.target_names != ['dx', 'dy']):
        raise ValueError('Checkpoint must use the source 20-input/48-output displacement configuration')
    if (not isinstance(cfg.model_param, dict)
            or not set(source_cfg.model_param) <= set(cfg.model_param)
            or cfg.model_param.static_feature_dim != 12 or cfg.model_param.aux_target_dim != 4):
        raise ValueError('Checkpoint source model parameters are incomplete or incompatible')
    supported = {'x', 'y', 'ori_sin', 'ori_cos', 'dir_sin_s', 'dir_cos_s',
                 'ball_land_x_dx', 'ball_land_y_dy', 'receiver_dx', 'receiver_dy', 'rot_x', 'rot_y'}
    if (not isinstance(cfg.ext_feat_names, list) or not cfg.ext_feat_names
            or len(set(cfg.ext_feat_names)) != len(cfg.ext_feat_names)
            or not set(cfg.ext_feat_names) <= supported):
        raise ValueError('Checkpoint has unsupported dynamic feature names')
    return cfg


class ReferencePredictor:
    """Load a train_champion_reference.py checkpoint and predict raw requests.

    predict(requests, history, batch_size=32) returns only x/y in request row
    order. All requested players must be flagged player_to_predict; requests
    may select subsets of their future frames. Request/history play sets must
    match. The original dataset receives complete stationary dummy futures,
    never actual future labels. Original model.inference sees only its inputs.
    """

    def __init__(self, checkpoint_path, source_path=SOURCE, device='cpu'):
        self.reference, source_cfg = _load_reference(source_path)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('conditions'), dict):
            raise ValueError('Expected a source-faithful checkpoint with plain conditions')
        conditions = checkpoint['conditions']
        if conditions.get('source_sha256') != SOURCE_SHA256 or conditions.get('source_version') != 13:
            raise ValueError('Checkpoint source version or checksum mismatch')
        self.cfg = _checkpoint_config(conditions.get('source_configuration'), self.reference, source_cfg)
        if not isinstance(checkpoint.get('state_dict'), dict):
            raise ValueError('Checkpoint must contain a state_dict')
        self.device = torch.device(device)
        self.model = self.reference['Model'](
            input_dim=len(self.cfg.ext_feat_names), output_sequence_size=self.cfg.output_sequence_size,
            loss_fn=None, model_param=self.cfg.model_param,
        )
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.model.to(self.device).eval()

    def _build_data(self, history):
        _require_columns(history, HISTORY_COLUMNS, 'history')
        if history.empty:
            raise ValueError('history must contain every requested play')
        canonical = history[HISTORY_COLUMNS].copy().reset_index(drop=True)
        canonical[KEYS] = _key_table(history, 'history')
        try:
            canonical[PHYSICAL_COLUMNS] = canonical[PHYSICAL_COLUMNS].astype(np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError('History physical coordinates and angles must be finite numbers') from error
        if not np.isfinite(canonical[PHYSICAL_COLUMNS]).all().all():
            raise ValueError('History physical coordinates and angles must be finite numbers')
        if not canonical.player_to_predict.isin([True, False]).all():
            raise ValueError('player_to_predict must contain Boolean prediction flags')
        canonical['player_to_predict'] = canonical.player_to_predict.astype(bool)
        horizons = _positive_integers(canonical.num_frames_output, 'Prediction horizons')
        if (horizons > 48).any():
            raise ValueError('Prediction horizon exceeds the supported 48 frames')
        if not canonical.player_role.isin(self.reference['player_roles']).all():
            raise ValueError('Unknown or missing player role')
        if not canonical.play_direction.isin(['left', 'right']).all():
            raise ValueError('play_direction must be left or right')
        canonical[['dir', 'o']] = (90.0 - canonical[['dir', 'o']]) % 360.0
        canonical = self.reference['unify_play_direction_input'](canonical)
        canonical['game_play_id'] = canonical.game_id + '_' + canonical.play_id

        data, play_rows = {}, []
        for key, group in canonical.groupby(PLAY_KEY, sort=True):
            if group.groupby('nfl_id')[METADATA].nunique(dropna=False).gt(1).any().any():
                raise ValueError(f'Changing player metadata in play {key}')
            info = group.sort_values(['nfl_id', 'frame_id']).drop_duplicates('nfl_id', keep='last')
            if info.play_direction.nunique() != 1 or info.num_frames_output.nunique() != 1:
                raise ValueError(f'Inconsistent play direction or horizon in play {key}')
            if (info.player_role.eq('Passer').sum() != 1
                    or info.player_role.eq('Targeted Receiver').sum() != 1):
                raise ValueError(f'Each play needs exactly one passer and one receiver: {key}')
            info = info.sort_values(['player_to_predict', 'nfl_id'], ascending=[False, True])
            ids = info.nfl_id.to_numpy()
            frames = np.sort(group.frame_id.unique())
            if not 1 <= len(ids) <= 22 or len(frames) < 2:
                raise ValueError(f'Unsupported player count or history length in play {key}')
            if not np.equal(np.diff(frames), 1).all():
                raise ValueError(f'Gapped historical clock in play {key}')
            index = pd.MultiIndex.from_product([ids, frames], names=['nfl_id', 'frame_id'])
            aligned = group.set_index(['nfl_id', 'frame_id']).reindex(index)
            if aligned.x.isna().any():
                raise ValueError(f'Incomplete player histories in play {key}')
            targets = int(info.player_to_predict.sum())
            if targets == 0:
                raise ValueError(f'No prediction players in play {key}')
            horizon = int(info.num_frames_output.iloc[0])
            ball = group[['ball_land_x', 'ball_land_y']].drop_duplicates().to_numpy()
            if len(ball) != 1:
                raise ValueError(f'Inconsistent landing point in play {key}')
            i_data = aligned[self.reference['src_feat_names']].to_numpy(np.float32)
            i_data = i_data.reshape(len(ids), len(frames), 6)
            if not np.isfinite(i_data).all() or not np.isfinite(ball.astype(np.float32)).all():
                raise ValueError(f'History overflows source float32 inputs in play {key}')
            dummy = np.repeat(i_data[:targets, -1:, :2], horizon, axis=1)
            last = info[['x', 'y']].to_numpy()[:targets]
            play_id = str(group.game_play_id.iloc[0])
            o_df = pd.DataFrame({
                'game_id': key[0], 'play_id': key[1], 'game_play_id': play_id,
                'nfl_id': np.repeat(ids[:targets], horizon),
                'frame_id': np.tile(np.arange(1, horizon + 1), targets),
                'x': dummy[..., 0].reshape(-1), 'y': dummy[..., 1].reshape(-1),
                'x_last': np.repeat(last[:, 0], horizon), 'y_last': np.repeat(last[:, 1], horizon),
                'play_direction': info.play_direction.iloc[0],
            })
            role_list = info.player_role.to_numpy()
            data[play_id] = {
                'i_data': i_data, 'o_data': dummy, 'o_df': o_df,
                'i_info_df': info[['nfl_id', 'player_role', 'player_to_predict']].reset_index(drop=True),
                'passer_xy': i_data[np.flatnonzero(role_list == 'Passer')[0], :, :2].copy(),
                'receiver_xy': i_data[np.flatnonzero(role_list == 'Targeted Receiver')[0], :, :2].copy(),
                'ball_land_xy': ball[0].astype(np.float32),
            }
            play_rows.append({'game_play_id': play_id})
        return pd.DataFrame(play_rows), data

    def predict(self, requests, history, batch_size=32):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        ordered = _key_table(requests, 'requests')
        ordered['_request_order'] = np.arange(len(ordered))
        if ordered.empty:
            return pd.DataFrame({name: pd.Series(dtype=np.float64) for name in ['x', 'y']})
        play_rows, data = self._build_data(history)
        request_plays = set(ordered[PLAY_KEY].itertuples(index=False, name=None))
        history_plays = set(history_keys for item in data.values()
                            for history_keys in item['o_df'][PLAY_KEY].iloc[:1].itertuples(index=False, name=None))
        if request_plays != history_plays:
            raise ValueError('Request and history play keys must match; orphan plays are forbidden')
        expected = pd.concat([item['o_df'][KEYS] for item in data.values()], ignore_index=True)
        checked = ordered.merge(expected, on=KEYS, how='left', validate='one_to_one', indicator=True)
        if checked['_merge'].ne('both').any():
            raise ValueError('Every request must identify a prediction player and frame within its horizon')
        dataset = self.reference['TrainDataset'](play_rows, data, self.cfg, is_train=False)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        predictions, offset = [], 0
        field = np.array([self.reference['FIELD_WIDTH'], self.reference['FIELD_HEIGHT']])
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                for batch in loader:
                    inputs = {name: batch[name].to(self.device) for name in MODEL_INPUTS}
                    mean = self.model.inference(inputs)
                    shape = (len(batch['num_player_input']), 2, 22, self.cfg.output_sequence_size)
                    if (not isinstance(mean, torch.Tensor) or tuple(mean.shape) != shape
                            or not mean.is_floating_point() or not torch.isfinite(mean).all()):
                        raise ValueError(f'Model inference must return finite floating-point mean with shape {shape}')
                    for prediction in mean.float().cpu().numpy():
                        item = data[play_rows.game_play_id.iloc[offset]]
                        targets, horizon = item['o_data'].shape[:2]
                        normalized = prediction[:, :targets, :horizon].transpose(1, 2, 0).reshape(-1, 2)
                        rows = item['o_df']
                        xy = dataset.target_rescaling(normalized) + rows[['x_last', 'y_last']].to_numpy()
                        if rows.play_direction.iloc[0] == 'left':
                            xy = field - xy
                        frame = rows[KEYS].copy()
                        frame[['x', 'y']] = xy
                        predictions.append(frame)
                        offset += 1
        finally:
            self.model.train(was_training)
        result = ordered.merge(pd.concat(predictions, ignore_index=True), on=KEYS,
                               how='left', validate='one_to_one', indicator=True)
        if result['_merge'].ne('both').any() or not np.isfinite(result[['x', 'y']]).all().all():
            raise ValueError('Every request must have exactly one finite coordinate prediction')
        return result.sort_values('_request_order')[['x', 'y']].reset_index(drop=True)
