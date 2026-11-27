"""CPU checks for the retrospective four-frame origin of the frozen champion."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research/origin_innovation'))
import extract as ex


@pytest.fixture(scope='module')
def encoder():
    return ex.SourceEncoder(json.loads((ROOT / 'research/discovery_20261127_normalization.json').read_bytes()))


@pytest.fixture(scope='module')
def real():
    ck = ex.load_checkpoint(ex.CHECKPOINT)
    cache, _ = ex.load_inputs(ex.CACHE, ck['conditions'], ex.norm)
    roster = cache['validation'].query('week == 17')
    # Exercise both raw direction transformations and full 20-frame earlier windows.
    candidate = roster.head(60)
    input_rows = pd.read_csv(ex.RAW / 'input_2023_w17.csv', usecols=ex.KEYS + [
        'x', 'y', 'num_frames_output', 'player_to_predict', 'player_role', 'play_direction'])
    play_rows = []
    for direction in ['right', 'left']:
        choices = input_rows[input_rows.play_direction.eq(direction)]
        ids = set(zip(choices.game_id, choices.play_id))
        for i, row in candidate.iterrows():
            item = cache['data'][row.game_play_id]
            if ((int(row.game_id), int(row.play_id)) in ids and item['i_data'].shape[1] >= 26
                    and item['o_data'].shape[1] <= 44):
                play_rows.append(i)
                break
    assert len(play_rows) == 2
    roster = candidate.loc[play_rows]
    data = {k: cache['data'][k] for k in roster.game_play_id}
    del cache
    return roster, data, input_rows


def safe_plays(real):
    roster, items, raw = real
    return ex.make_plays(raw, roster, {k: ex.observation_fields(v) for k, v in items.items()}, 17)


@pytest.mark.parametrize('shift', [0, 4])
def test_source_parity_including_horizon_shift_heading_and_padding(shift, real, encoder):
    roster, data, _ = real
    plays = safe_plays(real)
    config = encoder.config.copy()
    config = encoder.reference['DictDotNotation'](**config)
    config.angle_uni_rate = config.angle_std_rate = config.flipud_rate = config.x_bias_std = config.y_bias_std = 0.
    source = encoder.reference['TrainDataset'](roster, data, config, is_train=bool(shift))
    # The actual notebook sampler prepends observed positions and returns the shift.
    # Deterministically select its four-frame augmentation, with all other transforms off.
    if shift:
        def force_four(history, future):
            return history[:, :-4], np.concatenate((history[:len(future), -4:, :2], future), axis=1), 4
        source.__frame_shift__ = force_four
        indices, inputs = ex.earlier_inputs(plays, encoder)
        assert indices == [0, 1]
    else:
        inputs = encoder.inputs(plays)
    assert set(inputs) == {'dynamic', 'static', 'player_mask'}
    for i, play in enumerate(plays):
        expected = source[i]
        torch.testing.assert_close(inputs['dynamic'][i], expected['dynamic_feat'].permute(1, 2, 0), rtol=0, atol=0)
        torch.testing.assert_close(inputs['static'][i], expected['static_feat'], rtol=0, atol=0)
        assert torch.equal(inputs['player_mask'][i], torch.arange(22) < len(play.info))
        assert (inputs['static'][i, :, 5] == (shift - 3) / 3).all()
        assert not inputs['dynamic'][i, 0, 0].eq(0).all()  # 20 real earlier frames, not 16 plus padding


def test_earlier_inputs_only_read_pre_origin_tracking(real, encoder):
    play = safe_plays(real)[0]
    history = play.history.copy()
    history[:, -4:] = np.nan
    sanitized = replace(play, history=history, prefix_xy=np.full_like(play.prefix_xy, np.nan))
    reference = ex.earlier_inputs([play], encoder)[1]
    after = ex.earlier_inputs([sanitized], encoder)[1]
    assert all(torch.equal(reference[k], after[k]) for k in reference)
    # The oldest four earlier frames *do* affect the model inputs.
    history[:, -24:-20, 0] += 3.
    changed = ex.earlier_inputs([replace(sanitized, history=history)], encoder)[1]
    assert not torch.equal(reference['dynamic'], changed['dynamic'])


class ExactForward(torch.nn.Module):
    def forward(self, inputs):
        assert torch.is_inference_mode_enabled() and not self.training
        assert set(inputs) == {'dynamic', 'static', 'player_mask'}
        # Distinct rates per axis, player and origin, with curvature to expose frame offsets.
        rate = inputs['static'][:, :, None, 10:12] + inputs['dynamic'][:, :, -1:, :2]
        steps = torch.arange(1, 49, dtype=rate.dtype)[None, None, :, None]
        return {'mean': rate * steps.square()}


def test_future_label_poison_and_independent_raw_request_parity(real, encoder):
    roster, data, raw = real
    class Guard(dict):
        def __getitem__(self, key):
            assert key in {'i_data', 'i_info_df', 'ball_land_xy'}, f'Forbidden future access {key}'
            return super().__getitem__(key)
    original = safe_plays(real)
    poisoned = {}
    for key, item in data.items():
        modified = dict(item, o_data=np.full((1, 1, 2), np.nan), o_df='NO LABEL TABLE',
                        target_mask='POISON', target='POISON', auxiliary_target='POISON')
        poisoned[key] = ex.observation_fields(Guard(modified))
    adapted = ex.make_plays(raw, roster, poisoned, 17)
    model = ExactForward().eval()
    expected = pd.concat(ex.forecast_batch(model, original, encoder)).sort_values(ex.KEYS).reset_index(drop=True)
    actual = pd.concat(ex.forecast_batch(model, adapted, encoder)).sort_values(ex.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    assert not {'x', 'y', 'target', 'target_mask'} & set(actual)
    truth = pd.read_csv(ex.RAW / 'output_2023_w17.csv').merge(roster[['game_id', 'play_id']].astype('int64'),
                                                             on=ex.KEYS[:2], validate='many_to_one')
    truth = truth.sort_values(ex.KEYS).reset_index(drop=True).assign(week=17)
    ex.check_keys(actual, truth)
    for changed in (truth.iloc[1:], pd.concat([truth, truth.iloc[-1:]]), truth.assign(nfl_id=truth.nfl_id + 1),
                    truth.assign(week=18)):
        with pytest.raises(ValueError, match='keys or weeks'):
            ex.check_keys(actual, changed)


@pytest.mark.parametrize('length,horizon,eligible', [(8, 44, False), (9, 44, True), (9, 45, False), (2, 1, False)])
def test_exact_eligibility_and_fallback(real, encoder, length, horizon, eligible):
    play = safe_plays(real)[0]
    play = replace(play, history=play.history[:, -length:], horizon=horizon, prefix_xy=play.prefix_xy[:, -length:])
    assert play.eligible == eligible
    idx, batch = ex.earlier_inputs([play], encoder)
    if eligible:
        assert idx == [0] and batch['dynamic'][0, :, :15].eq(0).all()
        assert batch['dynamic'][0, 0, -5].ne(0).any()
    else:
        assert idx == [] and batch is None
        f, = ex.forecast_batch(ExactForward().eval(), [play], encoder)
        np.testing.assert_array_equal(f[['earlier_x', 'earlier_y']], f[['pred_x', 'pred_y']])
        assert f.filter(regex='^innov_').eq(0).all().all()


def test_anchoring_and_prefix_sign_for_both_directions(real, encoder):
    for play in safe_plays(real):
        steps = np.arange(1, 49, dtype=np.float32)
        direct = np.zeros((22, 48, 2), dtype=np.float32)
        earlier = direct.copy()
        earlier[:, :, 0] = steps**2
        earlier[:, :, 1] = -steps
        table = ex.forecast_rows(play, direct, earlier, encoder)
        s = 1. if play.direction == 'right' else -1.
        for i, player in enumerate(play.ids):
            rows = table.loc[table.nfl_id.eq(player)]
            observed = play.prefix_xy[i]
            def raw_at(step):
                return observed[0] + s * (np.array([step ** 2, -step]) * encoder.std + encoder.mean)
            for k in range(1, 5):
                truth = observed[k] - raw_at(k)
                np.testing.assert_allclose(rows[[f'innov_{k}_x', f'innov_{k}_y']],
                                           np.broadcast_to(truth, (play.horizon, 2)), rtol=0, atol=1e-12)
            expected = [observed[4] + raw_at(4 + t) - raw_at(4) for t in rows.frame_id]
            np.testing.assert_allclose(rows[['earlier_x', 'earlier_y']], expected, rtol=1e-14, atol=1e-12)
