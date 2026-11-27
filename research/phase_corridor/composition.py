"""Release-only phase proposals and serial corridor inference in original yards."""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'runtime/phase_corridor'
FLIGHT = ROOT / 'research/flight_corridor'
PHASE = ROOT / 'research/phase_decoder'
ORIGIN = ROOT / 'research/origin_innovation'
sys.path[:0] = list(map(str, [FLIGHT, PHASE, ORIGIN, ROOT / 'src', ROOT / 'scripts']))
from features import KEY, TRACK, PLAY, EXTRACT, load_split, make_features, require, sha
from model import PhaseDecoder, champion_features
import extract as origin
from analyze_leading import paired_game_bootstrap

# Load the archived implementation separately and point its two checkpoint I/O
# globals at this experiment. Source and upstream checkpoint files stay immutable.
spec = spec_from_file_location('archived_corridor_trainer', FLIGHT / 'run.py')
corridor = module_from_spec(spec)
spec.loader.exec_module(corridor)
PROTOCOL = 'e438538052a6daab1d7c0ea1126dbe9178ebdecafada3658467991dda319c9d3'
corridor.OUT, corridor.PROTOCOL = OUT, PROTOCOL
PHASE_STATE = ROOT / 'runtime/phase_decoder/arrival.pt'
PHASE_CACHE = ROOT / 'runtime/phase_decoder/training.npz'
PHASE_STATE_SHA = '625b81eb63c862f82a160435bce6924d46a2c7a4eec0ca67879bf0b9774a8309'
PHASE_CACHE_SHA = 'beed22c52fbb1d7240dfc89028db95c4b35c8323aae71f4dd09ccf25267a1f79'


def load_upstream():
    ck = origin.load_checkpoint(origin.CHECKPOINT)
    champion = origin.ChampionModel().eval().requires_grad_(False)
    champion.load_state_dict(ck['state_dict'])
    require(sha(PHASE_STATE) == PHASE_STATE_SHA, 'Arrival-phase checkpoint changed')
    saved = torch.load(PHASE_STATE, map_location='cpu', weights_only=True)
    conditions = ck['conditions']
    require(saved['clock'] == 'arrival' and saved['champion_sha256'] == origin.CHECKPOINT_SHA
            and saved['features_sha256'] == PHASE_CACHE_SHA and
            saved['normalization_sha256'] == conditions['normalization']['contract_sha256'], 'Phase upstream mismatch')
    head = PhaseDecoder('arrival').eval().requires_grad_(False)
    head.load_state_dict(saved['state_dict'])
    return champion, head, origin.SourceEncoder(conditions['normalization']), conditions


@torch.inference_mode()
def predict_phase(plays, encoder, champion, head):
    """Predict using canonical histories, player metadata, landing and request horizon.

    Each play supplies history, info, ids, horizon and ball as in SourceEncoder.
    Return [requested track,48,2] normalized displacement in the input slot order.
    All players supply context. Dummy futures in SourceEncoder depend on observations.
    """
    inputs = encoder.inputs(plays)
    inputs['requested_player_mask'] = torch.arange(22)[None] < torch.tensor([len(p.ids) for p in plays])[:, None]
    inputs['forecast_horizon'] = torch.tensor([p.horizon for p in plays])
    f, base, length = champion_features(champion, inputs)
    correction, _ = head(f, length)
    return f, base, base + correction / torch.tensor(encoder.std, dtype=base.dtype)


def observe(roster, data, layout):
    """Map cached observations to releases using official request IDs and durations."""
    # load_split verified exactly these columns against weekly raw observations.
    tracks = layout.rows.drop_duplicates(TRACK).set_index(TRACK)
    ix = tracks.index
    plays, pieces = [], []
    for row in roster.itertuples(index=False):
        item = data[row.game_play_id]
        info = item['i_info_df']
        req = info.player_to_predict.to_numpy(dtype=bool)
        ids = info.loc[req, 'nfl_id'].to_numpy(dtype=np.int64)
        require(np.array_equal(req, np.arange(len(req)) < len(ids)), 'Expected requested source slots first')
        pieces.append(np.column_stack([np.full(len(ids), int(row.game_id)), np.full(len(ids), int(row.play_id)), ids]))
        plays.append(SimpleNamespace(history=item['i_data'], info=info, ids=ids, ball=item['ball_land_xy']))
    keys = pd.MultiIndex.from_arrays(np.concatenate(pieces).T, names=TRACK)
    order = ix.get_indexer(keys)
    require(len(order) == len(tracks) and np.array_equal(np.sort(order), np.arange(len(tracks))), 'Request keys differ')
    lengths = layout.horizons[order]
    start = 0
    for p in plays:
        n = len(p.ids)
        p.horizon = int(lengths[start])
        require(np.all(lengths[start:start+n] == p.horizon), 'Inconsistent play clock')
        start += n
    return plays, order


def physical(layout, packed, order, encoder):
    """Undo fixed target normalization at the observed release, including leftward plays."""
    slot = np.argsort(order)[layout.track]
    disp = packed[slot, layout.step - 1].astype(np.float64) * encoder.std + encoder.mean
    sign = np.where(layout.rows.play_direction.eq('left'), -1., 1.)
    return layout.rows[['release_x','release_y']].to_numpy() + sign[:, None] * disp


def rebase(layout, xy):
    """Use the same new proposal in the residual target, final addition and all geometry."""
    require(xy.shape == (len(layout.rows), 2) and np.isfinite(xy).all(), 'Invalid phase proposal')
    rows = layout.rows.copy()
    rows[['pred_x', 'pred_y']] = xy
    path = np.zeros_like(layout.path)
    path[:, 0] = layout.path[:, 0]
    path[layout.track, layout.step] = xy
    return replace(layout, rows=rows, path=path)


def serving_forecast(plays, order, layout, encoder, champion, head, arm='moving'):
    """Serve one or more complete plays with release-only layout, independent of label tables.

    `order` maps requested source slots to layout tracks. `layout.path[:,0]`
    contains observed releases. Every future entry and both pred columns are replaced.
    The same reloaded phase paths and frozen corridor weights are used in evaluation.
    """
    parts = [predict_phase(plays[i:i+64], encoder, champion, head)[2].numpy()
             for i in range(0, len(plays), 64)]
    phase = physical(layout, np.concatenate(parts), order, encoder)
    based = rebase(layout, phase)
    corrected, timing = corridor.predict(based, arm)
    return phase, corrected, timing


@torch.inference_mode()
def cached_train(plays, layout, order, champion, head, encoder):
    require(sha(PHASE_CACHE) == PHASE_CACHE_SHA, 'Phase cache changed')
    with np.load(PHASE_CACHE, allow_pickle=False) as inp:
        f, lengths, indices = (torch.from_numpy(inp[k]) for k in ('features', 'length', 'plays'))
    require(np.array_equal(indices, np.repeat(np.arange(len(plays)), [len(p.ids) for p in plays]))
            and np.array_equal(lengths, layout.horizons[order]), 'Phase cache release order/length differs')
    # Check live observation-only features at the beginning and end of the ordered cache.
    boundaries = np.r_[0, np.cumsum([len(p.ids) for p in plays])]
    sample_error = 0.
    for i in (0, ((len(plays)-1)//64)*64):
        end = min(i+64, len(plays))
        fresh = predict_phase(plays[i:end], encoder, champion, head)[0]
        sample_error = max(sample_error, float((f[boundaries[i]:boundaries[end]] - fresh).abs().max()))
    require(sample_error < 1e-4, f'Live/cache phase features differ: {sample_error}')
    bases, proposals, anchor_error = [], [], 0.
    for i in range(0, len(f), 512):
        x, h = f[i:i+512], lengths[i:i+512]
        latent = champion.pred_sequence_layer(x[:, :256, None]).reshape(-1, 32, 48)
        base = champion.head.head_mu(champion.head.model(latent)).transpose(1, 2).contiguous()
        anchors = torch.cat([base[:, [0,7,15,31,47]].flatten(1), base[torch.arange(len(h)),h-1], h[:,None]/48], 1)
        anchor_error = max(anchor_error, float((anchors-x[:,256:]).abs().max()))
        delta, _ = head(x,h)
        proposals.append((base+delta/torch.tensor(encoder.std, dtype=base.dtype)).numpy())
        bases.append(base.numpy())
    require(anchor_error < 1e-4, f'Phase readout landmarks differ: {anchor_error}')
    original = physical(layout, np.concatenate(bases), order, encoder)
    err = np.max(abs(original-layout.rows[['pred_x','pred_y']].to_numpy()))
    require(err <= 2e-4, f'Champion training replay mismatch: {err}')
    return physical(layout, np.concatenate(proposals), order, encoder), {
        'training_max_abs_direct_champion_yards':float(err),'training_max_abs_cached_landmarks':anchor_error,
        'live_vs_cached_features_max_abs':sample_error,'live_feature_check_plays':128,
        'npz_members_used':['features','length','plays']}


def serving_layout(plays):
    """Prepare a corridor grid directly from release records for new plays.

    Input records additionally carry game_id, play_id, direction, original-field
    release_xy per requested slot, original qb_xy and landing_xy. No labeled or
    precomputed prediction table is required at serving time.
    """
    from features import Split
    chunks = []
    for play in plays:
        h, ids = play.horizon, play.ids
        require(len(ids) > 0 and 1 <= h <= 48 and play.direction in ('left','right'), 'Invalid release or request')
        roles = play.info.loc[play.info.player_to_predict, 'player_role'].to_numpy()
        chunks.append(pd.DataFrame(dict(game_id=play.game_id, play_id=play.play_id, nfl_id=ids,
            horizon=h, release_x=play.release_xy[:,0], release_y=play.release_xy[:,1],
            play_direction=play.direction, player_role=roles, qb_x=play.qb_xy[0], qb_y=play.qb_xy[1],
            landing_x=play.landing_xy[0], landing_y=play.landing_xy[1])))
    original = pd.concat(chunks, ignore_index=True)
    tracks = original.sort_values(TRACK).reset_index(drop=True)
    require(not tracks.duplicated(TRACK).any(), 'Duplicate release request')
    order = pd.MultiIndex.from_frame(tracks[TRACK]).get_indexer(pd.MultiIndex.from_frame(original[TRACK]))
    h = tracks.horizon.to_numpy(dtype=int)
    t = np.arange(1,h.max()+1)[None,:]
    mask = t <= h[:,None]
    track, j = np.nonzero(mask)
    rows = tracks.iloc[track].reset_index(drop=True)
    rows['frame_id'] = j+1
    rows[['pred_x','pred_y']] = np.nan
    release = tracks[['release_x','release_y']].to_numpy(); path = np.zeros((len(h),h.max()+1,2))
    path[:,0] = release
    landing = tracks[['landing_x','landing_y']].to_numpy()
    attack = np.where(tracks.play_direction.eq('right'),1.,-1.)
    lateral = np.sign(landing[:,1]-release[:,1]); lateral[lateral==0] = attack[lateral==0]
    tau = t * .1; u = np.minimum(tau/(h[:,None]*.1), 1.)
    basis = np.stack([c*(1-u)**(4-i)*u**i for i,c in enumerate([1,4,6,4,1])],axis=-1)*tau[...,None]
    return Split(rows, track, j+1, h, tracks.groupby(PLAY,sort=False).ngroup().to_numpy(),
                 tracks.player_role.eq('Targeted Receiver').to_numpy(), path, tracks[['qb_x','qb_y']].to_numpy(),
                 landing, np.column_stack([attack,lateral]), basis.astype('float32'), mask), order


def predict_plays(plays, champion, phase_head, encoder, arm='moving'):
    require(arm in ('moving','static'), 'Expected moving or static correction')
    layout, order = serving_layout(plays)
    phase, xy, timing = serving_forecast(plays, order, layout, encoder, champion, phase_head, arm)
    result = layout.rows[KEY].copy()
    result[['phase_x','phase_y']] = phase
    result[['pred_x','pred_y']] = xy
    return result, timing
