"""Count exactly what the public gateway exposes. Reads no target coordinates."""
import hashlib
import io
import json
import numpy as np
import pandas as pd

from coverage import HERE, ROOT, KEY, PLAY, ROLES, checked, digest, write_json

GATEWAY='data/raw/kaggle_evaluation/nfl_gateway.py'
CHAMPION='research/public_solutions/code/nfl2026-1st-place-inference/source.py'
PINS={GATEWAY:'29335f26a9f4e8486c99c60072d824f11e4cf581591f588e6ecaf8cd15aa91bb',
      'data/raw/test.csv':'6f45e50eb79442561cdb2cc6ba2d05b05f7967fad3964a98916c9a8ffecd44b2',
      'data/raw/test_input.csv':'f894c3380da3caba2f0dbc0618ccf8e2a256e4e0fec56760fab050b03d964fd7',
      CHAMPION:'5774f61d2d553a382abefdb71579e031c78c40c74f135d88aa6b6c155095147a'}


def audit():
    manifest=json.loads((ROOT/'data/source_manifest.json').read_bytes())
    blobs={x['path']:x['sha'] for x in manifest['files']}
    payloads={}
    for path,expected in PINS.items():
        data=checked(ROOT/path,expected); payloads[path]=data
        if path.startswith('data/raw/'):
            blob=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            if blobs[path.replace('data/raw/','data/')]!=blob:raise ValueError(f'Archive provenance differs for {path}')
    raw=pd.read_csv(io.BytesIO(payloads['data/raw/test_input.csv']))
    requests=pd.read_csv(io.BytesIO(payloads['data/raw/test.csv']))
    if (set(raw.player_role)!=ROLES or not raw.player_side.isin(['Offense','Defense']).all()
            or raw.duplicated(KEY+['frame_id']).any() or not raw.nfl_id.gt(0).all() or requests.duplicated(KEY+['frame_id']).any()):
        raise ValueError('Unexpected tracking entity, roster or key')
    play=raw.groupby(PLAY);history=raw.groupby(KEY)
    for col in ['ball_land_x','ball_land_y','num_frames_output']:
        if not play[col].nunique(dropna=False).eq(1).all() or raw[col].isna().any():raise ValueError(f'Unexpected play-level {col}')
    ends=history.frame_id.agg(['size','min','max']);nframes=play.frame_id.max()
    if not (ends['min'].eq(1)&ends['size'].eq(ends['max'])).all() or not ends['max'].groupby(level=PLAY).nunique().eq(1).all():raise ValueError('Incomplete player clock')
    req=requests.groupby(KEY).frame_id.agg(['size','min','max']).sort_index()
    expected=raw[raw.player_to_predict].groupby(KEY).num_frames_output.last().sort_index()
    if (not req.index.equals(expected.index) or not req['size'].eq(expected).all()
            or not req['min'].eq(1).all() or not req['max'].eq(expected).all()):raise ValueError('Request horizon mismatch')
    fields=['x','y','s','a','dir','o']; roles={}
    for role,rows in raw.groupby('player_role'):
        roles[role]={'rows':len(rows),'player_play_tracks':rows.groupby(KEY).ngroups,
                     'all_six_motion_fields_finite_rows':int(np.isfinite(rows[fields]).all(axis=1).sum()),
                     'plays_present':rows.groupby(PLAY).ngroups}
    def bounds(values):return [int(values.min()),int(values.max())]
    name_markers={col:int(raw[col].astype(str).str.contains(r'football|^ball$',case=False,regex=True).sum()) for col in ('player_name','player_position','player_side','player_role')}
    config=json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes())['source_configuration']
    result=dict(rows=len(raw),unique_games=raw.game_id.nunique(),plays=play.ngroups,requested_rows=len(requests),
                positive_nonmissing_nfl_id_rows=int(raw.nfl_id.gt(0).sum()),entity_marker_rows=name_markers,
                roles=roles,player_sides=raw.player_side.value_counts().to_dict(),motion_fields=fields,
                test_input_columns=list(raw),request_columns=list(requests),clock_frames_per_play_range=bounds(nframes),
                request_horizon_frames_range=bounds(expected),shared_release_frame_on_each_play=True,
                plays_with_constant_ball_land_xy=play.ngroups,observed_players_per_play_range=bounds(play.nfl_id.nunique()),
                complete_requested_horizons=True,champion_ten_dynamic=config['ext_feat_names'],champion_retained_frames=config['input_sequence_size'],
                champion_static=['four role indicators','requested horizon','frame-shift feature (fixed at inference)',
                                 'passer final xy','ball landing xy','each player final xy'],source_sha256=PINS,
                mirror_commit=manifest['source_commit'],all_gateway_and_sample_git_blob_hashes_verified=True,
                script_sha256=digest(HERE/'audit.py'))
    write_json(HERE/'input_audit.json',result)
    print('Public sample audit:',len(raw),'tracking rows,',play.ngroups,'plays,',len(requests),'request rows.')


if __name__=='__main__':audit()
