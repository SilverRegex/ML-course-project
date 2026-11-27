"""Consume verified per-seed forecasts and assess equal-cost expected trajectories."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research/role_priority'), str(ROOT/'scripts')]
from analyze_leading import KEYS, paired_game_bootstrap, pooled_rmse, squared_errors
from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth

ENERGY = ROOT/'runtime/role_energy_confirmation'; CHAMPION = ROOT/'runtime/seed_ensemble'; OUT = ROOT/'runtime/energy_seed_mean'
PROTO = '9f22c72b754a5e59e129391900be80dd5df1d9431db571d20b9ae23bf6c86531'
ENERGY_PROTO = 'd11db72ac90d236533f9fea7399bbf01d51150198dafd86d57405355c724262c'
ENSEMBLE_PROTO = '26656b083359e5e318cb6739e4d804c496777ce12363175cd69122af70578dfb'
FIXTURE = '2a4bec5524182abdce5df4daab34dceba180d7ab060a134f1e77825932784198'
META = KEYS + ['week', 'horizon', 'player_role']; ARMS = ('player_energy', 'mean_mse', 'native')


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path): return json.loads(path.read_bytes())


def check(ok, message):
    if not ok: raise ValueError(message)


def dump(path, value):
    with path.open('x') as f: f.write(json.dumps(value, indent=2, allow_nan=False)+'\n')


def xy(frame, name):
    values = frame[[name+'_x', name+'_y']].to_numpy(dtype=np.float64)
    check(np.isfinite(values).all(), name+': nonfinite coordinates'); return values


def member(seed, expected):
    path = ENERGY/f'seed_{seed}'; rec = read(path/'receipt.json'); ev = path/'evaluation/result.json'; rep = read(ev)
    release = path/'release/means.parquet'; s = read(path/'release/sealed.json')
    check(sha(ev) == rec['result_sha256'] == expected and rec['inputs'] == rep['inputs'] == read(path/'inputs.json')
          and rep['seed'] == rec['inputs']['seed'] == seed and rec['protocol_sha256'] == rep['protocol_sha256'] == ENERGY_PROTO,
          'Wrong seed/recipe/receipt')
    check(rec['artifacts_sha256']['release/means.parquet'] == s['hashes']['means.parquet'] == sha(release)
          and s == rep['seal'] and rec['rmse_yards'] == rep['scores']['all']['rmse_yards'], 'Wrong sealed coordinates or scores')
    check(sha(Path(rec['inputs']['role'])) == rec['inputs']['role_sha256'] and rec['rows'] == 62758, 'Changed backbone or roster')
    f = pd.read_parquet(release).sort_values(KEYS, ignore_index=True)
    check(len(f) == 62758 and not f.duplicated(KEYS).any() and set(f.week) == {17,18} and f.game_id.nunique() == 32
          and len(f[KEYS[:2]].drop_duplicates()) == 1559, 'Incomplete predictions')
    return f[META], np.stack([xy(f,a) for a in ARMS]), rec, rep['raw_sha256']


def expected_fixture():
    p = ROOT/'research/role_energy_confirmation/seed0_parity.json'
    check(sha(p) == FIXTURE and sha(ENERGY/'seed_0/receipt.json') == FIXTURE, 'Fixture receipt mismatch')
    return read(p)['result_sha256']


def average(values):
    x = np.asarray(values, dtype=np.float64)
    check(x.ndim == 4 and x.shape[:2] == (3,3) and x.shape[2] > 0 and x.shape[3] == 2
          and np.isfinite(x).all(), 'Exactly three seeds, three arms and two coordinates required')
    return x.mean(axis=0)


def run(dest):
    conf = read(ENERGY/'confirmation.json'); check(conf['protocol_sha256'] == ENERGY_PROTO and set(conf['seeds']) == {'1','2'}, 'Incomplete seed confirmation')
    expected = [expected_fixture(), *[conf['seeds'][str(s)]['result_sha256'] for s in (1,2)]]
    members = [member(s,h) for s,h in enumerate(expected)]; meta = members[0][0]; raw_ids = members[0][3]
    check(len({r['inputs']['role_sha256'] for _,_,r,_ in members}) == 3 and all(meta.equals(m) and raw_ids == h for m,_,_,h in members), 'Unmatched or duplicate members')
    value = np.stack([v for _,v,_,_ in members]); mean = average(value); out = meta.copy()
    plain = CHAMPION/'final'; plain_result = read(plain/'result.json'); uploaded = read(plain/'seal.json'); plain_status = read(CHAMPION/'status.json')
    check(plain_status['stage'] == 'complete' and plain_status['result_sha256'] == sha(plain/'result.json') and uploaded == plain_result['seal']
          and uploaded['protocol_sha256'] == ENSEMBLE_PROTO and uploaded['forecast_sha256'] == sha(plain/'forecasts.parquet'), 'Wrong matched champion ensemble')
    check(uploaded['member_result_sha256'] == [r['inputs']['corridor_result_sha256'] for _,_,r,_ in members], 'Energy and champion ensembles use different seed bindings')
    others = pd.read_parquet(plain/'forecasts.parquet').sort_values(KEYS,ignore_index=True)
    check(meta.equals(others[META]) and np.max(abs(xy(others,'moving') - mean[2])) <= 2e-4, 'Matched corridor ensemble key/coordinate parity failed')
    names = (*ARMS,'huber','energy_seed0'); points = [*mean,xy(others,'original_champion'),value[0,0]]
    for n,v in zip(names,points,strict=True): out[[n+'_x',n+'_y']] = v
    path = dest/'forecasts.parquet'; out.to_parquet(path,index=False)
    seal = dict(protocol_sha256=PROTO, physical_forecast_sha256=sha(path), member_evaluations=expected,
                backbone_sha256=[r['inputs']['role_sha256'] for _,_,r,_ in members], matched_ensemble_result_sha256=sha(plain/'result.json'),
                seed_confirmation_sha256=sha(ENERGY/'confirmation.json'), script_sha256=sha(Path(__file__)))
    dump(dest/'sealed.json',seal)
    truth, labels = read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(labels == raw_ids and meta[KEYS+['week','player_role']].equals(truth[KEYS+['week','player_role']]), 'Original raw scoring universe differs')
    y = truth[['x','y']].to_numpy(); scores = {}; totals = []; diversity = {}; per_member = {}
    e = {n:squared_errors(v-y) for n,v in zip(names,points,strict=True)}
    for i,arm in enumerate(ARMS):
        ms = np.square(value[:,i]-y).mean(axis=(1,2)); per_member[arm] = np.sqrt(ms).tolist()
        check(np.max(abs(np.sqrt(ms)-[r['rmse_yards'][arm] for _,_,r,_ in members])) < 1e-12, 'Single-seed score mismatch')
        diversity[arm] = float(np.square(value[:,i]-mean[i]).mean()); check(abs(ms.mean()-diversity[arm]-np.mean(e[arm])/2)<1e-12, 'Diversity identity failed')
    check(abs(pooled_rmse(e['huber'])-plain_result['ensemble_scores']['original_champion']['all']) < 1e-12,'Matched Huber score did not reproduce')
    for sl,m in {'all':np.ones(len(out),bool),'week17':out.week.eq(17),'week18':out.week.eq(18),
                 'late_defenders':out.player_role.eq('Defensive Coverage') & out.frame_id.gt(10)}.items():
        g = pd.DataFrame(dict(game_id=out.game_id.to_numpy()[m], rows=1, **{n:v[m] for n,v in e.items()})).groupby('game_id').sum()
        pairs = {n:dict(**paired_game_bootstrap(e['player_energy'][m],e[n][m],out.game_id[m],2000,0), games_won=int((g[n]>g.player_energy).sum())) for n in names[1:]}
        totals.append(g.reset_index().assign(subset=sl)); scores[sl] = dict(rows=int(m.sum()),rmse={n:pooled_rmse(v[m]) for n,v in e.items()},energy_gains=pairs)
    pd.concat(totals).to_csv(dest/'games.csv',index=False,float_format='%.17g')
    dump(dest/'result.json',dict(scores=scores, individual_rmse=per_member, diversity_coordinate_mse=diversity, target_reached=scores['all']['rmse']['player_energy']<=.45,
         target_yards=.45, training_seeds=[0,1,2], backbone_evaluations_per_play=3, weeks=[17,18], games=32, plays=1559, raw_hashes=labels,
         seal=seal, game_sums_sha256=sha(dest/'games.csv')))


def watch():
    OUT.mkdir(exist_ok=True); pins = [sha(Path(__file__)), sha(HERE/'protocol.md')]
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(stage,**extras):
            tmp = OUT/'status.tmp'; tmp.write_text(json.dumps(dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**extras),indent=2)+'\n'); tmp.replace(OUT/'status.json')
        try:
            check(not (OUT/'final').exists(), 'Already published; inspect result instead of launching a duplicate')
            while True:
                check(pins == [sha(Path(__file__)),sha(HERE/'protocol.md')], 'Consumer code changed')
                es = read(ENERGY/'watch_status.json'); cs = read(CHAMPION/'status.json'); bad = [s for s in (1,2) if (ENERGY/f'failure_seed_{s}.json').exists()]
                check(not bad and cs['stage']!='failed', f'Upstream error, failed seeds={bad}, comparator={cs["stage"]}')
                if (ENERGY/'confirmation.json').exists() and cs['stage']=='complete': break
                age = {str(p.parent.name): int(time.time()-p.stat().st_mtime) for p in (ENERGY/'watch_status.json', CHAMPION/'status.json')}
                status('waiting', energy_seeds={k:v['state'] for k,v in es['seeds'].items()}, comparator=cs['stage'], heartbeat_age_seconds=age)
                time.sleep(60)
            status('scoring')
            with TemporaryDirectory(dir=OUT) as tmp:
                dest=Path(tmp)/'final';dest.mkdir();run(dest);dest.rename(OUT/'final')
            status('complete', result_sha256=sha(OUT/'final/result.json'))
        except Exception as exc:
            status('failed',error=repr(exc));raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['fixture','watch']);args=parser.parse_args()
    check(sha(HERE/'protocol.md')==PROTO and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=2, 'Require frozen protocol and CPU-only, up to two cores')
    if args.action=='watch': watch()
    else:
        m,v,r,_=member(0,expected_fixture()); print(json.dumps(dict(rows=len(m),seed=0,arms=list(ARMS),scores=r['rmse_yards'],forecast_sha256=r['artifacts_sha256']['release/means.parquet'])))
