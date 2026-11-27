"""Cross-fitted, privileged-label control variate audit on training games only."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/receiver_control_variate_audit'
SOURCE = ROOT / 'runtime/origin_innovation/extraction'
PROTOCOL = '5d69d29df8de0eb86e75fc5c1b62e3a07da8894351fbe7c062bf552a08ca4f1c'
HASHES = {'manifest.json':'827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef',
          'train_features.parquet':'684ed0522b8ab53b1ecf12d08bdefa9c26fda470aaf145cb2f75cb54d9914640',
          'train_labels.parquet':'d8278292c600d18702150643f95f2d65adf4daca42ad0978352ff02259a73c84'}
FOLDS = ROOT / 'research/proxy_targets/training_game_screen.json'
FOLD_HASH = '98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'
KEY = ['game_id','play_id','nfl_id','frame_id']
TRACK = KEY[:3]
PLAY = KEY[:2]
BANDS = ['1-5','6-10','11-20','21+']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def player_rows(f):
    """Identify distinct role and nearest-peer source rows from observations alone."""
    require(set(f.player_role) == {'Defensive Coverage','Targeted Receiver'} and not f.duplicated(KEY).any(), 'Invalid feature key or role')
    count = f.groupby(TRACK).frame_id.agg(['min','max','size'])
    require(count['min'].eq(1).all() and count['max'].eq(count['size']).all() and
            np.array_equal(f.horizon, f.groupby(TRACK).frame_id.transform('size')), 'Gapped requested grid')
    d = f[f.player_role.eq('Defensive Coverage')].reset_index(names='def_row')
    rx = f[f.player_role.eq('Targeted Receiver')].reset_index(names='receiver_row')
    d = d.merge(rx[PLAY + ['frame_id','nfl_id','receiver_row']].rename(columns={'nfl_id':'receiver_id'}),
                on=PLAY + ['frame_id'], how='left', validate='many_to_one', sort=False)
    require(d.receiver_row.notna().all() and d.nfl_id.ne(d.receiver_id).all(), 'Missing or non-distinct receiver')
    one = d.loc[d.frame_id.eq(1), TRACK + ['release_x','release_y']]
    pairs = one.merge(one, on=PLAY, suffixes=('', '_peer')).query('nfl_id != nfl_id_peer').copy()
    pairs['dist2'] = (pairs.release_x - pairs.release_x_peer)**2 + (pairs.release_y - pairs.release_y_peer)**2
    nearest = pairs.sort_values(TRACK + ['dist2','nfl_id_peer']).drop_duplicates(TRACK)
    d = d.merge(nearest[TRACK + ['nfl_id_peer']], on=TRACK, how='left', validate='many_to_one', sort=False)
    peer_rows = d[KEY + ['def_row']].rename(columns={'nfl_id':'nfl_id_peer','def_row':'peer_row'})
    d = d.merge(peer_rows, on=PLAY + ['frame_id','nfl_id_peer'], how='left', validate='many_to_one', sort=False)
    require(d.nfl_id_peer.isna().equals(d.peer_row.isna()) and d.nfl_id.ne(d.nfl_id_peer).all(), 'Invalid co-defender match')
    n_def = d.groupby(PLAY + ['frame_id']).def_row.transform('size').to_numpy()
    require(np.array_equal(n_def > 1, d.peer_row.notna()), 'Missing peer control with multiple eligible defenders')
    return d, n_def


def release_basis(f, d, n_def):
    """Construct X with an explicit observation-only allowlist; never accept labels."""
    t = d.frame_id.to_numpy() / 10.
    h = d.horizon.to_numpy() / 10.
    sign = np.where(d.play_direction.eq('right'), 1., -1.)[:,None]
    has_peer = d.peer_row.notna().to_numpy()
    values = {'t':t, 'horizon':h, 'fraction':t/h, 't_squared':t*t, 'h_squared':h*h,
              'right':(sign[:,0] > 0), 'defenders':n_def, 'has_peer':has_peer,
              'earlier_eligible':d.eligible.to_numpy()}

    def vec(name, data):
        for j, axis in enumerate('xy'):
            values[name + '_' + axis] = data[:, j]

    def extract(name, rows):
        return f[[name+'_x',name+'_y']].to_numpy()[rows]

    release, predicted = {}, {}
    for role, rows in [('def', d.def_row), ('rx', d.receiver_row), ('peer', d.peer_row.fillna(0).astype(int))]:
        valid = has_peer[:,None] if role == 'peer' else 1.
        pos = extract('release', rows)
        direct = extract('pred', rows)
        release[role] = np.where(sign > 0, pos, np.array([120.,53.3])-pos) * valid
        predicted[role] = release[role] + (direct - pos) * sign * valid
        vec(role+'_release', release[role])
        vec(role+'_forecast_delta', (direct-pos)*sign*valid)
        if role != 'peer':
            vec(role+'_earlier_delta', (extract('earlier',rows)-direct)*sign)
            for i in range(1,5):
                vec(f'{role}_innov_{i}', extract(f'innov_{i}',rows)*sign)
    for role in ('rx','peer'):
        valid = has_peer[:,None] if role == 'peer' else 1.
        delta = (release[role]-release['def'])*valid
        future_gap = (predicted[role]-predicted['def'])*valid
        vec(role+'_gap',delta)
        vec(role+'_predicted_gap',future_gap)
        values[role+'_distance'] = np.linalg.norm(delta, axis=1)
        values[role+'_predicted_distance'] = np.linalg.norm(future_gap, axis=1)
    dist = values['rx_distance']
    for knot in (.5, 1., 2.):
        values[f'time_hinge_{knot}'] = np.maximum(0.,t-knot)
    for knot in (2., 5., 10., 20.):
        values[f'distance_hinge_{knot}'] = np.maximum(0.,dist-knot)
    interactions = {name+'_times_t':val*t for name,val in values.items() if name != 't'}
    values.update(interactions)
    x = np.column_stack([np.ones(len(d))] + list(values.values()))
    require(np.isfinite(x).all(), 'Nonfinite release features')
    return x, ['intercept'] + list(values), sign, dist


def responses(f, labels, d, sign):
    require(f[KEY].equals(labels[KEY]) and len(f) == len(labels), 'Raw feature/label keys differ')
    err = labels[['x','y']].to_numpy() - f[['pred_x','pred_y']].to_numpy()
    own = err[d.def_row] * sign
    receiver = err[d.receiver_row] * sign
    peer = np.full_like(own, np.nan)
    ok = d.peer_row.notna().to_numpy()
    peer[ok] = err[d.loc[ok,'peer_row'].to_numpy(int)] * sign[ok]
    require(np.isfinite(err).all(), 'Nonfinite forecast errors')
    return np.column_stack([own, receiver, peer])


def nuisance_stats(x, y, fold):
    """Per-fold sufficient statistics permit exact subset ridge fits."""
    chunks = []
    for k in range(5):
        chunks_for_fold = []
        for cols, mask in [(slice(0,4),fold == k), (slice(4,6),(fold == k) & np.isfinite(y[:,4]))]:
            a = x[mask]
            chunks_for_fold.append((a.T@a, a.T@y[mask,cols]))
        chunks.append(chunks_for_fold)
    return chunks


def nuisance_weights(stats, keep):
    weights = []
    for group in range(2):
        gram = sum(stats[i][group][0] for i in keep)
        rhs = sum(stats[i][group][1] for i in keep)
        sx = gram[0,1:]
        n = gram[0,0]
        centered = gram[1:,1:] - np.outer(sx,sx)/n
        cross = rhs[1:] - np.outer(sx,rhs[0])/n
        slope = np.linalg.solve(centered + .001*np.diag(np.maximum(centered.diagonal(), 1e-8)),cross)
        weights.append(np.vstack(((rhs[0]-sx@slope)/n, slope)))
    return np.column_stack(weights)


def fit_audit(x, y, fold, band):
    all_folds = set(range(5))
    stats = nuisance_stats(x, y, fold)
    errors = np.full_like(y, np.nan)
    corrections = {k:np.full((len(x),2),np.nan) for k in ('receiver','raw_receiver','peer','joint')}
    coefficients = []
    for test in sorted(all_folds):
        train = all_folds - {test}
        inner = np.full_like(y,np.nan)
        for held in sorted(train):
            mask = fold == held
            inner[mask] = y[mask] - x[mask]@nuisance_weights(stats, sorted(train-{held}))
        val = fold == test
        errors[val] = y[val] - x[val]@nuisance_weights(stats,sorted(train))
        for b in range(4):
            for name, cols in [('receiver',slice(2,4)), ('peer',slice(4,6)), ('joint',slice(2,6))]:
                selected = (band == b) & np.isfinite(y[:,cols]).all(axis=1)
                fit = selected & ~val
                score = selected & val
                z = inner[fit, cols]
                gram = z.T@z
                coef = np.linalg.solve(gram + .01*np.diag(np.maximum(gram.diagonal(),1e-12)), z.T@inner[fit,:2])
                corrections[name][score] = errors[score,cols]@coef
                if name == 'receiver':
                    corrections['raw_receiver'][score] = y[score,cols]@coef
                coefficients.append(dict(fold=test, band=BANDS[b], arm=name, rows=int(fit.sum()),
                                         control_by_defender_xy=coef.tolist()))
        print(f'Completed outer game fold {test+1}/5',flush=True)
    for name, value in corrections.items():
        expected = np.ones(len(x),bool) if 'receiver' in name else np.isfinite(y[:,4])
        require(np.array_equal(np.isfinite(value).all(axis=1),expected), 'Missing or extra control correction')
    return errors, corrections, coefficients


def stats_xy(a):
    return dict(mse_yards2=float(np.mean(a**2)), residual_variance_yards2=float(np.var(a,axis=0).mean()),
                rmse_yards=float(np.sqrt(np.mean(a**2))), mean_xy_yards=np.mean(a,axis=0).tolist())


def compare(meta, errors, corrections, mask, arms):
    frame = meta.loc[mask]
    base = errors[mask,:2]
    raw = stats_xy(base)
    games, ix = np.unique(frame.game_id, return_inverse=True)
    cnt = np.bincount(ix)
    bs = np.random.default_rng(427).integers(0,len(games),(3000,len(games)))
    sizes = cnt[bs].sum(axis=1)
    out = dict(rows=int(mask.sum()), games=len(games), plays=len(frame[PLAY].drop_duplicates()), baseline=raw, arms={})
    for name in arms:
        controlled = base - corrections[name][mask]
        summary = stats_xy(controlled)
        delta = np.mean(base**2-controlled**2,axis=1)
        gains = np.bincount(ix,weights=delta)
        summary.update(mse_reduction_yards2=float(delta.mean()),
                       mse_reduction_ci95_yards2=np.quantile(gains[bs].sum(axis=1)/sizes,[.025,.975]).tolist(),
                       residual_variance_reduction_pct=100*(1-summary['residual_variance_yards2']/raw['residual_variance_yards2']),
                       games_improved=int(np.sum(gains>0)),fold_gains_yards2=[float(delta[frame.fold.eq(i)].mean()) for i in range(5)])
        out['arms'][name]=summary
    return out


def group_shift(meta, adjustment, mask):
    frame=meta.loc[mask].copy()
    frame[['shift_x','shift_y']] = -adjustment[mask]
    out={}
    for key in ('week','game_id','play_direction','band','separation_bin'):
        groups=frame.groupby(key,sort=True,observed=True)
        means=groups[['shift_x','shift_y']].mean()
        norms=np.linalg.norm(means,axis=1)
        worst=int(np.argmax(norms))
        out[key]=dict(groups=len(means), weighted_rms_vector_norm_yards=float(np.sqrt(np.average(norms**2,weights=groups.size()))),
                      maximum_vector_norm_yards=float(norms[worst]), largest_group=str(means.index[worst]),
                      largest_group_rows=int(groups.size().iloc[worst]),largest_group_mean_xy_yards=means.iloc[worst].tolist())
    return dict(mean_shift_xy_yards=frame[['shift_x','shift_y']].mean().tolist(), groups=out)


def run(output):
    require(output.resolve().is_relative_to(RUNTIME) and not output.exists(), 'Choose a fresh runtime output directory')
    require(sha(HERE/'protocol.md') == PROTOCOL and sha(FOLDS) == FOLD_HASH and
            all(sha(SOURCE/k) == h for k,h in HASHES.items()), 'Pinned analysis input differs')
    start=time.monotonic()
    f=pd.read_parquet(SOURCE/'train_features.parquet')
    groups=json.loads(FOLDS.read_bytes())['folds']
    fold_id={game:i for i,group in enumerate(groups) for game in group}
    require(len(fold_id)==240 and list(map(len,groups))==[48]*5 and set(f.game_id)==set(fold_id) and
            set(f.week)==set(range(1,17)) and len(f[PLAY].drop_duplicates())==12544, 'Unexpected training split')
    d, n_def=player_rows(f)
    x, names, sign, dist=release_basis(f,d,n_def)
    labels=pd.read_parquet(SOURCE/'train_labels.parquet')
    y=responses(f,labels,d,sign)
    # Poison one defender's entire future. That player's own control channels and X must be independent of it.
    poison=labels.copy()
    first=d.iloc[0]
    same=(d.game_id.eq(first.game_id) & d.play_id.eq(first.play_id) & d.nfl_id.eq(first.nfl_id)).to_numpy()
    poison.loc[d.loc[same,'def_row'],['x','y']]+=1000.
    changed=responses(f,poison,d,sign)
    np.testing.assert_array_equal(changed[same,2:],y[same,2:])
    require(np.abs(changed[same,:2]-y[same,:2]).min()>999., 'Poison missed own targets')
    fold=d.game_id.map(fold_id).to_numpy()
    band=np.digitize(d.frame_id,[6,11,21])
    err, corr, coef=fit_audit(x,y,fold,band)
    meta=d[KEY+['week','play_direction','receiver_id','nfl_id_peer']].copy()
    meta['fold']=fold
    meta['band']=np.asarray(BANDS)[band]
    meta['separation_bin']=pd.cut(dist,[-np.inf,2,5,10,20,np.inf],right=False).astype(str)
    has_peer=np.isfinite(y[:,4])
    slices={'all':np.ones(len(d),bool),'late_11plus':band>=2,'late_21plus':band==3}
    summaries={}
    shifts={}
    for label,mask in slices.items():
        summaries[label]=compare(meta,err,corr,mask,['receiver','raw_receiver'])
        summaries[label+'_peer_available']=compare(meta,err,corr,mask&has_peer,['receiver','peer','joint'])
        shifts[label]={arm:group_shift(meta,corr[arm],mask) for arm in ('receiver','raw_receiver')}
    for field,a in [('def_error',y[:,:2]),('rx_error',y[:,2:4]),('peer_error',y[:,4:]),
                    ('def_innovation',err[:,:2]),('rx_innovation',err[:,2:4]),('peer_innovation',err[:,4:])]+list(corr.items()):
        meta[[field+'_x',field+'_y']]=a
    output.mkdir(parents=True)
    dest=output/'held_out_residuals.parquet'
    meta.to_parquet(dest,index=False,compression='zstd')
    result=dict(inputs_sha256=HASHES,protocol_sha256=PROTOCOL,folds_sha256=FOLD_HASH,script_sha256=sha(Path(__file__)),
                checkpoint_sha256=json.loads((SOURCE/'manifest.json').read_bytes())['checkpoint_sha256'],
                release_basis=names, source_rows=len(f), defender_rows=len(d), peer_available_rows=int(has_peer.sum()),
                release_residual_summary=summaries,training_label_mean_shifts=shifts, coefficients=coef,
                original_champion_error={label:stats_xy(y[mask,:2]) for label,mask in slices.items()},
                own_label_poison_passed=True, held_out_residual_sha256=sha(dest),held_out_artifact_bytes=dest.stat().st_size,
                numpy=np.__version__, pandas=pd.__version__,seconds=time.monotonic()-start)
    result['supports_training_experiment']=all(summaries[s]['arms']['receiver']['mse_reduction_ci95_yards2'][0]>0
                                                for s in ('all','late_11plus'))
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:summaries[k]['arms']['receiver'] for k in ('all','late_11plus','late_21plus')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RUNTIME/'audit')
    run(parser.parse_args().output)
