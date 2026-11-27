"""Train the native head, or consume one fully verified out-of-game merge and score once."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd
import torch
from correction import HERE,ROOT,KEY,assemble,fit,apply_head,digest_array,dump,require,sha
from provenance import EXTRACT,ARCHIVE,ASSIGNMENT,PRODUCER,baseline_manifest,tables,raw_truth,plan,verified_teacher

PROTOCOL='9f9df5687d892d714323c368123901c8d64a084a5bad35c555a1fb2a2769077c'
NATIVE=HERE/'native'; FINAL=HERE/'final'


def matched(a,b):
    for k in ('rows','tracks','plays','games','updates','initial_parameters_sha256','play_order_sha256','raw_keys_sha256','labels_sha256','parameters'):
        require(a[k]==b[k],f'Unmatched fit: {k}')
    require(a['base_xy_sha256']!=b['base_xy_sha256'],'Identical native and teacher predictions')


def decision(interval):
    if interval[0]>0: return 'held_out_teachers_help_on_this_development_comparison'
    if interval[1]<0: return 'native_training_favored_on_this_development_comparison'
    return 'inconclusive_on_this_development_comparison'


def score(frame,truth,stage):
    require(frame[KEY+['week']].equals(truth[KEY+['week']]),'Raw development keys/weeks differ')
    y=truth[['x','y']].to_numpy();sq={}
    for arm in ('champion','native','out_of_game'):
        err=frame[[arm+'_x',arm+'_y']].to_numpy()-y;require(np.isfinite(err).all(),'Nonfinite scored coordinates');sq[arm]=np.square(err).sum(1)
    scopes={'all':np.ones(len(y),bool),'week17':frame.week==17,'week18':frame.week==18,'horizon_1_8':frame.horizon<=8,'horizon_9_16':frame.horizon.between(9,16),'horizon_17_48':frame.horizon>=17}
    scores={k:{'rows':int(m.sum()),**{a:float(np.sqrt(e[m].mean()/2)) for a,e in sq.items()}} for k,m in scopes.items() if m.any()}
    games=pd.DataFrame(sq).assign(game_id=frame.game_id.to_numpy(),rows=1).groupby('game_id').sum();games.to_csv(stage/'games.csv',float_format='%.17g')
    draws=np.random.default_rng(0).integers(len(games),size=(2000,len(games)));den=2*games.rows.to_numpy()[draws].sum(1)
    boot={a:np.sqrt(games[a].to_numpy()[draws].sum(1)/den) for a in sq}; pairs={}
    for a,b in [('out_of_game','native'),('out_of_game','champion'),('native','champion')]:
        pairs[a+'_vs_'+b]=dict(gain_yards=scores['all'][b]-scores['all'][a],ci95_yards=np.quantile(boot[b]-boot[a],[.025,.975]).tolist(),games_won=int((games[a]<games[b]).sum()),games_tied=int((games[a]==games[b]).sum()))
    return dict(pooled_rmse_yards=scores,paired_game_bootstrap=pairs,games=len(games),resamples=2000,bootstrap_seed=0,teacher_conclusion=decision(pairs['out_of_game_vs_native']['ci95_yards']),gain_over_champion_at_least_005=pairs['out_of_game_vs_champion']['gain_yards']>=.005,teacher_score_at_most_045=scores['all']['out_of_game']<=.45)


@contextmanager
def publish(dest):
    with TemporaryDirectory(dir=HERE/'tmp',prefix=dest.name+'-') as tmp:
        stage=Path(tmp)/'complete';stage.mkdir();yield stage
        files={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
        dump(stage/'checksums.json',files);stage.rename(dest)


def check_files(dest):
    for name,digest in json.loads((dest/'checksums.json').read_text()).items():require(sha(dest/name)==digest,'Published artifact changed: '+name)


def run(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Set CUDA_VISIBLE_DEVICES empty')
    require(sha(HERE/'protocol.md')==PROTOCOL,'Correction protocol changed')
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    manifest=baseline_manifest();frozen=plan(); tmp=HERE/'tmp';tmp.mkdir(exist_ok=True)
    with (tmp/'consumer.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        obs,native=tables('train',args.train_observations,args.native_train,manifest);truth=raw_truth(obs,'train',manifest)
        fold_of={g:f['fold'] for f in frozen['folds'] for g in f['held_out_games']}; group=obs.game_id.map(fold_of);require(not group.isna().any(),'Unknown training game')
        require(digest_array(truth[KEY],'<i8')==frozen['cohort_forecast_keys_sha256'],'Unverified training keys')
        identity=dict(protocol_sha256=PROTOCOL,source_sha256={p:sha(HERE/p) for p in ['correction.py','provenance.py','consumer.py','after_merge.py','after_merge.sh','run.sh']},native_sha256=sha(args.native_train),train_observations_sha256=sha(args.train_observations),fold_assignment_sha256=ASSIGNMENT,row_fold_sha256=digest_array(group,'<i8'),manifest_sha256=sha(EXTRACT/'manifest.json'),native_parent_sha256=manifest['checkpoint_sha256'],torch_version=str(torch.__version__),torch_threads=2)
        if args.command=='native' and not NATIVE.exists():
            layout=assemble(obs,native)
            with publish(NATIVE) as stage:
                fit(layout,truth,stage,'native',identity); predicted=apply_head(stage,layout);y=truth[['x','y']].to_numpy();dump(stage/'training_only.json',dict(rows=len(y),games=obs.game_id.nunique(),native_base_in_sample_rmse_yards=float(np.sqrt(np.mean((layout.base-y)**2))),native_corrected_in_sample_rmse_yards=float(np.sqrt(np.mean((predicted-y)**2))),scope='weeks 1–16 training-only diagnostic, no development estimate'))
        require(NATIVE.is_dir(),'Run the native fit first');check_files(NATIVE); native_rec=json.loads((NATIVE/'receipt.json').read_text()); require(native_rec['arm']=='native' and native_rec['identity']==identity,'Frozen native fit identity differs')
        if args.command=='native':
            print((NATIVE/'training_only.json').read_text());return
        teacher,evidence=verified_teacher(args.teacher,args.receipt,native,truth,args.trusted_receipt_sha256,args.fold_runs)
        final_identity=dict(native_receipt_sha256=sha(NATIVE/'receipt.json'),teacher_sha256=evidence['teacher_sha256'],merge_receipt_sha256=evidence['merge_receipt_sha256'],dev_observations_sha256=sha(args.dev_observations),native_dev_sha256=sha(args.native_dev))
        if FINAL.exists():
            check_files(FINAL);res=json.loads((FINAL/'result.json').read_text());require(res['identity']==final_identity,'Existing result belongs to different inputs'); print(json.dumps(res['teacher_conclusion']));return
        with publish(FINAL) as stage:
            model_dir=stage/'out_of_game';model_dir.mkdir();rec=fit(assemble(obs,teacher),truth,model_dir,'out_of_game',dict(identity,teacher_provenance=evidence));matched(native_rec,rec)
            dev,base=tables('dev',args.dev_observations,args.native_dev,manifest);require(set(dev.game_id).isdisjoint(obs.game_id),'Development game leaked into fitting');layout=assemble(dev,base)
            f=dev[KEY+['week','horizon','player_role']].copy();f[['champion_x','champion_y']]=layout.base
            for name,folder in [('native',NATIVE),('out_of_game',model_dir)]: f[[name+'_x',name+'_y']]=apply_head(folder,layout)
            path=stage/'predictions.parquet';f.to_parquet(path,index=False);pred_hash=sha(path);replayed=pd.read_parquet(path);require(replayed.equals(f),'Prediction replay differs')
            y=raw_truth(dev,'dev',manifest);results=score(replayed,y,stage)
            require(abs(results['pooled_rmse_yards']['all']['champion']-manifest['direct_replay']['rmse_yards'])<=2e-6,'Frozen champion score did not replay');require(sha(path)==pred_hash,'Predictions changed after reveal')
            results.update(identity=final_identity,teacher_provenance=evidence,raw_dev_truth_sha256=digest_array(y[['x','y']],'<f8'),predictions_sha256=pred_hash,raw_week_sha256=manifest['raw_sha256'],baseline_archive_sha256=sha(ARCHIVE))
            dump(stage/'result.json',results)
        print((FINAL/'result.json').as_posix(),results['teacher_conclusion'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('native','final'):
        cli=sub.add_parser(name)
        cli.add_argument('--train-observations',type=Path,default=EXTRACT/'train_features.parquet');cli.add_argument('--native-train',type=Path,default=EXTRACT/'train_features.parquet')
        if name=='final':
            cli.add_argument('--dev-observations',type=Path,default=EXTRACT/'dev_features.parquet');cli.add_argument('--native-dev',type=Path,default=ARCHIVE)
            cli.add_argument('--teacher',required=True,type=Path);cli.add_argument('--receipt',required=True,type=Path)
            cli.add_argument('--fold-runs',type=Path,nargs=3,help='Original producer run directories. Default verifies all three states in the active supervised release checkout.');cli.add_argument('--trusted-receipt-sha256',help='Optional additional expected receipt checksum. Full state verification still applies.')
    run(p.parse_args())


if __name__=='__main__': main()
