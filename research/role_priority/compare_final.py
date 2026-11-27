"""Compare fixed-budget role models on complete raw labels, with whole-game resampling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_leading import align_predictions, load_truth, paired_game_bootstrap, pooled_rmse, squared_errors

ROLE_COMMIT = '02fc567318d972e1f6fc80f32b46b12039db5e4f'
CHAMPION_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'


def compare(inputs, include_curriculum):
    truth, raw = load_truth(ROOT / 'data/cache/leading_reference/data.pkl')
    if (len(truth), truth.game_id.nunique(), truth[['game_id','play_id']].drop_duplicates().shape[0]) != (62758,32,1559):
        raise ValueError('Incomplete development targets')
    baseline = ROOT / 'runtime/blend_capacity/replays/champion_temporal_huber'
    models = ['role_shared', 'role_specialized'] + (['role_shared_true_release'] if include_curriculum else [])
    defender = truth.player_role.eq('Defensive Coverage')
    slices = {'all': truth.frame_id.gt(0), 'defender': defender, 'receiver': truth.player_role.eq('Targeted Receiver'),
              'late_defender': defender & truth.frame_id.gt(10), 'week17': truth.week.eq(17), 'week18': truth.week.eq(18)}
    scores, receipts, errors = {}, {}, {}
    for name in ['champion', *models]:
        folder = baseline if name == 'champion' else inputs / name
        receipt = folder/'final_evaluation.json'; rec = json.loads(receipt.read_bytes()); pred = folder/'final_predictions.parquet'
        sha = hashlib.sha256(pred.read_bytes()).hexdigest()
        if (sha != rec['prediction_sha256'] or (rec['epoch'],rec['seed'],rec['batch_size'],rec['model_kind'],rec['selection']) !=
                (120,0,64,'ema','fixed_final_pass') or rec['preflight'] or rec['normalization_contract_sha256'] !=
                'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'):
            raise ValueError(f'Wrong prediction source: {name}')
        if name == 'champion':
            if sha != CHAMPION_SHA: raise ValueError('Wrong Huber champion')
        elif (rec['training_commit'] != ROLE_COMMIT or rec['model'] != 'discovery_role_decomposition' or
              rec['controls'] != {'mode': 'role' if name=='role_specialized' else 'shared'}):
            raise ValueError(f'Wrong role model: {name}')
        _,resid,_=align_predictions(truth,pd.read_parquet(pred),name);errors[name]=squared_errors(resid)
        scores[name]={s:pooled_rmse(errors[name][m]) for s,m in slices.items()}
        if abs(scores[name]['all']-rec['replay_rmse_yards'])>1e-12: raise ValueError(f'Raw replay disagreement: {name}')
        receipts[name]={'prediction_sha256':sha,'checkpoint_sha256':rec['checkpoint_sha256'],
                        'replay_sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}
    if len({r['checkpoint_sha256'] for r in receipts.values()})!=len(receipts): raise ValueError('Repeated checkpoint')
    pairs=[('role_specialized','role_shared'),('role_specialized','champion')]
    if include_curriculum:pairs += [('role_shared_true_release','role_shared'),('role_shared_true_release','champion')]
    contrasts={}
    for candidate,reference in pairs:
        a,b=errors[candidate],errors[reference];game_gain=pd.Series(b-a).groupby(truth.game_id).sum()
        contrasts[f'{candidate}_vs_{reference}']={**paired_game_bootstrap(a,b,truth.game_id,2000,0),
                                                  'games_won':int(game_gain.gt(0).sum()),'games_tied':int(game_gain.eq(0).sum())}
    return dict(rows=len(truth),games=32,plays=1559,seed=0,pass_number=120,
                scores=scores,paired=contrasts,raw_targets=raw['raw_target_files'],replays=receipts,
                program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('inputs',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--include-curriculum',action='store_true');args=parser.parse_args();result=compare(args.inputs,args.include_curriculum)
    with args.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'scores':result['scores'],'paired':result['paired']},indent=2))
