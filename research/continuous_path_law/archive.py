"""Verify the recorded run and retain a compact standalone evidence bundle."""
from pathlib import Path
import shutil

from common import ARMS, FREEZE, HERE, OUT, ROOT, check, dump, read, sha


def archive():
    dest = HERE/'fixed_final'
    dest.mkdir(exist_ok=False)
    seeds = []
    for seed in range(3):
        run = OUT/f'seed_{seed}'
        target = dest/f'seed_{seed}'
        target.mkdir()
        fit, seal, result = [read(run/name) for name in ('fit.json','sealed.json','result.json')]
        check(fit['freeze']==seal['freeze']==result['freeze']==sha(FREEZE) and fit['seed']==seal['seed']==result['seed']==seed, 'Run identity')
        check((result['rows'],result['plays'],result['games'])==(62758,1559,32) and (fit['training']['rows'],fit['training']['plays'])==(498849,12544), 'Exposure')
        for name, digest in {**result['artifacts'],**seal['artifacts']}.items():
            check(sha(run/name)==digest, 'Changed recorded artifact: '+name)
        for name, digest in result['sources'].items():
            check(sha(ROOT/name)==digest, 'Changed evaluator source: '+name)
        for arm in ARMS:
            check(fit['arms'][arm]['updates']==1568 and sha(run/f'{arm}.pt')==fit['arms'][arm]['checkpoint'], 'Changed fitted head')
        names = ('fit.json','result.json','sealed.json','point_seal.json','point_games.csv','energy_games.csv','mean_only.pt','continuous.pt')
        for name in names:
            shutil.copyfile(run/name,target/name)
        seeds.append(dict(seed=seed, files={name:sha(target/name) for name in names},
                          rmse=result['scores']['all']['rmse'],energy=result['marginal']['yards'],
                          beats_both_pair_controls=result['beats_both_pair_controls'],pair_meets_goal=result['pair_meets_goal']))
    check(all(sha(ROOT/name)==value for name,value in read(FREEZE)['sources'].items()),'Post-fit training code drift')
    dump(dest/'summary.json',dict(freeze=sha(FREEZE),seeds=seeds,positive_direction_all=all(row['beats_both_pair_controls'] for row in seeds),
                                 reproducibility=dict(training_source='Original raw weeks 1–16',test_source='Original raw weeks 17–18',
                                                      head_seed=37,backbone_seeds=[0,1,2],bootstrap_draws=2000,bootstrap_seed=0),
                                 archive_source=sha(Path(__file__))))


if __name__ == '__main__':
    archive()
