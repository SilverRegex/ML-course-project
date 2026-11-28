"""Audit every completed backbone without evaluating any trajectory outcome."""
import argparse
from pathlib import Path

from common import RUN, read, put, sha, digest, require


def audit(output):
    import torch
    torch.set_num_threads(1)
    assignment = read(Path(__file__).with_name('game_folds.json'))
    plan = read(RUN/'training_plan.json')
    require(len(plan['jobs']) == 18, 'Expected nine final and nine held-game fits')
    records = []
    for job in plan['jobs']:
        directory = RUN/job['name']
        identity = read(directory/'identity.json')
        fit = read(directory/'fit.json')
        norm = read(directory/'normalization.json')
        checkpoint = torch.load(directory/'final.pt', map_location='cpu', weights_only=True)
        require((identity['model'], identity['seed'], identity['fold']) ==
                (job['family'], job['seed'], job['fold']) and not identity['smoke'],
                'Wrong member identity')
        require(checkpoint['conditions'] == identity and checkpoint['normalization'] == norm and
                checkpoint['epoch'] == 120 and checkpoint['model_kind'] == 'ema',
                'Export identity differs')
        require(sha(directory/'final.pt') == fit['final_sha256'] and
                sha(directory/'identity.json') == fit['identity_sha256'], 'Final hashes differ')
        if job['fold']:
            group = assignment['folds'][job['fold']-1]
            plays, rows = group['fit_plays'], assignment['rows']-group['held_rows']
            fitting, held = group['fit_games'], group['held_games']
        else:
            plays, rows = 14103, 561607
            fitting = sorted({g for f in assignment['folds'] for g in f['held_games']})
            held = []
        steps = plays//64
        require(identity['fit_games'] == fitting and identity['held_games'] == held and
                identity['fit_plays'] == plays and identity['steps_per_pass'] == steps and
                fit['fit_rows'] == rows and fit['updates'] == 120*steps and
                fit['ema_updates'] == 90*steps and fit['skipped_updates'] == 0,
                'Cohort or complete update budget differs')
        require(norm['contract_sha256'] == digest({k:v for k,v in norm.items() if k != 'contract_sha256'})
                == identity['normalization_sha256'] == fit['normalization_sha256'] and
                set(norm['target_count'].values()) == {rows}, 'Fitting-only normalization differs')
        events = [__import__('json').loads(line) for line in (directory/'epochs.jsonl').read_text().splitlines()]
        require([r['epoch'] for r in events] == list(range(1,121)) and
                all(r['updates'] == r['epoch']*steps and r['skipped_updates'] == 0 and
                    r['ema_updates'] == max(0,r['epoch']-30)*steps for r in events),
                'Pass history contains missing or duplicate updates')
        state = checkpoint['state_dict']
        counters = [int(v) for k,v in state.items() if k.endswith('num_batches_tracked')]
        require(len(counters) == 17 and set(counters) == {120*steps} and
                all(bool(torch.isfinite(v).all()) for v in state.values()),
                'EMA buffers or finite model tensors differ')
        record = dict(name=job['name'], final_sha256=fit['final_sha256'],
                      identity_sha256=fit['identity_sha256'], fit_sha256=sha(directory/'fit.json'),
                      fitting_plays=plays, fitting_rows=rows, optimizer_updates=120*steps,
                      ema_updates=90*steps, batchnorm_counters=len(counters))
        if (directory/'migration_receipt.json').exists():
            migration = sha(directory/'migration_receipt.json')
            require(checkpoint['migration_receipt_sha256'] == fit['migration_receipt_sha256'] == migration,
                    'Device continuation receipt differs')
            require(read(directory/'migration_complete.json')['remote_final_reconciled'],
                    'Device continuation has not reconciled')
            record['migration_receipt_sha256'] = migration
        records.append(record)
    require(sum(r['name'].startswith('all18/') for r in records) == 9, 'Missing all-data member')
    put(output, dict(schema='completed-final-campaign-backbone-audit-v1', accepted=True,
                     records=records, source_sha256=sha(Path(__file__)),
                     outcomes_evaluated=False))
    print('Accepted all 18 final-EMA identities, cohorts, normalization contracts, histories and BN counters', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN/'completed_backbone_audit.json')
    audit(parser.parse_args().output)
