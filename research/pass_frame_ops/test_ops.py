"""Local, CPU-only scheduling counterexamples. No SSH, subprocess trainer or real inventory."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

import controller as ops


def process(pid, *args):
    return ops.launcher.Process(pid, 100., ('python', *map(str, args)))


def test_waits_for_prior_scoring_with_free_devices_and_no_trainers(monkeypatch):
    owner = {'pid': 31, 'created': 100., 'command': ['python', 'old.py'], 'plan_sha256': 'fixed'}
    monkeypatch.setattr(ops, 'read', lambda p: {'stage': 'full_complete_verifying_fixed_pass'}
                        if p.name == 'status.json' else owner)
    trainer_free = [process(31, 'old.py')]
    assert ops.prior_stage(ops.RECEIVER, owner, trainer_free) == ('full_complete_verifying_fixed_pass', True)
    monkeypatch.setattr(ops.launcher, 'process_inventory', lambda: trainer_free)
    states = []
    monkeypatch.setattr(ops.prior, 'status', lambda _, stage, **info: states.append(stage))
    class Waited(Exception):
        pass
    def sleep(_):
        raise Waited()
    monkeypatch.setattr(ops.time, 'sleep', sleep)
    with pytest.raises(Waited):
        ops.wait_for_release({ops.RECEIVER: owner})
    assert states == ['waiting_for_reservations']
    with pytest.raises(RuntimeError, match='lost'):
        ops.prior_stage(ops.RECEIVER, owner, [])
    with pytest.raises(ValueError, match='command changed'):
        ops.prior_stage(ops.RECEIVER, owner, [process(31, 'unrelated.py')])


def test_assess_competing_launchers_and_orphan_trainers():
    own = ops.BASE/'pass-frame-example/out/neural/pass_frame_pair'
    other = ops.PROXY/'full'
    processes = [process(1, '-u', '/src/train_leading.py', '--output', other/'runs/a'),
                 process(2, '-u', '/src/run_leading_experiments.py', '--root', other),
                 process(3, '-u', '/src/train_leading.py', '--output', own/'preflight/runs/a'),
                 process(4, 'unrelated.py', '--output', '/unrelated'),
                 process(5, '-u', '/src/train_leading.py', '--output', '/other_project/runs/b')]
    assert ops.other_launchers(processes, own) == sorted([str(other/'runs/a'), str(other)])


def test_two_profiles_control_full_admission_and_owned_gpu_exclusion():
    full, short = ops.plans()
    profiles = [dict(model='discovery_pass_frame', peak_gpu_memory_bytes=m * 2**20) for m in (3200, 4400)]
    result = ops.admitted_plan(full, profiles)
    jobs = ops.launcher.validate_jobs(result)
    assert [j.min_free_mib for j in jobs] == [7424, 7424]
    assert [j['epochs'] for j in short['jobs']] == [2, 2]
    roster = {0:'gpu0', 1:'gpu1', 2:'gpu2'}
    dev = [ops.launcher.GPU(i, uid, 0, 10, free, 81920) for (i,uid),free in zip(roster.items(), [9000,7423,7424])]
    assert ops.validate_inventory(dev, roster) == dev
    options = dict(default_min_free_mib=2048, idle_seconds=0, now=10., utilization_limit=100)
    # An owned 9000 MiB card cannot be assigned; 7423 MiB is one MiB too little.
    assert ops.launcher.job_gpu_candidates(jobs[0], dev, set(roster), {0}, {}, **options).index == 2
    assert ops.launcher.job_gpu_candidates(jobs[1], dev, set(roster), {0,2}, {}, **options) is None
    with pytest.raises(ValueError, match='remapped'):
        ops.validate_inventory([replace(dev[0], uuid='gpu1'), *dev[1:]], roster)


def test_alert_or_failure_prevents_full_admission(monkeypatch):
    _, short = ops.plans()
    job = ops.launcher.validate_jobs(short)[0]
    row = dict(total_passes=2, evaluated_model='ema', train_loss=1., validation_rmse_yards=2.,
               skipped_optimizer_steps=0, peak_gpu_memory_bytes=1000, train_components={'position_loss':1.})
    rows = [dict(row, **{'pass':i}) for i in (1,2)]
    assert ops.epoch_checks(rows, job) == 1000
    for bad in (dict(train_loss=float('nan')), dict(train_components={'position_loss':float('inf')}),
                dict(evaluated_model='live'), dict(skipped_optimizer_steps=1), dict(peak_gpu_memory_bytes=0)):
        with pytest.raises(ValueError):
            ops.epoch_checks([rows[0], dict(rows[1], **bad)], job)


def test_no_gpu_or_local_source_substitution_from_wrong_checkout(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError, match='frozen checkout'):
        ops.pin_checkout('0'*40)


def test_exact_pair_has_both_registered_modes_and_identical_source_closure():
    full, short = ops.plans()
    jobs = ops.launcher.validate_jobs(full)
    closure = [ops.launcher.training_source_hashes(ops.ROOT/'scripts/train_leading.py', jobs=[job]) for job in jobs]
    assert closure[0] == closure[1] and 'src/nfl_pass_frame.py' in closure[0]
    altered = deepcopy(short)
    altered['jobs'][1]['controls']['frame'] = 'pass'
    return_original = ops.read
    from unittest.mock import patch
    with patch.object(ops, 'read', lambda p: altered if Path(p) == ops.ROOT/ops.SHORT else return_original(p)):
        with pytest.raises(ValueError, match='Unmatched'):
            ops.plans()
