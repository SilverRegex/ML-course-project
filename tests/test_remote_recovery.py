"""Incident continuation selection and quarantine safety on synthetic files."""
import json
from pathlib import Path

import pytest
import torch

import recover_remote_round as recovery


def committed(tmp_path, completed=7, best=5):
    run = tmp_path / 'run'
    state = run / 'training_state'
    selected = state / 'selected' / f'pass_{best:06d}'
    selected.mkdir(parents=True)
    selection = {}
    for name in ('best.pt', 'validation_predictions.parquet'):
        path = selected / name
        path.write_bytes(name.encode())
        selection[name] = dict(file=str(path.relative_to(state)), sha256=recovery.digest(path))
    payload = dict(completed_pass=completed, selection=selection, identity={'same': 'config'})
    path = state / f'pass_{completed:06d}.pt'
    torch.save(payload, path)
    recovery.write(state / 'latest.json', dict(file=path.name, sha256=recovery.digest(path), completed_pass=completed))
    recovery.write(run / 'conditions.json', {'training_identity': payload['identity']})
    return run, payload


def test_prune_only_old_unreferenced_selections(tmp_path):
    run, payload = committed(tmp_path)
    base = run / 'training_state/selected'
    for number in (1, 4, 7, 8):
        p = base / f'pass_{number:06d}'
        p.mkdir(); (p / 'best.pt').write_bytes(b'older or in flight')
    (run / 'best.pt').write_bytes(b'top best')
    (run / 'unrelated.partial').write_bytes(b'in flight')
    removed = recovery.prune_selected(run)
    assert len(removed) == 2
    assert {p.name for p in base.iterdir()} == {'pass_000005', 'pass_000007', 'pass_000008'}
    assert (run / 'best.pt').read_bytes() == b'top best'
    assert (run / 'unrelated.partial').exists()
    recovery.verified_selection(run)


def test_corrupt_committed_selection_does_not_prune(tmp_path):
    run, _ = committed(tmp_path)
    old = run / 'training_state/selected/pass_000001'
    old.mkdir()
    (run / 'training_state/selected/pass_000005/best.pt').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        recovery.prune_selected(run)
    assert old.exists()


def test_state_checksum_is_required(tmp_path):
    run, _ = committed(tmp_path)
    (run / 'training_state/pass_000007.pt').write_bytes(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        recovery.verified_selection(run)


def test_resume_changes_only_resume_flag_and_requires_identity(tmp_path):
    run, _ = committed(tmp_path)
    original = ['python', 'train.py', '--output', str(run), '--epochs', '120']
    command, pointer = recovery.resume_command({'command': original}, run)
    assert command == original + ['--resume']
    assert pointer['completed_pass'] == 7
    recovery.write(run / 'conditions.json', {'training_identity': {'different': True}})
    with pytest.raises(ValueError, match='identity'):
        recovery.resume_command({'command': original}, run)


def test_orphan_snapshot_quarantined_with_hashes(tmp_path):
    root = tmp_path / 'root'; snapshot = root / 'jobs/never.source'
    snapshot.mkdir(parents=True); (snapshot / 'incomplete.py').write_text('preserve this')
    result = recovery.quarantine_uncommitted(root, 'never', tmp_path / 'archive')
    assert not snapshot.exists()
    kept = Path(result['quarantine']) / 'incomplete.py'
    assert kept.read_text() == 'preserve this'
    assert recovery.digest(kept) == result['files']['incomplete.py']['sha256']


def test_recorded_job_cannot_be_quarantined(tmp_path):
    root = tmp_path / 'root'; snapshot = root / 'jobs/started.source'
    snapshot.mkdir(parents=True); (root / 'jobs/started.json').write_text('{}')
    with pytest.raises(ValueError, match='never-launched'):
        recovery.quarantine_uncommitted(root, 'started', tmp_path / 'archive')
    assert snapshot.exists()


def test_prune_retries_only_proven_pointer_advancement(tmp_path, monkeypatch):
    run, _ = committed(tmp_path)
    original = recovery.verified_selection
    calls = []
    def moved(path):
        calls.append(1)
        if len(calls) == 1:
            pointer = run / 'training_state/latest.json'
            value = json.loads(pointer.read_text())
            value['publication_note'] = 'newer pointer publication'
            recovery.write(pointer, value)
            raise FileNotFoundError('old state unlinked after pointer advancement')
        return original(path)
    monkeypatch.setattr(recovery, 'verified_selection', moved)
    recovery.prune_selected(run)
    assert len(calls) == 2


def test_prune_does_not_mask_unchanged_corruption(tmp_path, monkeypatch):
    run, _ = committed(tmp_path)
    calls = []
    def broken(path):
        calls.append(1)
        raise ValueError('real checksum failure')
    monkeypatch.setattr(recovery, 'verified_selection', broken)
    with pytest.raises(ValueError, match='real checksum'):
        recovery.prune_selected(run)
    assert len(calls) == 1


def test_adoption_uses_exact_logged_resume_command():
    original = {'command': ['python', 'train.py', '--output', '/fixed/run'], 'gpu': 2}
    recovered = {'command': original['command'] + ['--resume'], 'gpu': 2, 'resumed': True}
    assert recovery.adoption_record(original, recovered)['command'] == recovered['command']
    assert recovery.adoption_record(original, None) is original
    assert original['command'][-1] == '/fixed/run'


@pytest.mark.parametrize('changed', [
    {'command': ['other'], 'gpu': 2, 'resumed': True},
    {'command': ['python', 'train.py', '--resume'], 'gpu': 3, 'resumed': True},
])
def test_adoption_rejects_command_or_gpu_mutation(changed):
    with pytest.raises(ValueError, match='command or GPU'):
        recovery.adoption_record({'command': ['python', 'train.py'], 'gpu': 2}, changed)


def test_spawn_before_receipt_is_adopted_from_durable_intent():
    import run_leading_experiments as launcher
    record = {'command': ['python', 'train.py', '--output', '/fixed/run'],
              'gpu': 2, 'output': '/fixed/run', 'environment': {'CUDA_VISIBLE_DEVICES': '2'}}
    intent = dict(record, command=record['command'] + ['--resume'], resumed=True,
                  prepared_at=100., log='/fixed/resume.log')
    process = launcher.Process(123, 101., tuple(intent['command']))
    result = recovery.reconcile_launch_intent(record, intent, [process], launcher,
                                              lambda pid: {'CUDA_VISIBLE_DEVICES': '2'})
    assert result == dict(pid=123, created=101., command=intent['command'], gpu=2,
                          resumed=True, log='/fixed/resume.log')
    assert recovery.reconcile_launch_intent(record, intent, [], launcher, lambda pid: {}) is None


@pytest.mark.parametrize('bad_time,bad_environment', [(True, False), (False, True)])
def test_launch_intent_does_not_adopt_unbound_process(bad_time, bad_environment):
    import run_leading_experiments as launcher
    record = {'command': ['python', 'train.py', '--output', '/fixed/run'],
              'gpu': 2, 'output': '/fixed/run', 'environment': {'CUDA_VISIBLE_DEVICES': '2'}}
    intent = dict(record, resumed=False, prepared_at=100., log='/fixed/train.log')
    process = launcher.Process(123, 99. if bad_time else 101., tuple(record['command']))
    with pytest.raises(ValueError, match='predates|environment'):
        recovery.reconcile_launch_intent(record, intent, [process], launcher,
                                         lambda pid: {'CUDA_VISIBLE_DEVICES': '3' if bad_environment else '2'})


def test_launch_intent_rejects_changed_output_before_process_adoption():
    import run_leading_experiments as launcher
    record = {'command': ['python', 'train.py'], 'gpu': 2, 'output': '/fixed/run', 'environment': {}}
    intent = dict(record, output='/different/run', resumed=False, prepared_at=100., log='/log')
    with pytest.raises(ValueError, match='output/environment'):
        recovery.reconcile_launch_intent(record, intent, [], launcher, lambda pid: {})


def test_failed_immutable_publication_never_leaves_partial_record(tmp_path, monkeypatch):
    target = tmp_path / 'intent.json'
    def full(fd):
        raise OSError('disk full during flush')
    monkeypatch.setattr(recovery.os, 'fsync', full)
    with pytest.raises(OSError, match='disk full'):
        recovery.write(target, {'intent': 'complete'}, immutable=True)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_immutable_publication_refuses_overwrite(tmp_path):
    target = tmp_path / 'intent.json'
    recovery.write(target, {'original': True}, immutable=True)
    with pytest.raises(FileExistsError):
        recovery.write(target, {'replacement': True}, immutable=True)
    assert json.loads(target.read_text()) == {'original': True}
    assert [p.name for p in tmp_path.iterdir()] == ['intent.json']


def test_resume_requires_original_physical_gpu_uuid():
    import run_leading_experiments as launcher
    gpu = launcher.GPU(2, 'original-device', 1000, 100, 70000, 80000)
    assert recovery.recorded_gpu([gpu], {'gpu': 2, 'gpu_uuid': 'original-device'}) == [gpu]
    for record in [{'gpu': 2, 'gpu_uuid': 'replacement-device'}, {'gpu': 3, 'gpu_uuid': 'original-device'}]:
        with pytest.raises(ValueError, match='index/UUID'):
            recovery.recorded_gpu([gpu], record)
