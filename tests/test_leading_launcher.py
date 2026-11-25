"""Scheduler and resume safety tests; no real GPU or training process is used."""

from dataclasses import asdict
import json
import os
from pathlib import Path

import pytest

import run_leading_experiments as launcher


@pytest.fixture
def job():
    return launcher.validate_jobs([{'name': 'champion_seed3', 'model': 'champion', 'seed': 3}])[0]


@pytest.fixture
def launch_record(tmp_path, job):
    settings = dict(root=str(tmp_path), python=str(tmp_path / 'python'),
                    trainer=str(tmp_path / 'scripts/train_leading.py'), cache=str(tmp_path / 'cache'),
                    batch_size=64, workers=2, threads=4)
    plan = dict(plan_id='test-plan', settings=settings, script_sha256='trainer-hash',
                model_source_sha256={'src/nfl_champion.py': 'model-hash'})
    _, environment = launcher.training_environment(job, 2, 4, inherited={})
    record = dict(plan_id=plan['plan_id'], run_id='test-run', job=asdict(job),
                  output=str(tmp_path / 'runs' / job.name), gpu=2, device='cuda:0',
                  command=launcher.build_command(job, settings, 2), environment=environment,
                  script_sha256=plan['script_sha256'], model_source_sha256=plan['model_source_sha256'])
    return plan, record


def _completed(output, job, record=None):
    output.mkdir(parents=True)
    (output / 'best.pt').write_bytes(b'fake checkpoint for checksum validation')
    (output / 'validation_predictions.parquet').write_bytes(b'fake predictions')
    sources = ({'scripts/train_leading.py': record['script_sha256'], **record['model_source_sha256']}
               if record else {})
    result = dict(conditions=dict(arguments={**asdict(job), 'output': str(output)}, source_sha256=sources),
                  checkpoint_sha256=launcher.digest(output / 'best.pt'),
                  prediction_sha256=launcher.digest(output / 'validation_predictions.parquet'))
    launcher.write_json(output / 'result.json', result)
    launcher.write_json(output / 'status.json', dict(state='complete', **{'pass': job.epochs}))


def test_plan_defaults_overrides_and_smoke_limits():
    jobs = launcher.validate_jobs({'jobs': [dict(name='first', model='target_interaction',
                                               controls={'attention': False}, hidden_dim=64),
                                          dict(name='second', model='coarse_to_fine', seed=8, epochs=5)]},
                                  limit_train_plays=16, limit_val_plays=8)
    assert jobs[0].seed == 0 and jobs[0].epochs == 120 and jobs[0].hidden_dim == 64
    assert jobs[1].epochs == 5 and jobs[1].hidden_dim == 128
    assert jobs[0].limit_train_plays == 16 and jobs[1].limit_val_plays == 8


@pytest.mark.parametrize('plan', [[], {}, [dict(name='../escape', model='champion')],
                                 [dict(name='job', model='missing')], [dict(name='job', model=[])],
                                 [dict(name='job', model='champion', seed=-1)],
                                 [dict(name='job', model='champion', seed=2**32)],
                                 [dict(name='job', model='champion', epochs=True)],
                                 [dict(name='job', model='champion', hidden_dim=0)],
                                 [dict(name='job', model='champion', controls=[])],
                                 [dict(name='job', model='champion', controls={'bad': float('nan')})],
                                 [dict(name='job', model='champion', retry=True)],
                                 [dict(name='job', model='champion')] * 2])
def test_invalid_plans_fail_early(plan):
    with pytest.raises(ValueError):
        launcher.validate_jobs(plan)


def test_runtime_environment_inherits_secrets_but_saved_environment_does_not(job):
    inherited = {'HTTPS_PROXY': 'secret-proxy', 'API_TOKEN': 'secret-token',
                 'COOKIE': 'secret-cookie', 'PYTHONHASHSEED': '99', 'PATH': '/bin'}
    runtime, saved = launcher.training_environment(job, 2, 4, inherited)
    assert runtime['API_TOKEN'] == 'secret-token' and runtime['HTTPS_PROXY'] == 'secret-proxy'
    assert set(saved) == set(launcher.TRAINING_ENVIRONMENT)
    assert saved == dict(CUDA_VISIBLE_DEVICES='2', PYTHONHASHSEED='3',
                         CUBLAS_WORKSPACE_CONFIG=':4096:8', OPENBLAS_NUM_THREADS='1',
                         OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    assert 'secret' not in json.dumps(saved)
    assert inherited['PYTHONHASHSEED'] == '99'


def test_gpu_selection_excludes_busy_and_reserved_devices():
    devices = [launcher.GPU(0, 'gpu0', 4096, 10), launcher.GPU(1, 'gpu1', 4097, 0),
               launcher.GPU(2, 'gpu2', 0, 11), launcher.GPU(3, 'gpu3', 0, 0)]
    assert launcher.available_gpu(devices, {0, 1, 2, 3}, {3}).index == 0
    assert launcher.available_gpu(devices, {0, 1, 2}, {0}) is None
    assert launcher.available_gpu(devices, {3}, set()).index == 3


def test_resume_adopts_only_matching_command_and_process_identity(job, launch_record):
    _, record = launch_record
    process = launcher.Process(42, 100.0, tuple(record['command']))
    state, actual = launcher.resume_job(job, Path(record['output']), record, [process],
                                        dict(pid=42, created=100.0))
    assert state == 'running' and actual == process
    with pytest.raises(ValueError, match='identity'):
        launcher.resume_job(job, Path(record['output']), record, [process], dict(pid=42, created=99.0))
    changed = launcher.Process(42, 100.0, tuple(record['command'] + ['--extra']))
    with pytest.raises(ValueError, match='different command'):
        launcher.resume_job(job, Path(record['output']), record, [changed])
    with pytest.raises(ValueError, match='Multiple processes'):
        launcher.resume_job(job, Path(record['output']), record, [process, process])
    with pytest.raises(ValueError, match='no immutable'):
        launcher.resume_job(job, Path(record['output']), None, [process])


def test_resume_uses_recorded_master_identity_despite_forked_worker_argv(job, launch_record):
    _, record = launch_record
    command = tuple(record['command'])
    master = launcher.Process(42, 100.0, command, parent_pid=1)
    worker_one = launcher.Process(43, 101.0, command, parent_pid=42)
    worker_two = launcher.Process(44, 102.0, command, parent_pid=42)
    # Workers may precede the trainer in the process inventory.
    processes = [worker_two, worker_one, master]
    identity = dict(pid=42, created=100.0)
    assert launcher.resume_job(job, Path(record['output']), record, processes, identity) == ('running', master)
    # The spawn/identity-write interruption window can also recover the one
    # provable ancestor without adopting either inherited-command worker.
    assert launcher.matching_process(record, processes) == master


def test_resume_traces_worker_ancestry_and_rejects_unrelated_master(launch_record):
    _, record = launch_record
    command = tuple(record['command'])
    master = launcher.Process(42, 100.0, command, parent_pid=1)
    helper = launcher.Process(43, 101.0, ('worker-helper',), parent_pid=42)
    worker = launcher.Process(44, 102.0, command, parent_pid=43)
    identity = dict(pid=42, created=100.0)
    assert launcher.matching_process(record, [worker, helper, master], identity) == master
    unrelated = launcher.Process(50, 103.0, command, parent_pid=1)
    for recorded_identity in (identity, None):
        with pytest.raises(ValueError, match='unrelated masters'):
            launcher.matching_process(record, [worker, helper, unrelated, master], recorded_identity)
    changed = launcher.Process(50, 103.0, command + ('--extra',), parent_pid=1)
    with pytest.raises(ValueError, match='different command'):
        launcher.matching_process(record, [worker, helper, changed, master], identity)


def test_resume_never_adopts_orphan_worker_or_reused_parent_pid(launch_record):
    _, record = launch_record
    command = tuple(record['command'])
    identity = dict(pid=42, created=100.0)
    worker = launcher.Process(43, 101.0, command, parent_pid=42)
    with pytest.raises(ValueError, match='identity is absent'):
        launcher.matching_process(record, [worker], identity)
    reused_master = launcher.Process(42, 102.0, command, parent_pid=1)
    with pytest.raises(ValueError, match='identity changed'):
        launcher.matching_process(record, [worker, reused_master], identity)
    with pytest.raises(ValueError, match='unrelated masters'):
        launcher.matching_process(record, [worker, reused_master])


def test_process_inventory_records_psutil_parent_pid(monkeypatch, launch_record):
    _, record = launch_record
    infos = [dict(pid=42, ppid=1, create_time=100.0, cmdline=record['command'], status='running'),
             dict(pid=43, ppid=42, create_time=101.0, cmdline=record['command'], status='sleeping')]

    class Snapshot:
        def __init__(self, info):
            self.info = info

    def processes(attributes):
        assert 'ppid' in attributes
        return [Snapshot(info) for info in infos]

    monkeypatch.setattr(launcher.psutil, 'process_iter', processes)
    inventory = launcher.process_inventory()
    assert inventory[1].parent_pid == inventory[0].pid
    assert launcher.matching_process(record, inventory, dict(pid=42, created=100.0)) == inventory[0]


def test_resume_does_not_restart_abandoned_jobs(job, launch_record):
    _, record = launch_record
    output = Path(record['output'])
    assert launcher.resume_job(job, output, None, []) == ('pending', None)
    assert launcher.resume_job(job, output, record, []) == ('failed', None)
    output.mkdir(parents=True)
    assert launcher.resume_job(job, output, None, []) == ('failed', None)


def test_resume_completed_job_is_read_only_and_live_finisher_stays_reserved(job, launch_record):
    _, record = launch_record
    output = Path(record['output'])
    _completed(output, job, record)
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    assert launcher.resume_job(job, output, record, []) == ('complete', None)
    process = launcher.Process(42, 100.0, tuple(record['command']))
    assert launcher.resume_job(job, output, record, [process]) == ('running', process)
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    (output / 'best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        launcher.resume_job(job, output, record, [])


def test_resume_refuses_changed_plan_environment_and_source(job, launch_record):
    plan, record = launch_record
    launcher.validate_record(record, plan, job, Path(record['output']))
    for changed in [dict(record, command=record['command'] + ['--extra']),
                    dict(record, model_source_sha256={}),
                    dict(record, environment={**record['environment'], 'API_TOKEN': 'secret'})]:
        with pytest.raises(ValueError):
            launcher.validate_record(changed, plan, job, Path(record['output']))


def test_resume_cannot_double_assign_gpu(launch_record):
    _, record = launch_record
    active, records = {}, {}
    process = launcher.Process(42, 100.0, tuple(record['command']))
    launcher.reserve_process(active, records, 'first', process, record)
    with pytest.raises(ValueError, match='GPU'):
        launcher.reserve_process(active, records, 'second', process, record)
    assert list(active) == ['first']


def test_progress_reports_epoch_eta_error_and_stale_status(tmp_path):
    output = tmp_path / 'run'
    output.mkdir()
    status = output / 'status.json'
    launcher.write_json(status, {'state': 'running', 'pass': 7, 'estimated_remaining_seconds': 100})
    os.utime(status, (1000, 1000))
    log = tmp_path / 'job.log'
    log.write_text('Traceback (most recent call last):\nRuntimeError: deliberate failure\n'
                   '{"event":"training_progress","pass":8,"batch":3,"total_batches":10}\n')
    progress = launcher.progress_snapshot(output, log, 900, 600, now=1701)
    assert progress['epoch'] == 8 and progress['eta_seconds'] == 100
    assert progress['batch'] == 3 and progress['alerts']
    assert any('RuntimeError' in error for error in progress['errors'])
    assert not launcher.progress_snapshot(output, log, 900, 600, now=1100)['alerts']


def test_missing_model_and_changed_cache_fail_without_gpu_queries(tmp_path, job):
    trainer, cache = tmp_path / 'trainer.py', tmp_path / 'cache'
    trainer.write_text('pass\n')
    cache.mkdir()
    with pytest.raises(ValueError, match='Missing model'):
        launcher.validate_assets([job], cache, trainer, tmp_path)
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src/nfl_champion.py').write_text('class ChampionModel:\n    pass\n')
    (cache / 'data.pkl').write_bytes(b'cache')
    launcher.write_json(cache / 'manifest.json', {'cache_sha256': launcher.digest(cache / 'data.pkl')})
    launcher.validate_assets([job], cache, trainer, tmp_path)
    hashes = launcher.model_source_hashes([job], tmp_path)
    (tmp_path / 'src/nfl_champion.py').write_text('class ChampionModel:\n    changed = True\n')
    assert launcher.model_source_hashes([job], tmp_path) != hashes
    (cache / 'data.pkl').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        launcher.validate_assets([job], cache, trainer, tmp_path)


def test_paths_cannot_escape_workspace(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'escape').symlink_to(tmp_path)
    assert launcher.workspace_path('inside', workspace) == workspace / 'inside'
    with pytest.raises(ValueError, match='workspace'):
        launcher.workspace_path('../outside', workspace)
    with pytest.raises(ValueError, match='workspace'):
        launcher.workspace_path('escape/outside', workspace)


def test_launch_loop_refreshes_gpu_inventory_and_finishes_independent_jobs(tmp_path, monkeypatch, capsys):
    workspace = tmp_path
    (workspace / 'scripts').mkdir()
    (workspace / 'scripts/train_leading.py').write_text('pass\n')
    (workspace / '.venv-neural/bin').mkdir(parents=True)
    (workspace / '.venv-neural/bin/python').write_text('fake interpreter')
    plan_path = workspace / 'input.json'
    rows = [dict(name=name, model='champion') for name in ('first', 'second', 'third')]
    launcher.write_json(plan_path, rows)
    jobs = {job.name: job for job in launcher.validate_jobs(rows)}
    root = workspace / 'launcher'
    original_path = launcher.workspace_path
    monkeypatch.setattr(launcher, 'WORKSPACE', workspace)
    monkeypatch.setattr(launcher, 'workspace_path', lambda path: original_path(path, workspace))
    monkeypatch.setattr(launcher, 'validate_assets', lambda *args: 'cache-hash')
    monkeypatch.setattr(launcher, 'model_source_hashes', lambda *args: {'src/nfl_champion.py': 'hash'})
    monkeypatch.setattr(launcher, 'process_inventory', lambda: [])
    monkeypatch.setattr(launcher.psutil, 'Process', lambda pid: type('Identity', (), {'create_time': lambda self: 1000.0})())
    monkeypatch.setattr(launcher.time, 'sleep', lambda seconds: None)
    monkeypatch.setenv('API_TOKEN', 'must-not-be-recorded')
    events = []

    def inventory():
        events.append('query')
        # The second immediate scheduling query sees another user's busy GPU.
        busy = 99 if events == ['query', 'first', 'query'] else 0
        return [launcher.GPU(0, 'gpu0', 0, 0), launcher.GPU(1, 'gpu1', 0, busy)]

    class Child:
        def __init__(self, command, **kwargs):
            output = Path(launcher.command_option(command, '--output'))
            self.name, self.output = output.name, output
            self.pid = 100 + len(events)
            events.append(self.name)
            assert kwargs['env']['API_TOKEN'] == 'must-not-be-recorded'
            assert kwargs['start_new_session'] is True
            self.finished = False

        def poll(self):
            if not self.finished:
                self.finished = True
                if self.name != 'first':
                    record = launcher.read_json(root / 'jobs' / (self.name + '.json'))
                    _completed(self.output, jobs[self.name], record)
            return 1 if self.name == 'first' else 0

    monkeypatch.setattr(launcher, 'query_gpus', inventory)
    monkeypatch.setattr(launcher.subprocess, 'Popen', Child)
    args = launcher.parser().parse_args(['--plan', str(plan_path), '--root', str(root),
                                        '--parallel', '2', '--gpus', '0', '1', '--poll-interval', '0.001'])
    assert launcher.run(args) == 1
    assert events[:3] == ['query', 'first', 'query']
    assert all(events[events.index(name) - 1] == 'query' for name in jobs)
    state = launcher.read_json(root / 'state.json')['jobs']
    assert state['first']['state'] == 'failed'
    assert state['second']['state'] == state['third']['state'] == 'complete'
    records = [launcher.read_json(root / 'jobs' / (name + '.json')) for name in jobs]
    assert records[1]['gpu'] != records[2]['gpu']
    assert all('must-not-be-recorded' not in json.dumps(record) for record in records)
    # Resume preserves the failed launch and never calls Popen for it again.
    before = list(events)
    args.resume = True
    assert launcher.run(args) == 1
    assert events == before
    assert 'must-not-be-recorded' not in capsys.readouterr().out
