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
    if record:
        sources.update({name: checksum for name, checksum in record.get('training_source_sha256', {}).items()
                        if name.startswith('src/') or name == 'scripts/train_leading.py'})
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


def test_selective_plan_accepts_expected_class_and_rejects_missing_class(tmp_path):
    jobs = launcher.validate_jobs([dict(name='selective_seed0', model='selective')])
    assert jobs[0].model == 'selective' and jobs[0].hidden_dim == 128
    assert launcher.MODELS['selective'] == ('nfl_selective.py', 'SelectiveTrajectoryModel')
    source = tmp_path / 'src'
    source.mkdir()
    model = source / 'nfl_selective.py'
    trainer = tmp_path / 'trainer.py'
    trainer.write_text('pass\n')
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'data.pkl').write_bytes(b'cache')
    checksum = launcher.digest(cache / 'data.pkl')
    launcher.write_json(cache / 'manifest.json', {'cache_sha256': checksum})
    with pytest.raises(ValueError, match='Missing model implementation'):
        launcher.validate_assets(jobs, cache, trainer, tmp_path)
    model.write_text('class OtherTrajectoryModel:\n    pass\n')
    with pytest.raises(ValueError, match='Missing model class SelectiveTrajectoryModel'):
        launcher.validate_assets(jobs, cache, trainer, tmp_path)
    model.write_text('class SelectiveTrajectoryModel:\n    pass\n')
    assert launcher.validate_assets(jobs, cache, trainer, tmp_path) == checksum
    assert launcher.model_source_hashes(jobs, tmp_path) == {'src/nfl_selective.py': launcher.digest(model)}


def test_selective_mapping_does_not_change_original_plan_model_hashes(tmp_path):
    rows = [dict(name=model, model=model)
            for model in ('champion', 'target_interaction', 'spatiotemporal', 'coarse_to_fine')]
    jobs = launcher.validate_jobs(rows)
    source = tmp_path / 'src'
    source.mkdir()
    expected = {}
    for job in jobs:
        filename, class_name = launcher.MODELS[job.model]
        path = source / filename
        path.write_text(f'class {class_name}:\n    pass\n')
        expected['src/' + filename] = launcher.digest(path)
    assert launcher.model_source_hashes(jobs, tmp_path) == expected
    (source / 'nfl_selective.py').write_text('class SelectiveTrajectoryModel:\n    pass\n')
    assert launcher.model_source_hashes(jobs, tmp_path) == expected
    with pytest.raises(ValueError, match='Unknown model'):
        launcher.validate_jobs([dict(name='unknown', model='selective_unknown')])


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
    assert launcher.available_gpu(devices, {0, 1, 2, 3}, {3}, memory_limit=4096).index == 0
    assert launcher.available_gpu(devices, {0, 1, 2}, {0}, memory_limit=4096) is None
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
    monkeypatch.setattr(launcher, 'workspace_path', lambda path, workspace=workspace: original_path(path, workspace))
    monkeypatch.setattr(launcher, 'validate_assets', lambda *args: 'cache-hash')
    monkeypatch.setattr(launcher, 'model_source_hashes', lambda *args: {'src/nfl_champion.py': 'hash'})
    original_hashes = launcher.training_source_hashes
    original_snapshot = launcher.create_source_snapshot
    monkeypatch.setattr(launcher, 'training_source_hashes',
                        lambda trainer, jobs=(): original_hashes(trainer, workspace))
    monkeypatch.setattr(launcher, 'create_source_snapshot',
                        lambda directory, hashes: original_snapshot(directory, hashes, workspace))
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
                                        '--parallel', '2', '--gpus', '0', '1', '--poll-interval', '0.001',
                                        '--idle-seconds', '0', '--min-free-mib', '0'])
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


@pytest.mark.parametrize('name', ['recurrent_delta', 'rope_recurrent', 'dual_auxiliary'])
def test_first_five_model_names_resolve_parent_factory_without_importing(tmp_path, name):
    trainer = tmp_path / 'scripts/train_leading.py'
    trainer.parent.mkdir()
    trainer.write_text(f'raise AssertionError("Do not execute trainer")\n'
                       f'def make_model(name, hidden_dim=128, **controls):\n'
                       f'    if name == "{name}":\n'
                       f'        from nfl_new_method import NewTrajectoryModel\n'
                       f'        return NewTrajectoryModel(hidden_dim=hidden_dim, **controls)\n')
    jobs = launcher.validate_jobs([dict(name='method_seed0', model=name)])
    assert jobs[0].model == name
    assert launcher.model_definition(name, trainer) == ('nfl_new_method.py', 'NewTrajectoryModel')
    absent_name = 'dual_auxiliary' if name != 'dual_auxiliary' else 'recurrent_delta'
    with pytest.raises(ValueError, match='factory entry'):
        launcher.model_definition(absent_name, trainer)


def test_optional_training_settings_validate_and_reach_command(job, launch_record):
    _, record = launch_record
    settings = dict(name='delta_seed4', model='recurrent_delta', seed=4, loss='temporal_huber',
                    optimizer='adamw', ema_decay=0.999, learning_rate=3e-4,
                    transformer_learning_rate=5e-5, scheduler='cosine', minimum_learning_rate=1e-5,
                    weight_decay=1e-4, clip_norm=1.0, huber_delta_yards=0.5, time_decay=0.03, ema_start=30,
                    mean_mse_weight=0.0)
    method = launcher.validate_jobs([settings])[0]
    assert launcher.job_spec(method)['loss'] == 'temporal_huber'
    command = launcher.build_command(method, launch_record[0]['settings'], 2)
    for field in launcher.OPTIONAL_TRAINING_FIELDS:
        expected = str(settings[field]) if field in settings else None
        assert launcher.command_option(command, '--' + field.replace('_', '-')) == expected
    old_command = launcher.build_command(job, launch_record[0]['settings'], 2)
    assert old_command == record['command']
    assert not any(field in launcher.job_spec(job) for field in launcher.OPTIONAL_TRAINING_FIELDS)


@pytest.mark.parametrize('field,value', [('loss', 'huber'), ('loss', True), ('optimizer', 'sgd'),
                                       ('ema_decay', 1.0), ('ema_decay', -0.1),
                                       ('ema_decay', float('nan')), ('learning_rate', 0),
                                       ('learning_rate', float('inf')), ('learning_rate', True),
                                       ('transformer_learning_rate', 0), ('weight_decay', -1),
                                       ('weight_decay', float('inf')), ('clip_norm', 0),
                                       ('scheduler', 'linear'), ('minimum_learning_rate', 0),
                                       ('huber_delta_yards', -1), ('time_decay', -1),
                                       ('time_decay', float('nan')), ('ema_start', -1), ('ema_start', True),
                                       ('mean_mse_weight', -1), ('mean_mse_weight', True),
                                       ('mean_mse_weight', float('nan')), ('mean_mse_weight', float('inf'))])
def test_optional_training_settings_reject_invalid_values(field, value):
    with pytest.raises(ValueError):
        launcher.validate_jobs([dict(name='method', model='champion', **{field: value})])


def test_missing_trainer_loss_flag_is_rejected_before_any_job(tmp_path):
    trainer = tmp_path / 'trainer.py'
    trainer.write_text('import argparse\nparser = argparse.ArgumentParser()\n')
    jobs = launcher.validate_jobs([dict(name='method', model='champion', loss='gaussian')])
    with pytest.raises(ValueError, match='does not yet support --loss'):
        launcher.validate_trainer_options(jobs, trainer)
    trainer.write_text('import argparse\nparser = argparse.ArgumentParser()\nparser.add_argument("--loss")\n')
    launcher.validate_trainer_options(jobs, trainer)


@pytest.mark.parametrize('model,loss,weight', [('probabilistic', 'gaussian', 0),
                                            ('geometric', 'gaussian', 0),
                                            ('path', 'gaussian', 0),
                                            ('champion', 'gaussian', .1)])
def test_placeholder_or_unused_objectives_fail_before_launch(model, loss, weight):
    with pytest.raises(ValueError):
        launcher.validate_jobs([dict(name='invalid', model=model, loss=loss, mean_mse_weight=weight)])


def test_parallel_and_mean_risk_jobs_record_and_forward_explicit_controls(launch_record):
    settings = launch_record[0]['settings']
    rows = [dict(name='parallel', model='parallel_relations', hidden_dim=256,
                 loss='temporal_huber', precision='float32', controls={'refinements': 2}),
            dict(name='beta', model='champion', loss='beta_nll', beta_nll_beta=.5,
                 auxiliary_nll_weight=.8, time_decay=0.),
            dict(name='mse', model='champion', loss='physical_mse_aux', auxiliary_nll_weight=0.)]
    jobs = launcher.validate_jobs(rows)
    for job in jobs:
        command = launcher.build_command(job, settings, 0)
        for field in ('beta_nll_beta', 'auxiliary_nll_weight'):
            actual = launcher.command_option(command, '--' + field.replace('_', '-'))
            assert actual == (str(getattr(job, field)) if getattr(job, field) is not None else None)
    for row in [dict(model='champion', loss='beta_nll', auxiliary_nll_weight=.8),
                dict(model='champion', loss='beta_nll', beta_nll_beta=2., auxiliary_nll_weight=.8),
                dict(model='champion', loss='physical_mse_aux'),
                dict(model='champion', loss='gaussian', auxiliary_nll_weight=.8),
                dict(model='path', loss='physical_mse_aux', auxiliary_nll_weight=.8)]:
        with pytest.raises(ValueError):
            launcher.validate_jobs([dict(name='invalid', **row)])


def test_conditional_encoder_and_risk_loss_dependencies_are_pinned():
    workspace = Path(__file__).resolve().parents[1]
    trainer = workspace / 'scripts/train_leading.py'
    cases = [dict(name='risk', model='champion', loss='beta_nll', beta_nll_beta=.5,
                  auxiliary_nll_weight=.8),
             dict(name='probability', model='probabilistic', loss='physical_mse',
                  controls={'encoder_kind': 'champion'}),
             dict(name='path', model='path', loss='physical_mse', controls={'encoder_kind': 'champion'})]
    jobs = launcher.validate_jobs(cases)
    for job in jobs:
        hashes = launcher.training_source_hashes(trainer, workspace, jobs=[job])
        required = ('src/nfl_mean_risk.py' if job.name == 'risk' else 'src/nfl_champion_context.py')
        assert hashes[required] == launcher.digest(workspace / required)
        assert hashes['src/nfl_champion.py'] == launcher.digest(workspace / 'src/nfl_champion.py')


def test_shared_idle_gpu_free_memory_guard_and_stability_window():
    devices = [launcher.GPU(0, 'gpu0', 43008, 0, 38912, 81920),
               launcher.GPU(1, 'gpu1', 11264, 0, 15000, 26264),
               launcher.GPU(2, 'gpu2', 20480, 43, 61440, 81920)]
    idle = {}
    assert launcher.idle_gpu_candidates(devices, {0, 1, 2}, set(), idle, 30, 100) == set()
    assert launcher.idle_gpu_candidates(devices, {0, 1, 2}, set(), idle, 30, 129) == set()
    assert launcher.idle_gpu_candidates(devices, {0, 1, 2}, set(), idle, 30, 130) == {0}
    gpu = launcher.available_gpu(devices, {0, 1, 2}, set(), min_free_mib=16384)
    assert gpu.index == 0  # Idle sharing is allowed despite 42 GiB in use.
    assert launcher.available_gpu(devices, {0, 1, 2}, set(), memory_limit=4096, min_free_mib=16384) is None
    busy = [launcher.GPU(0, 'gpu0', 43008, 20, 38912, 81920)]
    assert launcher.idle_gpu_candidates(busy, {0}, set(), idle, 30, 131) == set()
    assert launcher.idle_gpu_candidates(devices, {0}, set(), idle, 30, 132) == set()
    assert launcher.idle_gpu_candidates(devices, {0}, set(), idle, 30, 162) == {0}
    assert launcher.idle_gpu_candidates(devices, {0}, {0}, idle, 30, 163) == set()


def test_legacy_plan_resume_preserves_jobs_and_records(job, launch_record):
    plan, record = launch_record
    plan.update(jobs=[launcher.job_spec(job)], gpus=[2], cache_sha256='cache')
    before = json.dumps(plan, sort_keys=True)
    launcher.validate_resume_plan(plan, [job], plan['settings'], 'cache', [2])
    legacy_record = {**record, 'job': launcher.job_spec(job)}
    launcher.validate_record(legacy_record, plan, job, Path(record['output']))
    assert json.dumps(plan, sort_keys=True) == before
    changed = launcher.validate_jobs([{**launcher.job_spec(job), 'loss': 'gaussian'}])
    with pytest.raises(ValueError, match='Resume jobs'):
        launcher.validate_resume_plan(plan, changed, plan['settings'], 'cache', [2])


def test_source_snapshots_preserve_exact_bytes_and_detect_tampering(tmp_path):
    trainer = tmp_path / 'scripts/train_leading.py'
    trainer.parent.mkdir()
    trainer.write_text('from helper import value\nfrom nfl_losses import loss\n')
    helper = trainer.parent / 'helper.py'
    helper.write_text('value = 1\n')
    source = tmp_path / 'src/nfl_losses.py'
    source.parent.mkdir()
    source.write_text('def loss():\n    return 1\n')
    hashes = launcher.training_source_hashes(trainer, tmp_path)
    assert set(hashes) == {'scripts/train_leading.py', 'scripts/helper.py', 'src/nfl_losses.py'}
    snapshot = tmp_path / 'job.source'
    launcher.create_source_snapshot(snapshot, hashes, tmp_path)
    record = dict(source_snapshot=str(snapshot), training_source_sha256=hashes)
    launcher.verify_source_snapshot(record)
    helper.write_text('value = 2\n')
    assert launcher.training_source_hashes(trainer, tmp_path) != hashes
    launcher.verify_source_snapshot(record)  # Original live/completed job is still valid.
    before = {path.relative_to(snapshot): (path.read_bytes(), path.stat().st_mtime_ns)
              for path in snapshot.rglob('*') if path.is_file()}
    launcher.create_source_snapshot(snapshot, hashes, tmp_path)
    after = {path.relative_to(snapshot): (path.read_bytes(), path.stat().st_mtime_ns)
             for path in snapshot.rglob('*') if path.is_file()}
    assert after == before  # Complete orphan reuse never rewrites frozen bytes.
    copied = snapshot / 'scripts/helper.py'
    copied.chmod(0o644)
    copied.write_text('value = 99\n')
    with pytest.raises(ValueError, match='snapshot changed'):
        launcher.verify_source_snapshot(record)


@pytest.mark.parametrize('damage', ['missing_manifest', 'missing_file', 'changed_manifest',
                                  'changed_file', 'extra_file', 'partial_file', 'extra_directory',
                                  'file_symlink', 'directory_symlink'])
def test_orphan_snapshot_reuse_rejects_partial_or_mismatched_without_overwrite(tmp_path, damage):
    workspace = tmp_path / 'workspace'
    source = workspace / 'src/model.py'
    source.parent.mkdir(parents=True)
    source.write_text('class Model:\n    pass\n')
    hashes = {'src/model.py': launcher.digest(source)}
    snapshot = tmp_path / 'job.source'
    launcher.create_source_snapshot(snapshot, hashes, workspace)
    manifest, copied = snapshot / 'manifest.json', snapshot / 'src/model.py'
    if damage == 'missing_manifest':
        manifest.unlink()
    elif damage == 'missing_file':
        copied.unlink()
    elif damage == 'changed_manifest':
        manifest.chmod(0o644)
        manifest.write_text(json.dumps({'src/model.py': 'wrong'}))
    elif damage == 'changed_file':
        copied.chmod(0o644)
        copied.write_text('changed\n')
    elif damage in ('extra_file', 'partial_file'):
        (snapshot / ('extra.py' if damage == 'extra_file' else 'manifest.json.partial')).write_text('partial')
    elif damage == 'extra_directory':
        (snapshot / 'unexpected').mkdir()
    elif damage == 'file_symlink':
        copied.unlink()
        copied.symlink_to(source)
    else:
        moved = tmp_path / 'original.source'
        snapshot.rename(moved)
        snapshot.symlink_to(moved, target_is_directory=True)
    def inventory():
        return {str(path.relative_to(snapshot)): ('symlink', str(path.readlink())) if path.is_symlink()
                else ('file', path.read_bytes()) if path.is_file() else ('dir', None)
                for path in snapshot.rglob('*')}
    before = inventory()
    with pytest.raises((ValueError, OSError)):
        launcher.create_source_snapshot(snapshot, hashes, workspace)
    assert inventory() == before
    assert source.read_text() == 'class Model:\n    pass\n'


def test_completed_job_optional_loss_and_source_provenance_are_checked(job, launch_record):
    _, record = launch_record
    configured = launcher.validate_jobs([{**launcher.job_spec(job), 'model': 'dual_auxiliary', 'loss': 'dual_auxiliary',
                                         'optimizer': 'adamw', 'ema_decay': 0.99, 'learning_rate': 0.001}])[0]
    output = Path(record['output'])
    _completed(output, configured, record)
    assert launcher.completion(output, configured, record)
    result = launcher.read_json(output / 'result.json')
    result['conditions']['arguments']['loss'] = 'gaussian'
    launcher.write_json(output / 'result.json', result)
    with pytest.raises(ValueError, match='field loss'):
        launcher.completion(output, configured, record)


def test_selected_source_closure_allows_unrelated_models_to_land(tmp_path):
    trainer = tmp_path / 'scripts/train_leading.py'
    trainer.parent.mkdir()
    trainer.write_text('from nfl_losses import loss\n'
                       'def make_model(name):\n'
                       '    if name == "rope_recurrent":\n'
                       '        from nfl_rope_recurrent import RoPERecurrentModel\n'
                       '        return RoPERecurrentModel()\n'
                       '    if name == "dual_auxiliary":\n'
                       '        from nfl_dual_auxiliary import DualAuxiliaryModel\n'
                       '        return DualAuxiliaryModel()\n')
    source = tmp_path / 'src'
    source.mkdir()
    (source / 'nfl_losses.py').write_text('def loss():\n    return 0\n')
    (source / 'nfl_champion.py').write_text('class ChampionModel:\n    pass\n')
    jobs = launcher.validate_jobs([dict(name='champion', model='champion')])
    hashes = launcher.training_source_hashes(trainer, tmp_path, jobs)
    assert set(hashes) == {'scripts/train_leading.py', 'src/nfl_losses.py', 'src/nfl_champion.py'}
    (source / 'nfl_dual_auxiliary.py').write_text('class DualAuxiliaryModel:\n    pass\n')
    (source / 'nfl_rope_recurrent.py').write_text('class RoPERecurrentModel:\n    pass\n')
    assert launcher.training_source_hashes(trainer, tmp_path, jobs) == hashes
    assert launcher.model_definition('rope_recurrent', trainer) == ('nfl_rope_recurrent.py', 'RoPERecurrentModel')
    (source / 'nfl_losses.py').write_text('def loss():\n    return 1\n')
    assert launcher.training_source_hashes(trainer, tmp_path, jobs) != hashes


def test_cosine_floor_and_dual_loss_require_compatible_job():
    with pytest.raises(ValueError, match='minimum_learning_rate'):
        launcher.validate_jobs([dict(name='method', model='rope_recurrent', scheduler='cosine',
                                     learning_rate=3e-4, transformer_learning_rate=5e-5,
                                     minimum_learning_rate=1e-4)])
    with pytest.raises(ValueError, match='matching model'):
        launcher.validate_jobs([dict(name='method', model='champion', loss='dual_auxiliary')])


def test_requested_sharing_cli_settings_are_supported():
    args = launcher.parser().parse_args(['--plan', 'plan.json', '--root', 'round', '--parallel', '2',
                                        '--gpus', '4', '5', '--max-memory-mib', '45000',
                                        '--min-free-mib', '20000', '--max-utilization', '10'])
    assert args.parallel == 2 and args.gpus == ['4', '5']
    assert args.max_memory_mib == 45000 and args.min_free_mib == 20000
    assert args.max_utilization == 10 and args.idle_seconds == 30


@pytest.mark.parametrize('precision', ['float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('ns_dtype', [None, 'float32', 'bfloat16'])
def test_precision_muon_and_module_names_are_explicit_trainer_arguments(launch_record, precision, ns_dtype):
    settings = launch_record[0]['settings']
    row = dict(name='hybrid', model='champion', optimizer='muon_adamw', precision=precision,
               learning_rate=0.0003, muon_learning_rate=0.02,
               adamw_module_names=['head.head_mu', 'head.head_var'],
               ns_dtype=ns_dtype, min_free_mib=4096)
    hybrid = launcher.validate_jobs([row])[0]
    command = launcher.build_command(hybrid, settings, 2)
    assert launcher.command_option(command, '--precision') == precision
    assert launcher.command_option(command, '--optimizer') == 'muon_adamw'
    assert launcher.command_option(command, '--muon-learning-rate') == '0.02'
    assert json.loads(launcher.command_option(command, '--adamw-module-names')) == row['adamw_module_names']
    assert launcher.command_option(command, '--ns-dtype') == ns_dtype
    assert '--min-free-mib' not in command
    assert launcher.job_spec(hybrid)['min_free_mib'] == 4096
    assert launcher.job_spec(hybrid)['adamw_module_names'] == row['adamw_module_names']


@pytest.mark.parametrize('field,value', [
    ('precision', 'fp16'), ('precision', True), ('precision', []),
    ('ns_dtype', 'float16'), ('ns_dtype', True),
    ('muon_learning_rate', 0), ('muon_learning_rate', -0.01),
    ('muon_learning_rate', float('nan')), ('muon_learning_rate', float('inf')),
    ('muon_learning_rate', True), ('muon_learning_rate', '0.02'),
    ('adamw_module_names', '["head"]'), ('adamw_module_names', []),
    ('adamw_module_names', ['']), ('adamw_module_names', [' head']),
    ('adamw_module_names', [7]), ('adamw_module_names', [{}]),
    ('adamw_module_names', ['head', 'head']), ('adamw_module_names', {'head': True}),
    ('min_free_mib', -1), ('min_free_mib', True), ('min_free_mib', 1.5),
    ('min_free_mib', '4096'), ('min_free_mib', float('inf')),
])
def test_new_job_options_fail_fast(field, value):
    row = dict(name='invalid', model='champion', optimizer='muon_adamw',
               muon_learning_rate=0.02, adamw_module_names=['head'])
    row[field] = value
    with pytest.raises(ValueError, match=field):
        launcher.validate_jobs([row])


@pytest.mark.parametrize('override', [
    {'muon_learning_rate': None}, {'adamw_module_names': None},
    {'transformer_learning_rate': 5e-5}, {'optimizer': 'adamw'}, {'optimizer': None},
    {'scheduler': 'cosine', 'minimum_learning_rate': 0.03},
])
def test_muon_requires_compatible_explicit_options(override):
    row = dict(name='invalid', model='champion', optimizer='muon_adamw',
               muon_learning_rate=0.02, adamw_module_names=['head'])
    row.update(override)
    with pytest.raises(ValueError):
        launcher.validate_jobs([row])


@pytest.mark.parametrize('field,value', [
    ('precision', 'bfloat16'), ('muon_learning_rate', 0.02),
    ('adamw_module_names', ['head']), ('ns_dtype', 'bfloat16'),
])
def test_new_trainer_flags_must_exist_before_allocation(tmp_path, field, value):
    trainer = tmp_path / 'trainer.py'
    job = launcher.Job(name='explicit', model='champion', **{field: value})
    trainer.write_text('raise AssertionError("Trainer must not execute")\n')
    flag = '--' + field.replace('_', '-')
    with pytest.raises(ValueError, match=flag):
        launcher.validate_trainer_options([job], trainer)
    trainer.write_text(f'raise AssertionError("Trainer must not execute")\nparser.add_argument("{flag}")\n')
    launcher.validate_trainer_options([job], trainer)


def test_per_job_threshold_never_requires_a_trainer_flag(tmp_path):
    trainer = tmp_path / 'trainer.py'
    trainer.write_text('raise AssertionError("Trainer must not execute")\n')
    job = launcher.validate_jobs([dict(name='small', model='champion', min_free_mib=4096)])[0]
    launcher.validate_trainer_options([job], trainer)
    assert launcher.OPTIONAL_SCHEDULING_FIELDS == ('min_free_mib',)
    assert 'min_free_mib' not in launcher.OPTIONAL_TRAINING_FIELDS


def test_legacy_unset_options_preserve_exact_command_and_resume(job, launch_record):
    plan, record = launch_record
    settings = plan['settings']
    expected = [settings['python'], '-u', settings['trainer'], '--model', 'champion',
                '--output', record['output'], '--cache', settings['cache'], '--epochs', '120',
                '--seed', '3', '--batch-size', '64', '--device', 'cuda:0', '--workers', '2',
                '--threads', '4', '--hidden-dim', '128', '--controls', '{}', '--progress-seconds', '15']
    assert launcher.build_command(job, settings, 2) == expected
    assert not set(launcher.OPTIONAL_JOB_FIELDS) & launcher.job_spec(job).keys()
    legacy = {key: value for key, value in asdict(job).items() if key not in launcher.OPTIONAL_JOB_FIELDS}
    assert launcher.normalized_job_spec({**legacy, 'precision': None, 'min_free_mib': None}) == legacy
    plan.update(jobs=[legacy], gpus=[2], cache_sha256='cache')
    record['job'] = legacy
    before = json.dumps(plan, sort_keys=True)
    launcher.validate_resume_plan(plan, [job], settings, 'cache', [2])
    launcher.validate_record(record, plan, job, Path(record['output']))
    assert json.dumps(plan, sort_keys=True) == before
    profiled = launcher.validate_jobs([{**legacy, 'min_free_mib': 4096}])[0]
    with pytest.raises(ValueError, match='Resume jobs'):
        launcher.validate_resume_plan(plan, [profiled], settings, 'cache', [2])


@pytest.mark.parametrize('field,value', [('precision', 'bfloat16'), ('muon_learning_rate', 0.02),
                                       ('adamw_module_names', ['head']), ('ns_dtype', 'float32')])
def test_completed_result_verifies_new_trainer_options(launch_record, field, value):
    _, record = launch_record
    job = launcher.Job(name='champion_seed3', model='champion', seed=3, controls={}, **{field: value})
    output = Path(record['output'])
    _completed(output, job, record)
    assert launcher.completion(output, job, record)
    result = launcher.read_json(output / 'result.json')
    result['conditions']['arguments'].pop(field)
    launcher.write_json(output / 'result.json', result)
    with pytest.raises(ValueError, match='field ' + field):
        launcher.completion(output, job, record)


def test_profiled_thresholds_have_independent_windows_and_allow_busy_compute():
    large, small, fallback = launcher.validate_jobs([
        dict(name='large', model='champion', min_free_mib=20000),
        dict(name='small', model='champion', min_free_mib=4096),
        dict(name='default', model='champion'),
    ])
    devices = [launcher.GPU(0, 'gpu0', 75920, 100, 6000, 81920)]
    windows = {}
    def choose(job, now, devices=devices, reserved=set()):
        return launcher.job_gpu_candidates(job, devices, {0}, reserved, windows,
                                            default_min_free_mib=16384, idle_seconds=30, now=now,
                                            utilization_limit=100)
    assert choose(large, 100) is None
    assert choose(small, 100) is None
    assert choose(large, 129) is None
    assert choose(fallback, 129) is None
    assert choose(small, 130).index == 0
    assert choose(small, 131, reserved={0}) is None
    assert choose(small, 132) is None
    assert choose(small, 162).index == 0
    # Sudden free-memory depletion resets only the applicable threshold window.
    assert choose(small, 163, [launcher.GPU(0, 'gpu0', 78920, 99, 3000, 81920)]) is None
    assert choose(small, 164) is None
    assert choose(small, 194).index == 0
    unknown = [launcher.GPU(0, 'gpu0', 75920, 100)]
    assert choose(small, 200, unknown) is None
    # The original utilization default continues to exclude this busy GPU.
    assert launcher.job_gpu_candidates(small, devices, {0}, set(), {}, default_min_free_mib=16384,
                                        idle_seconds=0, now=200) is None
    # Threshold zero is an explicit override, not a fallback to the global value.
    zero = launcher.validate_jobs([dict(name='zero', model='champion', min_free_mib=0)])[0]
    assert launcher.job_gpu_candidates(zero, unknown, {0}, set(), {}, default_min_free_mib=16384,
                                        idle_seconds=0, now=200, utilization_limit=100).index == 0


def test_busy_sharing_loop_skips_large_waiter_refreshes_and_reserves_one_job_per_gpu(tmp_path, monkeypatch):
    workspace = tmp_path
    (workspace / 'scripts').mkdir()
    (workspace / 'scripts/train_leading.py').write_text('pass\n')
    (workspace / '.venv-neural/bin').mkdir(parents=True)
    (workspace / '.venv-neural/bin/python').write_text('fake interpreter')
    rows = [dict(name='large', model='champion', min_free_mib=20000),
            dict(name='small', model='champion', min_free_mib=4096),
            dict(name='next', model='champion', min_free_mib=4096)]
    plan_path = workspace / 'input.json'
    launcher.write_json(plan_path, rows)
    jobs = {job.name: job for job in launcher.validate_jobs(rows)}
    root = workspace / 'launcher'
    original_path = launcher.workspace_path
    original_hashes = launcher.training_source_hashes
    original_snapshot = launcher.create_source_snapshot
    monkeypatch.setattr(launcher, 'WORKSPACE', workspace)
    monkeypatch.setattr(launcher, 'workspace_path', lambda path, workspace=workspace: original_path(path, workspace))
    monkeypatch.setattr(launcher, 'validate_assets', lambda *args: 'cache-hash')
    monkeypatch.setattr(launcher, 'model_source_hashes', lambda *args: {'src/nfl_champion.py': 'hash'})
    monkeypatch.setattr(launcher, 'training_source_hashes',
                        lambda trainer, jobs=(): original_hashes(trainer, workspace))
    monkeypatch.setattr(launcher, 'create_source_snapshot',
                        lambda directory, hashes: original_snapshot(directory, hashes, workspace))
    monkeypatch.setattr(launcher, 'process_inventory', lambda: [])
    monkeypatch.setattr(launcher.psutil, 'Process',
                        lambda pid: type('Identity', (), {'create_time': lambda self: 1000.0})())
    ticks = iter(range(1000, 10000))
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: next(ticks))
    monkeypatch.setattr(launcher.time, 'sleep', lambda seconds: None)
    events, active = [], {}
    completed = set()

    def inventory():
        events.append('query')
        if 'small' in completed:
            free = (6000, 24000)
        elif 'small' in active:
            free = (2000, 3000)  # Another user's allocation changed since first admission.
        else:
            free = (6000, 3000)
        return [launcher.GPU(index, 'gpu' + str(index), 81920 - memory, 100, memory, 81920)
                for index, memory in enumerate(free)]

    class Child:
        def __init__(self, command, **kwargs):
            self.output = Path(launcher.command_option(command, '--output'))
            self.name, self.pid, self.polls = self.output.name, 100 + len(events), 0
            self.gpu = int(kwargs['env']['CUDA_VISIBLE_DEVICES'])
            assert events[-1] == 'query'
            assert self.gpu not in active.values()
            assert '--min-free-mib' not in command
            active[self.name] = self.gpu
            events.append(self.name)

        def poll(self):
            self.polls += 1
            if self.name == 'small' and self.polls == 1:
                return None
            record = launcher.read_json(root / 'jobs' / (self.name + '.json'))
            _completed(self.output, jobs[self.name], record)
            completed.add(self.name)
            del active[self.name]
            return 0

    monkeypatch.setattr(launcher, 'query_gpus', inventory)
    monkeypatch.setattr(launcher.subprocess, 'Popen', Child)
    args = launcher.parser().parse_args([
        '--plan', str(plan_path), '--root', str(root), '--gpus', '0', '1', '--parallel', '2',
        '--min-free-mib', '16384', '--max-utilization', '100', '--idle-seconds', '0',
        '--poll-interval', '0.001',
    ])
    assert launcher.run(args) == 0
    assert [event for event in events if event != 'query'] == ['small', 'large', 'next']
    records = {name: launcher.read_json(root / 'jobs' / (name + '.json')) for name in jobs}
    assert records['small']['gpu'] == records['next']['gpu'] == 0
    assert records['large']['gpu'] == 1
    assert records['small']['gpu_admission']['free_mib'] == 6000
    assert records['large']['gpu_admission']['min_free_mib'] == 20000
    state = launcher.read_json(root / 'state.json')
    assert all(value['state'] == 'complete' for value in state['jobs'].values())
    assert state['resource_policy']['job_min_free_mib'] == {'large': 20000, 'small': 4096, 'next': 4096}


def test_muon_source_is_pinned_even_when_trainer_import_is_inside_optimizer_factory(tmp_path):
    trainer = tmp_path / 'scripts/train_leading.py'
    trainer.parent.mkdir()
    trainer.write_text('def make_optimizer():\n    from nfl_muon import MuonAdamW\n    return MuonAdamW()\n')
    source = tmp_path / 'src'
    source.mkdir()
    (source / 'nfl_champion.py').write_text('class ChampionModel:\n    pass\n')
    muon = source / 'nfl_muon.py'
    muon.write_text('class MuonAdamW:\n    pass\n')
    ordinary = launcher.validate_jobs([dict(name='ordinary', model='champion')])[0]
    hybrid = launcher.validate_jobs([dict(name='hybrid', model='champion', optimizer='muon_adamw',
                                         muon_learning_rate=0.02, adamw_module_names=['head'])])[0]
    ordinary_hashes = launcher.training_source_hashes(trainer, tmp_path, [ordinary])
    hybrid_hashes = launcher.training_source_hashes(trainer, tmp_path, [hybrid])
    assert 'src/nfl_muon.py' not in ordinary_hashes
    assert hybrid_hashes['src/nfl_muon.py'] == launcher.digest(muon)
    muon.write_text('class MuonAdamW:\n    changed = True\n')
    assert launcher.training_source_hashes(trainer, tmp_path, [ordinary]) == ordinary_hashes
    assert launcher.training_source_hashes(trainer, tmp_path, [hybrid]) != hybrid_hashes
