"""CPU-only incident and admission fixtures for the receiver -> proxy handoff."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location('proxy_handoff', ROOT / 'research/proxy_targets/queue_after_receiver.py')
gate = module_from_spec(spec)
spec.loader.exec_module(gate)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_real_screen_plan_and_measured_admission():
    plan = gate.read_json(ROOT / gate.SPEC)
    jobs = gate.validate_spec(plan, gate.read_json(ROOT / gate.SCREEN))
    assert [j.name for j in jobs] == ['proxy_none', 'proxy_brake', 'proxy_ball_gap']
    preflight = gate.preflight_plan(plan)
    for row, full in zip(preflight['jobs'], jobs, strict=True):
        assert (row['model'], row['controls']) == (full.model, full.controls)
        assert (row['epochs'], row['limit_train_plays'], row['limit_val_plays'], row['ema_start']) == (2, 128, 32, 0)
    profiles = [dict(model=j.model, peak_gpu_memory_bytes=n*2**30) for n, j in enumerate(jobs, 1)]
    full = gate.admitted_plan(plan, profiles)
    assert all(row['min_free_mib'] == 5632 for row in full['jobs'])
    assert all(row['epochs'] == 120 and 'limit_train_plays' not in row for row in full['jobs'])


@pytest.mark.parametrize('problem', ['omitted_single', 'duplicate', 'mixed_tasks', 'zero_weight', 'subset', 'failed_screen'])
def test_spec_refuses_unmatched_or_unscreened_rows(problem):
    plan, screen = gate.read_json(ROOT / gate.SPEC), gate.read_json(ROOT / gate.SCREEN)
    row = plan['jobs'][-1]
    if problem == 'omitted_single':
        plan['jobs'].pop()
    elif problem == 'duplicate':
        row['name'] = 'proxy_none'
    elif problem == 'mixed_tasks':
        row['controls']['proxy'] = ['turn', 'brake']
    elif problem == 'zero_weight':
        row['controls']['proxy_weight'] = 0
    elif problem == 'subset':
        row['limit_train_plays'] = 128
    else:
        screen['results']['brake']['qualifies'] = False
    with pytest.raises(ValueError):
        gate.validate_spec(plan, screen)


def test_claim_prevents_concurrent_and_post_crash_duplicates(tmp_path):
    with pytest.raises(RuntimeError, match='simulated crash'):
        with gate.claim(tmp_path, {'pid': 123}):
            with pytest.raises(BlockingIOError):
                with gate.claim(tmp_path, {'pid': 456}):
                    pytest.fail('second live controller')
            raise RuntimeError('simulated crash after launch intent')
    with pytest.raises(FileExistsError):
        with gate.claim(tmp_path, {'pid': 456}):
            pytest.fail('blind retry')
    assert gate.read_json(tmp_path / 'owner.json') == {'pid': 123}


def test_ancestor_gate_requires_both_queues_and_all_scores(tmp_path, monkeypatch):
    disc, rc = [tmp_path / name / 'out/neural' for name in ('discovery', 'receiver')]
    dplan = {'cache_sha256': gate.CACHE, 'plan_id': gate.DISCOVERY_ID,
             'jobs': [dict(name=f'd{n}') for n in range(18)]}
    dpath = disc / 'discovery_full/plan.json'
    put(dpath, dplan)
    monkeypatch.setattr(gate, 'DISCOVERY_PLAN', gate.digest(dpath))
    pair = gate.read_json(ROOT / 'research/receiver_response/training_plan.json')
    ppath = rc.parents[1] / 'research/receiver_response/training_plan.json'
    put(ppath, pair)
    monkeypatch.setattr(gate, 'RECEIVER_SPEC', gate.digest(ppath))
    names = [r['name'] for r in dplan['jobs']]
    pair_names = [r['name'] for r in pair['jobs']]
    state = dict(plan_id=dplan['plan_id'], jobs={k: {'state': 'complete'} for k in names})
    state_path = dpath.with_name('state.json')
    status = rc / 'receiver_response_ops/status.json'
    scoring = disc / 'discovery_ops/final_scoring/scoring_status.json'
    put(status.with_name('controller_owner.json'), dict(pid=122, plan_sha256=gate.RECEIVER_SPEC,
                                                       predecessor_plan_sha256=gate.DISCOVERY_PLAN))
    put(status, dict(stage='full_running', pid=122))
    put(state_path, state)
    put(scoring, dict(plan_id=gate.DISCOVERY_ID, failed={}, unresolved=[], verified=names))
    assert not gate.ancestors_ready(disc, rc)
    os.utime(status, (0, 0))
    with pytest.raises(RuntimeError, match='Stale receiver'):
        gate.ancestors_ready(disc, rc)
    put(status, dict(stage='complete', pid=122, jobs=pair_names))
    state['jobs'][names[-1]]['state'] = 'running'
    put(state_path, state)
    assert not gate.ancestors_ready(disc, rc)
    state['jobs'][names[-1]]['state'] = 'complete'
    put(state_path, state)
    put(scoring, dict(plan_id=gate.DISCOVERY_ID, failed={}, unresolved=names[-1:], verified=names[:-1]))
    assert not gate.ancestors_ready(disc, rc)
    put(scoring, dict(plan_id=gate.DISCOVERY_ID, failed={}, unresolved=[], verified=names))
    run = rc / 'receiver_response_full'
    schedule = deepcopy(pair)
    schedule.update(plan_id='receiver-id', cache_sha256=gate.CACHE, settings={'root': str(run)})
    for j in schedule['jobs']:
        j['min_free_mib'] = 4608
        put(run / 'jobs' / (j['name'] + '.json'), {})
    put(run / 'plan.json', schedule)
    put(run / 'state.json', dict(plan_id='receiver-id', jobs={k: {'state': 'complete'} for k in pair_names}))
    checked = []
    monkeypatch.setattr(gate.launcher, 'validate_record', lambda *args: None)
    monkeypatch.setattr(gate, 'verify_replay', lambda folder, run, row, commit: checked.append(row['name']))
    assert gate.ancestors_ready(disc, rc) and checked == pair_names + names
    schedule['jobs'][0]['controls']['response_mode'] = 'other'
    put(run / 'plan.json', schedule)
    with pytest.raises(ValueError, match='specification'):
        gate.ancestors_ready(disc, rc)
    put(status, dict(stage='failed', pid=122))
    with pytest.raises(ValueError, match='Receiver owner'):
        gate.ancestors_ready(disc, rc)
    put(dpath, {**dplan, 'plan_id': 'substituted'})
    with pytest.raises(ValueError, match='immutable plan'):
        gate.ancestors_ready(disc, rc)


def test_queue_identity_staleness_and_terminal_failure(tmp_path):
    plan = {'plan_id': 'bound'}
    path = tmp_path / 'state.json'
    put(path, {'plan_id': 'other', 'jobs': {}})
    with pytest.raises(ValueError, match='identity'):
        gate.completed_queue(tmp_path, plan, ['row'])
    put(path, {'plan_id': 'bound', 'jobs': {'row': {'state': 'running'}}})
    os.utime(path, (0, 0))
    with pytest.raises(RuntimeError, match='Stale'):
        gate.completed_queue(tmp_path, plan, ['row'])
    put(path, {'plan_id': 'bound', 'jobs': {'row': {'state': 'failed'}}})
    with pytest.raises(RuntimeError, match='failed'):
        gate.completed_queue(tmp_path, plan, ['row'])


def test_uuid_allowlist_is_enforced_again_at_assignment_and_restored(tmp_path, monkeypatch):
    plan, output = tmp_path / 'plan.json', tmp_path / 'preflight'
    put(plan, gate.preflight_plan(gate.read_json(ROOT / gate.SPEC)))
    monkeypatch.setattr(gate.shutil, 'disk_usage', lambda path: SimpleNamespace(free=20 * 2**30))
    inventories = iter([[(0, 'A'), (1, 'B')], [(0, 'A'), (1, 'B')], [(0, 'B'), (1, 'A')]])
    def query():
        return [SimpleNamespace(index=i, uuid=u) for i, u in next(inventories)]
    monkeypatch.setattr(gate.launcher, 'query_gpus', query)
    monkeypatch.setattr(gate.launcher, 'process_inventory', lambda: [])
    def schedule(args):
        assert args.gpus == ['1'] and args.parallel == 1 and args.expected_cache_sha256 == gate.CACHE
        assert [(d.index, d.uuid) for d in gate.launcher.query_gpus()] == [(1, 'B')]
        gate.launcher.query_gpus()
        pytest.fail('assigned changed UUID')
    monkeypatch.setattr(gate.launcher, 'run', schedule)
    with pytest.raises(ValueError, match='UUID mapping changed'):
        gate.run_launcher(plan, output, ['B'], preflight=True)
    assert gate.launcher.query_gpus is query
    assert gate.read_json(tmp_path / 'preflight_intent.json')['uuid_to_index'] == {'B': 1}


def test_three_jobs_can_use_three_authorized_gpus_after_disk_check(tmp_path, monkeypatch):
    path = tmp_path / 'plan.json'
    put(path, gate.read_json(ROOT / gate.SPEC))
    devices = [SimpleNamespace(index=n, uuid=str(n)) for n in range(4)]
    monkeypatch.setattr(gate.launcher, 'query_gpus', lambda: devices)
    monkeypatch.setattr(gate.shutil, 'disk_usage', lambda path: SimpleNamespace(free=20 * 2**30 - 1))
    with pytest.raises(OSError, match='20 GiB'):
        gate.run_launcher(path, tmp_path / 'full', ['1', '2', '3'], preflight=False)
    assert not (tmp_path / 'full_intent.json').exists()
    monkeypatch.setattr(gate.shutil, 'disk_usage', lambda path: SimpleNamespace(free=20 * 2**30))
    args_seen = []
    monkeypatch.setattr(gate.launcher, 'run', args_seen.append)
    gate.run_launcher(path, tmp_path / 'full', ['0', '1', '2', '3'], preflight=False)
    assert args_seen[0].parallel == 3 and args_seen[0].workers == 2


@pytest.mark.parametrize('proxy,counts,ok', [('none', [0, 0], True), ('brake', [0, 1.5], True),
                                            ('ball_gap', [0, 0], False), ('none', [0, 1], False),
                                            ('brake', [float('nan')], False), ('brake', [-1], False)])
def test_proxy_exposure_is_required_for_singles_and_absent_for_none(tmp_path, proxy, counts, ok):
    (tmp_path / 'epochs.jsonl').write_text('\n'.join(json.dumps({'train_components': {'proxy_count': c}})
                                                     for c in counts))
    if ok:
        assert gate.proxy_exposure(tmp_path, proxy)['passes_with_proxy_labels'] == sum(c > 0 for c in counts)
    else:
        with pytest.raises(ValueError, match='proxy_count'):
            gate.proxy_exposure(tmp_path, proxy)


def test_competing_work_checks_same_host_outputs_and_allows_own_trainers(tmp_path):
    own = gate.RELEASE / 'out/neural/proxy_handoff/full'
    def process(script, option, path, model='champion'):
        return SimpleNamespace(command=['python', '-u', str(tmp_path / script), option, str(path), '--model', model])
    assert gate.competing_discovery([process('train_leading.py', '--output', gate.DISCOVERY / 'runs/champion')], own)
    assert gate.competing_discovery([process('run_leading_experiments.py', '--root', gate.RECEIVER / 'queue')], own)
    assert gate.competing_discovery([process('train_leading.py', '--output', gate.BASE / 'elsewhere', 'discovery_path')], own)
    assert not gate.competing_discovery([process('train_leading.py', '--output', own / 'runs/proxy_none')], own)


@pytest.mark.parametrize('damage', ['prediction', 'checkpoint', 'epoch', 'score', 'state', None])
def test_fixed_final_evidence_must_match_run_and_published_bytes(tmp_path, damage):
    folder, run = tmp_path / 'evaluation-output', tmp_path / 'run'
    evaluation = folder / 'evaluation'
    evaluation.mkdir(parents=True)
    pt = folder / 'final.pt'
    pred = evaluation / 'final_predictions.parquet'
    pt.write_bytes(b'fixed model')
    pred.write_bytes(b'raw keyed predictions')
    put(run / 'training_state/latest.json', dict(sha256='training-state'))
    job = gate.read_json(ROOT / gate.SPEC)['jobs'][0]
    report = dict(model=job['model'], seed=job['seed'], controls=job['controls'], epoch=120,
                  preflight=False, selection='fixed_final_pass', model_kind='ema', training_backend='cuda',
                  evaluation_backend='cpu', training_commit='release', cache_sha256=gate.CACHE,
                  normalization_contract_sha256=gate.NORM, validation_plays=1559, raw_target_rows=62758,
                  checkpoint_sha256=gate.digest(pt), prediction_sha256=gate.digest(pred),
                  source_training_state_sha256='training-state', recorded_final_rmse_yards=.47, replay_rmse_yards=.470001)
    if damage == 'prediction':
        pred.write_bytes(b'corrupt')
    elif damage == 'checkpoint':
        pt.write_bytes(b'other weights')
    elif damage == 'epoch':
        report['epoch'] = 119
    elif damage == 'score':
        report['replay_rmse_yards'] = .471
    elif damage == 'state':
        report['source_training_state_sha256'] = 'other'
    put(evaluation / 'final_evaluation.json', report)
    if damage is None:
        assert gate.verify_replay(folder, run, job, 'release') == report
    else:
        with pytest.raises(ValueError, match='Fixed-pass'):
            gate.verify_replay(folder, run, job, 'release')
