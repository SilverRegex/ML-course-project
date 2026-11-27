"""CPU fixtures for signed curriculum changes and shared-server physical ownership."""
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location('role_ops', ROOT / 'research/role_priority/ops_controller.py')
ops = module_from_spec(spec)
spec.loader.exec_module(ops)


def test_signed_preflight_changes_only_budget_and_last_phase():
    plan = ops.read(ROOT / ops.PLAN)
    assert ops.gates.digest(ROOT / ops.PLAN) == ops.PLAN_HASH
    short = ops.short_plan(plan)
    for full, pre in zip(plan['jobs'], short['jobs'], strict=True):
        expected = dict(full, name='preflight_' + full['name'], epochs=2,
                        ema_start=0, ema_decay=.9, min_free_mib=8192, limit_train_plays=128, limit_val_plays=32)
        if full['name'] == 'role_shared_true_release':
            assert full['true_release_after_pass'] == 90
            expected['true_release_after_pass'] = 1
        assert pre == expected
    assert [j['controls']['mode'] for j in plan['jobs']] == ['shared', 'role', 'shared']


@pytest.mark.parametrize('age,pending,expected', [(20, True, set(range(8))), (20, False, {0,5}), (601, False, None)])
def test_discovery_ownership_and_staleness(age, pending, expected):
    rows = [{'name': str(i)} for i in range(18)]
    plan = dict(jobs=rows, plan_id=ops.gates.DISCOVERY_ID, cache_sha256=ops.gates.CACHE)
    state = dict(plan_id=plan['plan_id'], jobs={r['name']: {'state':'complete'} for r in rows})
    for i in (0,5):
        state['jobs'][str(i)] = {'state': 'running', 'gpu': i}
    if pending:
        state['jobs']['8'] = {'state':'pending'}
    if expected is None:
        with pytest.raises(RuntimeError, match='Stale'):
            ops.discovery_reserved(state,plan,age,range(8))
    else:
        assert ops.discovery_reserved(state,plan,age,range(8)) == expected
        state['jobs']['0']['gpu'] = 5
        if not pending:
            with pytest.raises(ValueError, match='Ambiguous'):
                ops.discovery_reserved(state,plan,age,range(8))


def test_receiver_reservation_binds_schedule_identity_and_uuids(tmp_path, monkeypatch):
    receiver = tmp_path / 'rc/out/neural'
    rc = receiver / 'receiver_response_ops'
    rc.mkdir(parents=True)
    monkeypatch.setattr(ops, 'RC', rc)
    monkeypatch.setattr(ops.gates, 'RECEIVER', receiver)
    def write(path, data):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data))
    write(rc/'controller_owner.json', dict(pid=15, plan_sha256=ops.gates.RECEIVER_SPEC,predecessor_plan_sha256=ops.gates.DISCOVERY_PLAN))
    write(rc/'status.json', dict(pid=15,stage='full_running'))
    roster = {1:'A',3:'B',4:'C'}
    assert ops.receiver_pins(roster) is None
    pair = ops.read(ROOT/'research/receiver_response/training_plan.json')
    write(receiver.parents[1]/'research/receiver_response/training_plan.json',pair)
    plan = dict(jobs=[ops.launcher.job_spec(j) for j in ops.launcher.validate_jobs(ops.preflight_plan(pair))],
                gpus=[1,3],settings={'root':str(receiver/'receiver_response_preflight')},cache_sha256=ops.gates.CACHE)
    write(receiver/'receiver_response_preflight/plan.json',plan)
    write(rc/'preflight_intent.json',{'devices': {1:'A',3:'B'}})
    assert ops.receiver_pins(roster) == {1:'A',3:'B'}
    write(rc/'preflight_intent.json',{'devices': {1:'C',3:'B'}})
    with pytest.raises(ValueError,match='UUIDs'):
        ops.receiver_pins(roster)


def test_role_process_visible_to_actual_frozen_proxy_gate():
    command = ['/venv/python','-u',str(ops.OPS/'ops_controller.py'),str(ops.RELEASE/'scripts/run_leading_experiments.py'),
               '--root',str(ops.OPS)]
    assert ops.gates.competing_discovery([SimpleNamespace(command=command)], ops.PX/'full')


def test_curriculum_logs_prove_boundary():
    rows=[{'pass':1,'training_frame_shift_rate':.675},{'pass':2,'training_frame_shift_rate':0.}]
    ops.confirm_curriculum(rows,1)
    with pytest.raises(ValueError):
        ops.confirm_curriculum(rows,90)
    rows[0]['training_frame_shift_rate'] = 0
    with pytest.raises(ValueError):
        ops.confirm_curriculum(rows,1)
