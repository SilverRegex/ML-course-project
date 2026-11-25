"""Pure scheduling/evidence checks; no actual child, GPU or remote connection."""

from copy import deepcopy

import pytest

import run_next_iteration_after_current as gate


def plan():
    return {'jobs': [dict(name='champion', model='champion', loss='temporal_huber',
                         controls={}, hidden_dim=256, seed=0, epochs=120, precision='float32'),
                     dict(name='parallel', model='parallel_relations', loss='temporal_huber',
                          controls={'relation_mode': 'dynamic'}, hidden_dim=256, seed=0,
                          epochs=120, precision='float32')]}


def test_preflight_preserves_every_family_and_control_without_mutating_full_plan():
    original = plan()
    before = deepcopy(original)
    short = gate.preflight_plan(original)
    assert original == before
    for full, job in zip(original['jobs'], short['jobs'], strict=True):
        assert job['name'] == 'preflight_' + full['name']
        assert job['controls'] == full['controls']
        assert job['epochs'] == 2 and job['limit_train_plays'] == 128 and job['limit_val_plays'] == 32
        assert job['min_free_mib'] == 8192
        assert job['ema_start'] == 0 and job['ema_decay'] == .9


@pytest.mark.parametrize('state', ['running', 'pending', 'complete'])
def test_queue_preserves_complete_names_and_reports_counts(state):
    counts = gate.queue_counts({'jobs': {'a': {'state': 'complete'}, 'b': {'state': state}}}, ['a', 'b'])
    assert sum(counts.values()) == 2
    assert counts[state] >= 1


@pytest.mark.parametrize('jobs', [{}, {'a': {'state': 'complete'}},
                                 {'a': {'state': 'complete'}, 'b': {'state': 'unknown'}}])
def test_absent_and_malformed_queue_cannot_be_success(jobs):
    with pytest.raises(ValueError):
        gate.queue_counts({'jobs': jobs}, ['a', 'b'])


def test_failed_predecessor_prevents_any_promotion():
    with pytest.raises(RuntimeError, match='resolve explicitly: b'):
        gate.queue_counts({'jobs': {'a': {'state': 'complete'}, 'b': {'state': 'failed'}}}, ['a', 'b'])


def test_admission_uses_largest_model_family_peak_and_does_not_mutate_plan():
    original = plan()
    profiles = [dict(model='champion', peak_gpu_memory_bytes=2**30),
                dict(model='parallel_relations', peak_gpu_memory_bytes=2 * 2**30),
                dict(model='parallel_relations', peak_gpu_memory_bytes=3 * 2**30)]
    admitted = gate.admitted_plan(original, profiles)
    assert 'min_free_mib' not in original['jobs'][0]
    assert admitted['jobs'][0]['min_free_mib'] == 3072
    assert admitted['jobs'][1]['min_free_mib'] == 5632


@pytest.mark.parametrize('peak', [0, -1, 1.5, True])
def test_invalid_peak_never_admits_jobs(peak):
    with pytest.raises(ValueError):
        gate.admitted_plan(plan(), [dict(model='champion', peak_gpu_memory_bytes=peak)])


def test_unprofiled_family_cannot_enter_full_round():
    with pytest.raises(ValueError, match='No CUDA profile'):
        gate.admitted_plan(plan(), [dict(model='champion', peak_gpu_memory_bytes=2**30)])


def test_distinct_roots_cannot_acquire_same_controller_lock(tmp_path):
    path = tmp_path / 'shared.lock'
    first = gate.acquire_controller_lock(path)
    try:
        with pytest.raises(ValueError, match='Another next-iteration controller'):
            gate.acquire_controller_lock(path)
    finally:
        first.close()
    second = gate.acquire_controller_lock(path)
    second.close()


def test_queue_identity_cannot_accept_another_plan():
    gate.verify_queue_identity({'plan_id': 'fixed'}, {'plan_id': 'fixed'})
    for state, immutable in [({'plan_id': 'wrong'}, {'plan_id': 'fixed'}), ({}, {})]:
        with pytest.raises(ValueError, match='identity'):
            gate.verify_queue_identity(state, immutable)


@pytest.mark.parametrize('field', ['learning_rate', 'optimizer', 'beta_nll_beta',
                                 'auxiliary_nll_weight', 'time_decay', 'ema_decay'])
def test_all_declared_training_fields_must_match_preflight(field):
    job = dict(model='champion', **{field: .5})
    with pytest.raises(ValueError, match='specification mismatch'):
        gate.verify_job_arguments({'model': 'champion', field: .7}, job)
    gate.verify_job_arguments({'model': 'champion', field: .5}, job)


def test_missing_and_changed_pinned_source_closures_fail():
    expected = {'scripts/train_leading.py': 'fixed', 'src/nfl_mean_risk.py': 'risk'}
    for sources in [{}, {'scripts/train_leading.py': 'fixed'},
                    {'scripts/train_leading.py': 'changed', 'src/nfl_mean_risk.py': 'risk'}]:
        with pytest.raises(ValueError, match='source closure'):
            gate.verify_training_sources({'source_sha256': sources}, expected)
    gate.verify_training_sources({'source_sha256': expected}, expected)


@pytest.mark.parametrize('stage', ['failed', 'starting_cuda_preflight', 'next_full_round_running',
                                 'waiting_for_preserved_first_round'])
def test_persistent_unresolved_owner_blocks_replacement_even_after_lock_release(stage):
    with pytest.raises(ValueError, match='prior next-iteration owner is unresolved'):
        gate.require_settled_owner({'stage': stage, 'root': '/old/root'})
    gate.require_settled_owner(None)
    gate.require_settled_owner({'stage': 'next_full_round_complete'})


def test_launcher_command_requires_accepted_cache_before_any_children():
    command = gate.launcher_command('/new/plan.json', '/new/root', 'fixed-cache-hash')
    assert command[command.index('--expected-cache-sha256') + 1] == 'fixed-cache-hash'
