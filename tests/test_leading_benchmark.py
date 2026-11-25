"""Pure timing/metadata fixtures for the benchmark; no GPU or real model run."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

import benchmark_leading as benchmark


def test_timing_summary_pools_individual_calls_and_reports_sweep_totals():
    # Two unequal-cost plays with two repeats. Per-call quantiles must not be
    # confused with quantiles of each play's average or total sweep time.
    samples = [[0.001, 0.003], [0.010, 0.020]]
    summary = benchmark.timing_summary(samples)
    assert summary['plays'] == 2
    assert summary['repeats'] == 2
    assert summary['measured_calls'] == 4
    assert summary['latency_median_ms'] == pytest.approx(6.5)
    assert summary['latency_p90_ms'] == pytest.approx(17.0)
    assert summary['latency_pooled_mean_ms'] == pytest.approx(8.5)
    assert summary['total_measured_seconds'] == pytest.approx(0.034)
    assert summary['mean_total_per_repeat_seconds'] == pytest.approx(0.017)
    assert summary['total_per_repeat_seconds'] == pytest.approx([0.011, 0.023])


def test_timing_summary_single_call_and_zero_resolution():
    single = benchmark.timing_summary([[0.002]])
    assert single['latency_median_ms'] == single['latency_p90_ms'] == 2.0
    assert single['total_measured_seconds'] == 0.002
    assert benchmark.timing_summary([[0.0]])['latency_pooled_mean_ms'] == 0.0


@pytest.mark.parametrize('values', [[], [[]], [1.0, 2.0], [[-0.1]], [[np.nan]], [[np.inf]]])
def test_invalid_timing_samples_fail_early(values):
    with pytest.raises(ValueError, match='Timing samples'):
        benchmark.timing_summary(values)


@pytest.fixture
def completed(tmp_path):
    directory = tmp_path / 'run'
    directory.mkdir()
    conditions = {'arguments': {'model': 'target_interaction', 'epochs': 120,
                                'hidden_dim': 128, 'controls': {'sparse_pool': True},
                                'limit_train_plays': None, 'limit_val_plays': None},
                  'smoke_only': False, 'parameter_count': 42}
    (directory / 'best.pt').write_bytes(b'fixture checkpoint; never torch.load this file')
    result = {'conditions': conditions, 'best_pass': 87, 'best_rmse_yards': 0.6,
              'checkpoint_sha256': benchmark.digest(directory / 'best.pt')}
    for name, value in (
        ('conditions.json', conditions), ('result.json', result),
        ('status.json', {'state': 'complete', 'pass': 120}),
        ('split.json', {'validation': [{'game_id': '10', 'play_id': '2', 'week': 17}]}),
    ):
        (directory / name).write_text(json.dumps(value))
    return directory


def update_conditions(directory, change):
    conditions = benchmark.read_json(directory / 'conditions.json')
    change(conditions)
    result = benchmark.read_json(directory / 'result.json')
    result['conditions'] = conditions
    (directory / 'conditions.json').write_text(json.dumps(conditions))
    (directory / 'result.json').write_text(json.dumps(result))


def test_completed_run_hashes_and_inputs_are_immutable(completed):
    before = {path.name: path.read_bytes() for path in completed.iterdir()}
    run = benchmark.validate_run(completed)
    assert run['name'] == 'run'
    assert not run['smoke_only']
    assert run['artifact_sha256']['best.pt'] == benchmark.digest(completed / 'best.pt')
    benchmark.verify_run_unchanged(run)
    assert before == {path.name: path.read_bytes() for path in completed.iterdir()}
    (completed / 'status.json').write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        benchmark.verify_run_unchanged(run)


def test_checkpoint_hash_mismatch_is_rejected(completed):
    (completed / 'best.pt').write_bytes(b'replaced checkpoint')
    with pytest.raises(ValueError, match='checksum mismatch'):
        benchmark.validate_run(completed)


def test_missing_result_refuses_even_if_best_exists(completed):
    (completed / 'result.json').unlink()
    with pytest.raises(ValueError, match='completed result.json'):
        benchmark.validate_run(completed, allow_smoke=True)


def test_discovery_does_not_silently_skip_incomplete_runs(completed):
    root = completed.parent
    missing = root / 'unavailable_model'
    missing.mkdir()
    (missing / 'conditions.json').write_text('{}')
    directories = benchmark.discover_runs(root)
    assert directories == sorted([completed, missing])
    with pytest.raises(ValueError, match='completed result.json'):
        [benchmark.validate_run(path) for path in directories]
    assert benchmark.discover_runs(completed) == [completed]


def test_exact_launcher_layout_ignores_jobs_but_rejects_active_target(completed, tmp_path):
    launcher = tmp_path / 'leading_round_20261125'
    runs = launcher / 'runs'
    jobs = launcher / 'jobs'
    jobs.mkdir(parents=True)
    (launcher / 'logs').mkdir()
    (launcher / 'source').mkdir()
    (launcher / 'source' / 'result.json').write_text('{}')
    (launcher / 'plan.json').write_text('{"jobs":[]}')
    (launcher / 'state.json').write_text('{"state":"running"}')
    names = ('champion_common_seed0', 'coarse_to_fine_seed0',
             'spatiotemporal_seed0', 'target_interaction_seed0')
    for name in names:
        (jobs / f'{name}.json').write_text('{"command":["train_leading.py"]}')
    for name in names[:-1]:
        shutil.copytree(completed, runs / name)
    active = runs / names[-1]
    active.mkdir()
    (active / 'conditions.json').write_bytes((completed / 'conditions.json').read_bytes())
    (active / 'best.pt').write_bytes(b'moving selected checkpoint')
    (active / 'status.json').write_text('{"state":"running","pass":100,"total_passes":120}')
    (runs / 'source').mkdir()
    (runs / 'source' / 'conditions.json').write_text('{}')
    (runs / 'unrelated').mkdir()
    (runs / 'unrelated' / 'job.json').write_text('{}')
    discovered = benchmark.discover_runs(launcher)
    assert discovered == sorted(runs / name for name in names)
    assert benchmark.discover_runs(runs) == discovered
    assert all(benchmark.validate_run(path) for path in discovered if path != active)
    with pytest.raises(ValueError, match='target_interaction_seed0.*completed result.json'):
        [benchmark.validate_run(path) for path in discovered]


@pytest.mark.parametrize('marker', ['conditions.json', 'best.pt', 'result.json'])
def test_discovery_requires_a_direct_run_marker_and_never_recurses(tmp_path, marker):
    run = tmp_path / 'run'
    run.mkdir()
    (run / marker).write_text('{}')
    for name in ('jobs', 'source'):
        metadata = tmp_path / name
        metadata.mkdir()
        (metadata / marker).write_text('{}')
    nested = tmp_path / 'unrelated' / 'nested'
    nested.mkdir(parents=True)
    (nested / marker).write_text('{}')
    assert benchmark.discover_runs(tmp_path) == [run]
    assert benchmark.discover_runs(run) == [run]


@pytest.mark.parametrize('status', [dict(state='running', **{'pass': 120}),
                                    dict(state='complete', **{'pass': 119})])
def test_partial_run_status_cannot_be_benchmarked(completed, status):
    (completed / 'status.json').write_text(json.dumps(status))
    with pytest.raises(ValueError, match='complete status'):
        benchmark.validate_run(completed)


def test_conditions_must_agree_with_completed_result(completed):
    conditions = benchmark.read_json(completed / 'conditions.json')
    conditions['arguments']['hidden_dim'] = 64
    (completed / 'conditions.json').write_text(json.dumps(conditions))
    with pytest.raises(ValueError, match='conditions disagree'):
        benchmark.validate_run(completed)


@pytest.mark.parametrize('smoke_field', ['smoke_only', 'limit_train_plays', 'limit_val_plays'])
def test_smoke_requires_explicit_diagnostic_flag(completed, smoke_field):
    def change(value):
        if smoke_field == 'smoke_only':
            value[smoke_field] = True
        else:
            value['arguments'][smoke_field] = 8
    update_conditions(completed, change)
    with pytest.raises(ValueError, match='allow-smoke'):
        benchmark.validate_run(completed)
    assert benchmark.validate_run(completed, allow_smoke=True)['smoke_only']


def test_restored_checkpoint_identity_and_selection_are_checked(completed):
    run = benchmark.validate_run(completed)
    checkpoint = {'state_dict': {'fake_tensor': 'metadata-only fixture'},
                  'conditions': run['conditions'], 'model': 'target_interaction',
                  'hidden_dim': 128, 'controls': {'sparse_pool': True},
                  'epoch': 87, 'rmse_yards': 0.6, 'model_kind': 'ema'}
    benchmark.validate_checkpoint(checkpoint, run)
    for field, value in [('model', 'champion'), ('hidden_dim', 64), ('controls', {}),
                         ('epoch', 120), ('rmse_yards', 0.7), ('model_kind', 'unknown'),
                         ('state_dict', None), ('conditions', {})]:
        changed = deepcopy(checkpoint)
        changed[field] = value
        with pytest.raises(ValueError):
            benchmark.validate_checkpoint(changed, run)


def test_source_check_excludes_other_models_but_requires_selected_and_shared_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, 'ROOT', tmp_path)
    names = ['scripts/train_leading.py', 'src/nfl_leading_dataset.py',
             'src/nfl_reference_predict.py', 'src/nfl_target_interaction.py',
             'src/nfl_coarse_to_fine.py']
    hashes = {}
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('frozen fixture source')
        hashes[name] = benchmark.digest(path)
    run = {'directory': str(tmp_path / 'completed'),
           'arguments': {'model': 'target_interaction'},
           'conditions': {'source_sha256': hashes}}
    (tmp_path / 'src/nfl_coarse_to_fine.py').write_text('unrelated model updated')
    benchmark.verify_sources(run)
    (tmp_path / 'src/nfl_target_interaction.py').write_text('selected model updated')
    with pytest.raises(ValueError, match='Restored source differs'):
        benchmark.verify_sources(run)
    del hashes['src/nfl_leading_dataset.py']
    with pytest.raises(ValueError, match='missing factory/dataset/model'):
        benchmark.verify_sources(run)


@pytest.mark.parametrize('name', ['selective', 'recurrent_delta', 'rope_recurrent', 'dual_auxiliary'])
def test_new_model_names_preserve_completed_checkpoint_metadata_checks(completed, name):
    update_conditions(completed, lambda value: value['arguments'].update(model=name, controls={}))
    run = benchmark.validate_run(completed)
    checkpoint = {'state_dict': {}, 'conditions': run['conditions'],
                  'model': name, 'hidden_dim': 128, 'controls': {},
                  'epoch': 87, 'rmse_yards': 0.6, 'model_kind': 'ema'}
    benchmark.validate_checkpoint(checkpoint, run)
    assert benchmark.MODEL_SOURCES[name] == f'src/nfl_{name}.py'
    assert benchmark.forward_contract(name)['inference_only_equivalence'] is False


def frozen_source_fixture(tmp_path, monkeypatch, model='champion'):
    monkeypatch.setattr(benchmark, 'ROOT', tmp_path)
    directory = tmp_path / 'completed'
    directory.mkdir()
    names = {'scripts/train_leading.py', 'src/nfl_leading_dataset.py',
             'src/nfl_reference_predict.py', benchmark.MODEL_SOURCES[model]}
    names.update(benchmark.MODEL_DEPENDENCIES.get(model, ()))
    hashes = {}
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# original frozen source\n')
        hashes[name] = benchmark.digest(path)
    return {'directory': str(directory), 'arguments': {'model': model},
            'conditions': {'source_sha256': hashes}}


def test_old_run_restores_verified_factory_and_adapter_snapshots_without_trainer_execution(tmp_path, monkeypatch):
    run = frozen_source_fixture(tmp_path, monkeypatch)
    contents = {
        'scripts/train_leading.py': (
            "raise AssertionError('Trainer top-level code must not execute')\n"
            "import nonexistent_training_package\n"
            "def make_model(name, hidden_dim=128, **controls):\n"
            "    return (name, hidden_dim, controls)\n"
        ),
        'src/nfl_leading_dataset.py': (
            "class LeadingPlayDataset:\n"
            "    version = 'recorded adapter'\n"
            "def leading_collate(samples):\n"
            "    return samples[0]\n"
        ),
    }
    for name, content in contents.items():
        current = tmp_path / name
        current.write_text(content)
        run['conditions']['source_sha256'][name] = benchmark.digest(current)
        snapshot = Path(run['directory']) / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(content)
        current.write_text("raise AssertionError('Changed current code must not execute')\n")
    resolved = benchmark.verify_sources(run)
    assert all(resolved[name] == Path(run['directory']) / 'source' / name for name in contents)
    factory = benchmark.load_recorded_factory(run)
    assert factory('champion', hidden_dim=64, example=False) == ('champion', 64, {'example': False})
    adapter = benchmark.load_recorded_adapter(run)
    assert adapter.LeadingPlayDataset.version == 'recorded adapter'
    assert adapter.leading_collate([{'old': True}]) == {'old': True}
    snapshot = Path(run['directory']) / 'source/scripts/train_leading.py'
    snapshot.write_text('def make_model(name): return None\n')
    with pytest.raises(ValueError, match='Restored source differs'):
        benchmark.load_recorded_factory(run)


def test_current_exact_sources_need_no_archived_snapshot(tmp_path, monkeypatch):
    run = frozen_source_fixture(tmp_path, monkeypatch, model='rope_recurrent')
    resolved = benchmark.verify_sources(run)
    assert all(path == tmp_path / name for name, path in resolved.items())


def test_archived_model_and_local_dependency_are_isolated_from_changed_current_code(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    run = frozen_source_fixture(tmp_path, monkeypatch, model='selective')
    contents = {
        'scripts/train_leading.py': (
            "raise AssertionError('Do not execute trainer main')\n"
            "def make_model(name, hidden_dim=128, **controls):\n"
            "    from nfl_selective import SelectiveTrajectoryModel\n"
            "    return SelectiveTrajectoryModel(hidden_dim, **controls)\n"
        ),
        'src/nfl_selective.py': (
            "from nfl_champion import marker\n"
            "from nfl_target_interaction import second_marker\n"
            "class SelectiveTrajectoryModel:\n"
            "    def __init__(self, width, **controls):\n"
            "        self.evidence = (marker, second_marker, width, controls)\n"
        ),
        'src/nfl_champion.py': "marker = 'recorded champion dependency'\n",
        'src/nfl_target_interaction.py': "second_marker = 'recorded entmax dependency'\n",
    }
    global_modules = {}
    for name, content in contents.items():
        current = tmp_path / name
        current.write_text(content)
        run['conditions']['source_sha256'][name] = benchmark.digest(current)
        archived = Path(run['directory']) / 'source' / name
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_text(content)
        current.write_text("raise AssertionError('Unrecorded current model must not execute')\n")
        if name.startswith('src/'):
            module_name = current.stem
            sentinel = ModuleType(module_name)
            monkeypatch.setitem(sys.modules, module_name, sentinel)
            global_modules[module_name] = sentinel
    resolved = benchmark.verify_sources(run)
    assert all(resolved[name] == Path(run['directory']) / 'source' / name for name in contents)
    factory = benchmark.load_recorded_factory(run)
    model = factory('selective', hidden_dim=64, gate=False)
    assert model.evidence == ('recorded champion dependency', 'recorded entmax dependency', 64, {'gate': False})
    assert all(sys.modules[name] is module for name, module in global_modules.items())
    (Path(run['directory']) / 'source/src/nfl_target_interaction.py').write_text('# tampered dependency\n')
    with pytest.raises(ValueError, match='Restored source differs'):
        benchmark.verify_sources(run)


def test_selective_import_dependencies_cannot_be_treated_as_unrelated_models(tmp_path, monkeypatch):
    run = frozen_source_fixture(tmp_path, monkeypatch, model='selective')
    benchmark.verify_sources(run)
    (tmp_path / 'src/nfl_target_interaction.py').write_text('# changed entmax dependency\n')
    with pytest.raises(ValueError, match='src/nfl_target_interaction.py'):
        benchmark.verify_sources(run)
    del run['conditions']['source_sha256']['src/nfl_champion.py']
    with pytest.raises(ValueError, match='missing factory/dataset/model'):
        benchmark.verify_sources(run)


@pytest.mark.parametrize('best_pass', [True, 0, 121])
def test_invalid_selection_pass_rejected(completed, best_pass):
    result = benchmark.read_json(completed / 'result.json')
    result['best_pass'] = best_pass
    (completed / 'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):
        benchmark.validate_run(completed)


def test_numeric_play_selection_is_sorted_stable_and_score_independent():
    frame = pd.DataFrame({'game_id': ['20', '10', '10'], 'play_id': ['1', '10', '2'],
                          'game_play_id': ['20_1', '10_10', '10_2'], 'week': [18, 17, 17]})
    original = frame.copy()
    selected = benchmark.select_validation(frame, 2)
    assert selected.game_play_id.tolist() == ['10_2', '10_10']
    pd.testing.assert_frame_equal(selected, benchmark.select_validation(frame.iloc[::-1], 2))
    pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match='only 3'):
        benchmark.select_validation(frame, 4)
    frame.loc[0, 'week'] = 16
    with pytest.raises(ValueError, match='weeks 17..18'):
        benchmark.select_validation(frame, 2)


def test_stationary_placeholders_ignore_every_future_coordinate():
    frame = pd.DataFrame({'game_play_id': ['play']})
    history = np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6)
    data = {'play': {'i_data': history, 'i_info_df': pd.DataFrame(),
                     'ball_land_xy': np.array([20.0, 10.0]), 'passer_xy': history[2, :, :2],
                     'receiver_xy': history[1, :, :2],
                     'o_data': np.full((2, 5, 2), np.nan),
                     'o_df': pd.DataFrame({'x': [np.inf], 'original_x': [np.nan]})}}
    sanitized = benchmark.stationary_data(frame, data)['play']
    expected = np.repeat(history[:2, -1:, :2], 5, axis=1)
    np.testing.assert_array_equal(sanitized['o_data'], expected)
    np.testing.assert_array_equal(sanitized['o_df'].to_numpy(), expected.reshape(-1, 2))
    assert list(sanitized['o_df'].columns) == ['x', 'y']
    assert np.isnan(data['play']['o_data']).all()


def test_input_allowlist_cannot_pass_labels_masks_or_indexes():
    sample = {name: object() for name in benchmark.MODEL_INPUTS}
    sample.update(target=object(), auxiliary_target=object(), target_mask=object(),
                  auxiliary_mask=object(), index=object(), original_future=object())
    inputs = benchmark.inference_inputs(sample)
    assert tuple(inputs) == benchmark.MODEL_INPUTS
    assert all(inputs[name] is sample[name] for name in inputs)
    assert not set(inputs) & {'target', 'auxiliary_target', 'target_mask', 'auxiliary_mask', 'index', 'original_future'}


def test_optional_raw_motion_preserves_old_and_new_adapter_contracts():
    old = {name: object() for name in benchmark.MODEL_INPUTS if name != 'raw_motion'}
    assert tuple(benchmark.inference_inputs(old)) == benchmark.MODEL_INPUTS[:-1]
    raw_motion = object()
    assert benchmark.inference_inputs({**old, 'raw_motion': raw_motion})['raw_motion'] is raw_motion
    old.pop('history_mask')
    with pytest.raises(KeyError, match='history_mask'):
        benchmark.inference_inputs(old)


def test_dual_forward_outputs_check_placeholders_and_dense_tasks():
    import torch

    output = {name: torch.zeros(1, 22, 48, 4 if name.startswith('auxiliary') else 2)
              for name in benchmark.OUTPUT_NAMES}
    output.update({name: torch.zeros(shape) for name, shape in benchmark.DUAL_OUTPUT_SHAPES.items()})
    expected, maximum = benchmark.check_outputs(output, model_name='dual_auxiliary')
    assert maximum == 0.0 and set(expected) == set(output)
    _, difference = benchmark.check_outputs(output, expected, model_name='dual_auxiliary')
    assert difference == 0.0
    changed = dict(output)
    changed['correspondence'] = output['correspondence'].clone()
    changed['correspondence'][0, 0, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match='Nondeterministic repeated evaluation: correspondence'):
        benchmark.check_outputs(changed, expected, model_name='dual_auxiliary')
    changed['correspondence'][0, 0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite benchmark output: correspondence'):
        benchmark.check_outputs(changed, model_name='dual_auxiliary')
    changed = dict(output)
    changed['raw_variance'] = torch.ones_like(output['raw_variance'])
    with pytest.raises(ValueError, match='zero compatibility placeholder'):
        benchmark.check_outputs(changed, model_name='dual_auxiliary')
    with pytest.raises(ValueError, match='declared task tensors'):
        benchmark.check_outputs({name: value for name, value in output.items() if name != 'endpoint'},
                                model_name='dual_auxiliary')
    with pytest.raises(ValueError, match='declared task tensors'):
        benchmark.check_outputs(output, model_name='rope_recurrent')
    contract = benchmark.forward_contract('dual_auxiliary')
    assert contract['extra_outputs'] == list(benchmark.DUAL_OUTPUT_SHAPES)
    assert 'not author/source primary-only' in contract['limitation']


def test_cli_budget_defaults():
    args = benchmark.parser().parse_args(['--root', 'runs', '--output', 'evidence'])
    assert args.plays == 143 and args.repeats == 5 and args.warmup == 2
    assert str(args.cache) == 'data/cache/leading_reference'
    assert args.device == 'cpu'
    assert not args.allow_smoke
    assert benchmark.THREADS == 4
