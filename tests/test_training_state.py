"""Exact CPU continuation of optimizer, EMA, schedule and all data RNGs."""

import copy
import json
import random

import numpy as np
import pytest
import torch
from pathlib import Path

from nfl_training_state import capture_rng, restore_rng, save_training_state, load_training_state, restore_training_state
import train_champion_reference as reference_runner

# The reference runner intentionally defers torch import until its CLI starts.
# Match train_leading's explicit dependency injection for these isolated tests.
reference_runner.torch = torch
ReferenceEma = reference_runner.ReferenceEma


def tree_equal(first, second):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            tree_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for one, two in zip(first, second, strict=True):
            tree_equal(one, two)
    else:
        assert first == second


def setup():
    torch.manual_seed(3)
    random.seed(7)
    np.random.seed(11)
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 2))
    optimizer = torch.optim.RAdam(model.parameters(), lr=.01, decoupled_weight_decay=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    return model, optimizer, scheduler, scaler, ReferenceEma(model, .9), torch.Generator().manual_seed(13)


def update(objects):
    model, optimizer, scheduler, _, ema, generator = objects
    order = torch.randperm(12, generator=generator)
    sample = torch.randn(12, 3) + random.random() + float(np.random.normal())
    optimizer.zero_grad()
    model(sample[order]).square().mean().backward()
    optimizer.step()
    ema.update(model)
    scheduler.step()
    return order, sample


def save(directory, objects, completed_pass=2, selection=None):
    model, optimizer, scheduler, scaler, ema, generator = objects
    return save_training_state(directory, identity={'cache': 'verified', 'recipe': 'same'}, model=model,
                               optimizer=optimizer, scheduler=scheduler, scaler=scaler, ema=ema,
                               generator=generator, completed_pass=completed_pass, best_pass=1,
                               best_score=.7, elapsed_seconds=12., selection=selection)


def selected_artifacts(directory, pass_index):
    selected = directory / 'selected' / f'pass_{pass_index:06d}'
    selected.mkdir(parents=True)
    result = {}
    for name in ('best.pt', 'validation_predictions.parquet'):
        path = selected / name
        path.write_bytes(f'{pass_index}:{name}'.encode())
        from nfl_training_state import file_hash
        result[name] = {'file': str(path.relative_to(directory)), 'sha256': file_hash(path)}
    return result


def test_selection_retention_prunes_only_older_complete_unreferenced(tmp_path):
    objects = setup()
    selected_artifacts(tmp_path, 1)
    referenced = selected_artifacts(tmp_path, 2)
    selected_artifacts(tmp_path, 3)
    selected_artifacts(tmp_path, 5)  # Current pass is retained even if unreferenced.
    selected_artifacts(tmp_path, 6)  # Future/in-flight pass.
    partial = tmp_path / 'selected/pass_000004'
    partial.mkdir()
    (partial / 'best.pt.partial').write_bytes(b'not committed')
    unknown = tmp_path / 'selected/staging'
    unknown.mkdir()
    (unknown / 'work').write_bytes(b'in-flight')
    save(tmp_path, objects, completed_pass=5, selection=referenced)
    assert not (tmp_path / 'selected/pass_000001').exists()
    assert not (tmp_path / 'selected/pass_000003').exists()
    for name in ('pass_000002', 'pass_000004', 'pass_000005', 'pass_000006', 'staging'):
        assert (tmp_path / 'selected' / name).exists(), name
    payload = load_training_state(tmp_path / 'latest.json', {'cache': 'verified', 'recipe': 'same'})
    assert payload['selection'] == referenced
    for record in referenced.values():
        assert (tmp_path / record['file']).is_file()


def test_selection_retention_remains_bounded_across_new_best_commits(tmp_path):
    objects = setup()
    for pass_index in range(1, 5):
        selection = selected_artifacts(tmp_path, pass_index)
        save(tmp_path, objects, completed_pass=pass_index, selection=selection)
        assert [path.name for path in (tmp_path / 'selected').iterdir()] == [f'pass_{pass_index:06d}']
    assert [path.name for path in tmp_path.glob('pass_*.pt')] == ['pass_000004.pt']


def test_selection_pointer_failure_preserves_old_state_and_all_artifacts(tmp_path, monkeypatch):
    objects = setup()
    first_selection = selected_artifacts(tmp_path, 1)
    first = save(tmp_path, objects, completed_pass=1, selection=first_selection)
    second_selection = selected_artifacts(tmp_path, 2)
    pointer = tmp_path / 'latest.json'
    old_pointer = pointer.read_bytes()
    old_artifacts = {path: path.read_bytes() for path in (tmp_path / 'selected').rglob('*') if path.is_file()}
    replace = Path.replace
    def fail_pointer(path, target):
        if path.name == 'latest.json.partial':
            raise OSError('Simulated pointer publication failure')
        return replace(path, target)
    monkeypatch.setattr(Path, 'replace', fail_pointer)
    with pytest.raises(OSError, match='pointer publication'):
        save(tmp_path, objects, completed_pass=2, selection=second_selection)
    assert pointer.read_bytes() == old_pointer
    assert (tmp_path / first['file']).is_file()
    assert all(path.read_bytes() == data for path, data in old_artifacts.items())
    payload = load_training_state(pointer, {'cache': 'verified', 'recipe': 'same'})
    assert payload['completed_pass'] == 1 and payload['selection'] == first_selection
    # A later commit can prune the now-abandoned completed selection only after
    # publishing its own pointer; no failed save silently destroys recovery data.
    monkeypatch.setattr(Path, 'replace', replace)
    third_selection = selected_artifacts(tmp_path, 3)
    save(tmp_path, objects, completed_pass=3, selection=third_selection)
    assert not (tmp_path / 'selected/pass_000001').exists()
    assert not (tmp_path / 'selected/pass_000002').exists()
    assert (tmp_path / 'selected/pass_000003').is_dir()


@pytest.mark.parametrize('file', ['../outside/best.pt', '/outside/best.pt',
                                'selected/../outside/best.pt', 'best.pt', 'selected/pass_000001'])
def test_invalid_selection_reference_fails_before_pointer_change(tmp_path, file):
    objects = setup()
    first = save(tmp_path, objects, completed_pass=1)
    before = (tmp_path / 'latest.json').read_bytes()
    with pytest.raises(ValueError, match='Selected artifact'):
        save(tmp_path, objects, completed_pass=2, selection={'best.pt': {'file': file}})
    assert (tmp_path / 'latest.json').read_bytes() == before
    assert (tmp_path / first['file']).is_file()
    assert not (tmp_path / 'pass_000002.pt').exists()


def test_selection_symlinks_and_unknown_old_layouts_never_pruned(tmp_path):
    objects = setup()
    outside = tmp_path / 'preserved'
    outside.mkdir()
    (outside / 'best.pt').write_bytes(b'outside')
    selected = tmp_path / 'selected'
    selected.mkdir()
    (selected / 'pass_000001').symlink_to(outside, target_is_directory=True)
    selected_artifacts(tmp_path, 2)
    (selected / 'pass_000002/work.partial').write_bytes(b'in-flight')
    save(tmp_path, objects, completed_pass=3)
    assert (outside / 'best.pt').read_bytes() == b'outside'
    assert (selected / 'pass_000001').is_symlink()
    assert (selected / 'pass_000002/work.partial').read_bytes() == b'in-flight'


def test_exact_pass_boundary_continuation(tmp_path):
    original = setup()
    update(original)
    update(original)
    save(tmp_path, original)
    payload = load_training_state(tmp_path / 'latest.json', {'cache': 'verified', 'recipe': 'same'})
    expected_data = update(original)
    expected = [copy.deepcopy(item.state_dict()) for item in original[:4]]
    expected_ema = copy.deepcopy(original[4].module.state_dict())
    expected_rng = capture_rng(original[5])
    resumed = list(setup())
    resumed[4] = restore_training_state(payload, model=resumed[0], optimizer=resumed[1], scheduler=resumed[2],
                                       scaler=resumed[3], ema_factory=ReferenceEma, generator=resumed[5])
    actual_data = update(resumed)
    tree_equal(expected_data, actual_data)
    for wanted, actual in zip(expected, resumed[:4], strict=True):
        tree_equal(wanted, actual.state_dict())
    tree_equal(expected_ema, resumed[4].module.state_dict())
    assert resumed[4].updates == original[4].updates
    tree_equal(expected_rng, capture_rng(resumed[5]))


def test_identity_or_bytes_mismatch_fails_before_mutation(tmp_path):
    objects = setup()
    update(objects)
    manifest = save(tmp_path, objects)
    before = copy.deepcopy(objects[0].state_dict())
    with pytest.raises(ValueError, match='identity'):
        load_training_state(tmp_path / 'latest.json', {'cache': 'different'})
    tree_equal(before, objects[0].state_dict())
    path = tmp_path / manifest['file']
    path.write_bytes(path.read_bytes() + b'corruption')
    with pytest.raises(ValueError, match='checksum'):
        load_training_state(tmp_path / 'latest.json', {'cache': 'verified', 'recipe': 'same'})


def test_latest_commit_survives_unfinished_next_save(tmp_path):
    objects = setup()
    first = save(tmp_path, objects)
    (tmp_path / 'pass_000003.pt.partial').write_bytes(b'incomplete')
    payload = load_training_state(tmp_path / 'latest.json', {'cache': 'verified', 'recipe': 'same'})
    assert payload['completed_pass'] == 2
    update(objects)
    second = save(tmp_path, objects, completed_pass=4)
    assert not (tmp_path / first['file']).exists()
    assert (tmp_path / second['file']).exists()
    with pytest.raises(FileExistsError):
        save(tmp_path, objects, completed_pass=4)


def test_pointer_cannot_escape_directory(tmp_path):
    objects = setup()
    save(tmp_path, objects)
    path = tmp_path / 'latest.json'
    manifest = json.loads(path.read_text())
    manifest['file'] = '../outside.pt'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='path'):
        load_training_state(path, {'cache': 'verified', 'recipe': 'same'})


def test_cpu_rng_capture_restore_never_initializes_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU state must not access CUDA')
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', forbidden)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', forbidden)
    objects = setup()
    state = capture_rng(objects[-1])
    first = (random.random(), np.random.rand(), torch.rand(3), torch.rand(2, generator=objects[-1]))
    restore_rng(state, objects[-1])
    second = (random.random(), np.random.rand(), torch.rand(3), torch.rand(2, generator=objects[-1]))
    tree_equal(first, second)


@pytest.mark.parametrize('nested', [False, True])
def test_ema_preserves_and_updates_generative_sampler_metadata(nested):
    from nfl_generative import GenerativeTrajectoryModel
    sampler = GenerativeTrajectoryModel(hidden_dim=8, horizon=4, sample_count=2,
                                       sampling_steps=2, diffusion_steps=8, transport_depth=1)
    model = torch.nn.ModuleDict({'sampler': sampler}) if nested else sampler
    ema = ReferenceEma(model, .9)
    previous = copy.deepcopy(ema.module.state_dict())
    sampler.sample_count, sampler.sampling_steps = 3, 4
    sampler.evaluation_seed.fill_(17)
    with torch.no_grad():
        next(model.parameters()).add_(1.)
    ema.update(model)
    selected = ema.module['sampler'] if nested else ema.module
    assert selected.get_extra_state() == sampler.get_extra_state()
    assert selected.sample_count == 3 and selected.sampling_steps == 4
    assert selected.evaluation_seed.item() == 17
    assert ema.updates == 1
    for name, value in ema.module.state_dict().items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            expected = torch.lerp(previous[name], model.state_dict()[name], .1)
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    # A later mutable configuration change must not alias the EMA state.
    sampler.sample_count = 7
    assert selected.sample_count == 3


def test_invalid_generative_extra_state_fails_before_ema_tensor_mutation():
    from nfl_generative import GenerativeTrajectoryModel
    model = GenerativeTrajectoryModel(hidden_dim=8, horizon=4, sample_count=2,
                                     sampling_steps=2, diffusion_steps=8, transport_depth=1)
    ema = ReferenceEma(model, .9)
    previous = copy.deepcopy(ema.module.state_dict())
    model.horizon = 5
    with torch.no_grad():
        next(model.parameters()).add_(1.)
    with pytest.raises(ValueError, match='configuration mismatch: horizon'):
        ema.update(model)
    tree_equal(previous, ema.module.state_dict())
    assert ema.updates == 0


def test_training_state_restores_live_and_ema_generative_configuration(tmp_path):
    from nfl_generative import GenerativeTrajectoryModel
    def objects():
        model = GenerativeTrajectoryModel(hidden_dim=8, horizon=4, sample_count=2,
                                         sampling_steps=2, diffusion_steps=8, transport_depth=1)
        return (model, torch.optim.RAdam(model.parameters(), lr=.01), None,
                torch.amp.GradScaler('cuda', enabled=False), ReferenceEma(model, .9),
                torch.Generator().manual_seed(19))
    original = objects()
    original[0].sample_count, original[0].sampling_steps = 3, 4
    original[0].evaluation_seed.fill_(23)
    loss = sum(parameter.square().sum() for parameter in original[0].parameters())
    loss.backward()
    original[1].step()
    original[4].update(original[0])
    save(tmp_path, original)
    payload = load_training_state(tmp_path / 'latest.json', {'cache': 'verified', 'recipe': 'same'})
    restored = objects()
    restored_ema = restore_training_state(payload, model=restored[0], optimizer=restored[1],
                                         scheduler=None, scaler=restored[3],
                                         ema_factory=ReferenceEma, generator=restored[5])
    tree_equal(original[0].state_dict(), restored[0].state_dict())
    tree_equal(original[1].state_dict(), restored[1].state_dict())
    tree_equal(original[4].module.state_dict(), restored_ema.module.state_dict())
    assert restored_ema.updates == 1
    assert restored[0].sample_count == restored_ema.module.sample_count == 3
    assert restored[0].sampling_steps == restored_ema.module.sampling_steps == 4
