"""CPU policy checks using active CPU GradScaler; no CUDA runtime operations."""

import copy
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nfl_muon import MuonAdamW
from nfl_training_state import save_training_state, load_training_state, restore_training_state
from train_leading import ReferenceEma, apply_optimizer_update, pass_grad_scaler
from run_leading_experiments import Job, training_source_hashes


@pytest.fixture(autouse=True)
def cpu_state():
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    torch.random.default_generator.manual_seed(731)
    torch.set_num_threads(1)
    yield
    torch.set_rng_state(state)
    torch.set_num_threads(threads)


def cpu_scaler_factory(*args, **kwargs):
    # Exercise real scale/growth/overflow state with CPU tensors, while trainer
    # receives a CUDA device string only for its policy branch.
    return torch.amp.GradScaler('cpu', init_scale=kwargs['init_scale'], growth_interval=2)


def objects():
    model = torch.nn.Linear(3, 2)
    optimizer = MuonAdamW([
        {'params': [model.weight], 'param_names': ['weight'], 'use_muon': True, 'lr': .002, 'weight_decay': .0001},
        {'params': [model.bias], 'param_names': ['bias'], 'use_muon': False, 'lr': .0005, 'weight_decay': .0001}])
    scaler = pass_grad_scaler('muon_adamw', 'cuda:0', 'float16', scaler_factory=cpu_scaler_factory)
    return model, optimizer, scaler, ReferenceEma(model, .9), torch.Generator(device='cpu').manual_seed(17)


def update(model, optimizer, scaler, ema):
    optimizer.zero_grad(set_to_none=True)
    sample = torch.tensor([[1., -2., .5], [-.3, .4, 2.]])
    scaler.scale(model(sample).square().mean()).backward()
    return apply_optimizer_update(model, optimizer, scaler, optimizer_kind='muon_adamw',
                                  device='cuda:0', precision='float16', clip_norm=200., ema=ema)


def tree_equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            tree_equal(x, y)
    else:
        assert a == b


def test_muon_scale_growth_survives_pass_boundaries():
    model, optimizer, scaler, ema, _ = objects()
    assert scaler.get_scale() == 1024
    for _ in range(3):
        same = pass_grad_scaler('muon_adamw', 'cuda:0', 'float16', scaler,
                               scaler_factory=lambda *a, **k: pytest.fail('recreated Muon scaler'))
        assert same is scaler
        update(model, optimizer, same, ema)
    assert scaler.get_scale() == 2048 and scaler.state_dict()['_growth_tracker'] == 1
    assert ema.updates == 3


def test_muon_full_training_state_resume_retains_scale_and_identical_updates(tmp_path):
    model, optimizer, scaler, ema, generator = objects()
    update(model, optimizer, scaler, ema)
    update(model, optimizer, scaler, ema)
    directory = tmp_path / 'state'
    identity = {'policy': 'muon_persistent_failfast', 'fixture': 'cpu'}
    save_training_state(directory, identity=identity, model=model, optimizer=optimizer,
                        scheduler=None, scaler=scaler, ema=ema, generator=generator,
                        completed_pass=2, best_pass=1, best_score=.7, elapsed_seconds=1.)
    resumed_model, resumed_optimizer, resumed_scaler, _, resumed_generator = objects()
    payload = load_training_state(directory / 'latest.json', identity)
    resumed_ema = restore_training_state(payload, model=resumed_model, optimizer=resumed_optimizer,
                                        scheduler=None, scaler=resumed_scaler, ema_factory=ReferenceEma,
                                        generator=resumed_generator)
    current = pass_grad_scaler('muon_adamw', 'cuda:0', 'float16', resumed_scaler,
                              scaler_factory=lambda *a, **k: pytest.fail('lost restored scaler'))
    assert current is resumed_scaler and current.get_scale() == 2048
    for _ in range(3):
        update(model, optimizer, scaler, ema)
        update(resumed_model, resumed_optimizer, current, resumed_ema)
    for a, b in [(model.state_dict(), resumed_model.state_dict()),
                 (optimizer.state_dict(), resumed_optimizer.state_dict()),
                 (scaler.state_dict(), current.state_dict()), (ema.module.state_dict(), resumed_ema.module.state_dict())]:
        tree_equal(a, b)
    assert ema.updates == resumed_ema.updates


@pytest.mark.parametrize('bad', [float('inf'), float('nan'), -float('inf')])
def test_muon_nonfinite_unscaled_gradient_fails_before_optimizer_and_ema(bad):
    model, optimizer, scaler, ema, _ = objects()
    update(model, optimizer, scaler, ema)  # Warm optimizer/EMA state.
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(model(torch.ones(1, 3)).sum()).backward()
    model.weight.grad[0, 0] = bad
    before_model = copy.deepcopy(model.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    before_ema = copy.deepcopy(ema.module.state_dict())
    updates, scale = ema.updates, scaler.get_scale()
    with pytest.raises(FloatingPointError, match='Muon unscaled gradient: weight'):
        apply_optimizer_update(model, optimizer, scaler, optimizer_kind='muon_adamw',
                               device='cuda:0', precision='float16', clip_norm=200., ema=ema)
    tree_equal(model.state_dict(), before_model)
    tree_equal(optimizer.state_dict(), before_optimizer)
    tree_equal(ema.module.state_dict(), before_ema)
    assert ema.updates == updates and scaler.get_scale() == scale
    assert not torch.isfinite(model.weight.grad[0, 0])


@pytest.mark.parametrize('kind', ['radam', 'adamw'])
@pytest.mark.parametrize('overflow', [False, True])
def test_legacy_fp16_operation_sequence_and_values_are_exact(kind, overflow):
    model = torch.nn.Linear(3, 2)
    original = copy.deepcopy(model)
    cls = torch.optim.RAdam if kind == 'radam' else torch.optim.AdamW
    kwargs = {'decoupled_weight_decay': True} if kind == 'radam' else {}
    optimizer = cls(model.parameters(), lr=.0005, weight_decay=.0001, **kwargs)
    original_optimizer = cls(original.parameters(), lr=.0005, weight_decay=.0001, **kwargs)
    scaler = cpu_scaler_factory(init_scale=1024)
    original_scaler = cpu_scaler_factory(init_scale=1024)
    ema, original_ema = ReferenceEma(model, .9), ReferenceEma(original, .9)
    for _ in range(3):
        optimizer.zero_grad(); original_optimizer.zero_grad()
        sample = torch.ones(2, 3)
        scaler.scale(model(sample).square().mean()).backward()
        original_scaler.scale(original(sample).square().mean()).backward()
        if overflow:
            model.weight.grad[0, 0] = original.weight.grad[0, 0] = float('inf')
        # Exact former trainer operations, including skipped-step EMA.
        original_scaler.unscale_(original_optimizer)
        original_norm = torch.nn.utils.clip_grad_norm_(original.parameters(), 200.)
        previous_scale = original_scaler.get_scale()
        original_scaler.step(original_optimizer)
        original_scaler.update()
        expected_skip = int(original_scaler.get_scale() < previous_scale)
        original_ema.update(original)
        norm, skipped = apply_optimizer_update(model, optimizer, scaler, optimizer_kind=kind,
                                               device='cuda:0', precision='float16', clip_norm=200., ema=ema)
        torch.testing.assert_close(norm, original_norm, atol=0, rtol=0, equal_nan=True)
        assert skipped == expected_skip == int(overflow)
        tree_equal(model.state_dict(), original.state_dict())
        tree_equal(optimizer.state_dict(), original_optimizer.state_dict())
        tree_equal(scaler.state_dict(), original_scaler.state_dict())
        tree_equal(ema.module.state_dict(), original_ema.module.state_dict())
        assert ema.updates == original_ema.updates


@pytest.mark.parametrize('kind', ['radam', 'adamw'])
def test_legacy_scaler_recreation_keeps_original_constructor_options(kind):
    calls = []
    def factory(*a, **k):
        calls.append((a, k))
        return object()
    previous = object()
    result = pass_grad_scaler(kind, 'cuda:0', 'float16', previous, scaler_factory=factory)
    assert result is not previous
    assert calls == [(('cuda',), {'init_scale': 1024., 'enabled': True})]


def test_unexpected_muon_skip_is_explicit_failure_without_ema_update():
    model = torch.nn.Linear(3, 2)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    class SkippingScaler:
        scale = 1024
        def unscale_(self, optimizer):
            pass
        def get_scale(self):
            return self.scale
        def step(self, optimizer):
            pass
        def update(self):
            self.scale /= 2
    ema = ReferenceEma(model, .9)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(FloatingPointError, match='step was skipped'):
        apply_optimizer_update(model, optimizer, SkippingScaler(), optimizer_kind='muon_adamw',
                               device='cuda:0', precision='float16', clip_norm=200., ema=ema)
    tree_equal(model.state_dict(), before)
    assert ema.updates == 0


def test_muon_finite_elements_with_overflowing_global_norm_fail_before_update():
    model, optimizer, scaler, ema, _ = objects()
    scaler.scale(model(torch.ones(1, 3)).sum()).backward()
    for p in model.parameters():
        p.grad.fill_(1e30)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(FloatingPointError, match='Nonfinite unscaled gradients'):
        apply_optimizer_update(model, optimizer, scaler, optimizer_kind='muon_adamw',
                               device='cuda:0', precision='float16', clip_norm=200., ema=ema)
    tree_equal(model.state_dict(), before)
    assert not optimizer.state and ema.updates == 0


@pytest.mark.parametrize('kind', ['radam', 'adamw'])
@pytest.mark.parametrize('precision', ['float32', 'bfloat16'])
def test_legacy_unscaled_cpu_modes_preserve_original_finite_step(kind, precision):
    model = torch.nn.Linear(3, 2)
    original = copy.deepcopy(model)
    cls = torch.optim.RAdam if kind == 'radam' else torch.optim.AdamW
    kwargs = {'decoupled_weight_decay': True} if kind == 'radam' else {}
    optimizer = cls(model.parameters(), lr=.0005, **kwargs)
    original_optimizer = cls(original.parameters(), lr=.0005, **kwargs)
    scaler = pass_grad_scaler(kind, 'cpu', precision)
    original_scaler = torch.amp.GradScaler('cuda', init_scale=1024., enabled=False)
    for _ in range(2):
        optimizer.zero_grad(); original_optimizer.zero_grad()
        sample = torch.ones(2, 3)
        scaler.scale(model(sample).square().mean()).backward()
        original_scaler.scale(original(sample).square().mean()).backward()
        original_scaler.unscale_(original_optimizer)
        expected_norm = torch.nn.utils.clip_grad_norm_(original.parameters(), 200.)
        original_scaler.step(original_optimizer); original_scaler.update()
        norm, skipped = apply_optimizer_update(model, optimizer, scaler, optimizer_kind=kind,
                                               device='cpu', precision=precision, clip_norm=200.)
        torch.testing.assert_close(norm, expected_norm, atol=0, rtol=0)
        assert skipped == 0
        tree_equal(model.state_dict(), original.state_dict())
        tree_equal(optimizer.state_dict(), original_optimizer.state_dict())


@pytest.mark.parametrize('model,optimizer,loss,controls,required', [
    ('rope_recurrent', 'muon_adamw', 'temporal_huber', {}, 'src/nfl_muon.py'),
    ('champion', 'radam', 'beta_nll', {}, 'src/nfl_mean_risk.py'),
    ('path', 'radam', 'physical_mse', {'encoder_kind': 'champion'}, 'src/nfl_champion_context.py'),
    ('probabilistic', 'radam', 'probabilistic', {'encoder_kind': 'champion'}, 'src/nfl_champion_context.py'),
])
def test_actual_trainer_identity_pins_selected_optimizer_loss_and_encoder(model, optimizer, loss, controls, required):
    workspace = Path(__file__).resolve().parents[1]
    trainer = workspace / 'scripts/train_leading.py'
    main = next(node for node in ast.parse(trainer.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    identity = next(node.value for node in ast.walk(main) if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'training_identity'
                            for target in node.targets))
    call = next(value for key, value in zip(identity.keys, identity.values)
                if isinstance(key, ast.Constant) and key.value == 'source_sha256')
    # Evaluate only the actual Job constructor, not main or any allocation.
    jobs = next(keyword.value for keyword in call.keywords if keyword.arg == 'jobs')
    args = SimpleNamespace(model=model, optimizer=optimizer, loss=loss, controls=controls, normalization=None)
    selected = eval(compile(ast.Expression(jobs), str(trainer), 'eval'), {'Job': Job, 'args': args})
    assert len(selected) == 1
    job = selected[0]
    assert (job.optimizer, job.loss, job.controls) == (optimizer, loss, controls)
    hashes = training_source_hashes(trainer, workspace, jobs=selected)
    from nfl_sequence import sha256
    assert hashes[required] == sha256(workspace / required)
    if controls.get('encoder_kind') == 'champion':
        assert hashes['src/nfl_champion.py'] == sha256(workspace / 'src/nfl_champion.py')
