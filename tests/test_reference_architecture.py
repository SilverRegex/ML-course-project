"""Independent CPU parity checks against the unchanged v13 reference classes.

Only seven selected top-level class definitions are compiled from source.py.
Notebook imports, configuration, data loading, and training are never run.
The reference's private prediction method exposes all four raw tensors before
its loss applies softplus; only input/output layout conversions are needed.
"""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nfl_champion import ChampionModel


REFERENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / 'research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py'
)
REFERENCE_CLASS_NAMES = (
    'Block', 'ResBlock', 'SequenceStem', 'MyTransformerEncoderLayer',
    'MyTransformerEncoder', 'Head', 'Model',
)
REFERENCE_DEFAULTS = dict(
    dynamic_dim=10, horizon=48, hidden_dim=256, feature_multiplier=64,
    decoder_dim=32, layers=3, heads=8, dropout=0.05,
)
OUTPUT_NAMES = ('mean', 'raw_variance', 'auxiliary_mean', 'auxiliary_raw_variance')
CONFIGURATIONS = [
    pytest.param({}, id='v13-default'),
    pytest.param(dict(dynamic_dim=6, horizon=7, hidden_dim=32,
                      feature_multiplier=4, decoder_dim=8, layers=2,
                      heads=4, dropout=0.0), id='six-dynamic-features'),
    pytest.param(dict(dynamic_dim=12, horizon=1, hidden_dim=64,
                      feature_multiplier=2, decoder_dim=8, layers=1,
                      heads=8, dropout=0.1), id='twelve-dynamic-features'),
]


def _extract_reference_classes(source: str) -> ast.Module:
    """Keep the original class bodies and discard every other notebook node."""
    parsed = ast.parse(source, filename=str(REFERENCE_PATH))
    classes = [node for node in parsed.body
               if isinstance(node, ast.ClassDef) and node.name in REFERENCE_CLASS_NAMES]
    assert tuple(node.name for node in classes) == REFERENCE_CLASS_NAMES, (
        'The reference model class definitions are missing, duplicated, or reordered'
    )
    return ast.Module(body=classes, type_ignores=[])


def _load_reference_classes(module: ast.Module) -> dict:
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'copy': copy}
    exec(compile(module, str(REFERENCE_PATH), 'exec'), namespace)
    return {name: namespace[name] for name in REFERENCE_CLASS_NAMES}


def _state_schema(model: nn.Module) -> list:
    """Include parameters and buffers in their registered state-dict order."""
    return [(name, tuple(tensor.shape), tensor.dtype)
            for name, tensor in model.state_dict().items()]


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def reference_source():
    return REFERENCE_PATH.read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def reference_model_class(reference_source):
    return _load_reference_classes(_extract_reference_classes(reference_source))['Model']


@pytest.fixture(scope='module', params=CONFIGURATIONS)
def model_pair(request, reference_model_class):
    overrides = request.param
    config = {**REFERENCE_DEFAULTS, **overrides}
    parameters = SimpleNamespace(
        dim1=config['hidden_dim'], dim2=config['decoder_dim'],
        input_dim_multiplier=config['feature_multiplier'],
        tfm_nhead=config['heads'], dim_feedforward=4 * config['hidden_dim'],
        tfm_dropout=config['dropout'], num_layers=config['layers'],
        dropout0=0.0, dropout1=0.0, dropout2=0.0,
        aux_loss_weight=0.8, aux_target_dim=4, static_feature_dim=12, min_var=0.001,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        reference = reference_model_class(
            input_dim=config['dynamic_dim'], output_sequence_size=config['horizon'],
            loss_fn=None, model_param=parameters,
        ).eval()
        # Start independently; output parity must depend on copying the state.
        torch.manual_seed(91)
        adapted = ChampionModel(**overrides).eval()

    return reference, adapted, config


def test_extraction_excludes_notebook_execution(reference_source):
    # These statements would fail immediately if the notebook were executed.
    poisoned_source = (
        "raise AssertionError('Top-level notebook code was executed')\n"
        "import notebook_dependency_that_must_not_be_imported\n"
        "class UnrelatedNotebookClass:\n"
        "    raise AssertionError('Unrelated notebook class was executed')\n"
        + reference_source
    )
    extracted = _extract_reference_classes(poisoned_source)
    assert all(isinstance(node, ast.ClassDef) for node in extracted.body)
    classes = _load_reference_classes(extracted)
    assert tuple(classes) == REFERENCE_CLASS_NAMES
    assert all(issubclass(cls, nn.Module) for cls in classes.values())


def test_initialized_state_names_shapes_and_order_match(model_pair):
    reference, adapted, _ = model_pair
    assert _state_schema(adapted) == _state_schema(reference)
    assert list(dict(adapted.named_parameters())) == list(dict(reference.named_parameters()))
    assert list(dict(adapted.named_buffers())) == list(dict(reference.named_buffers()))


@pytest.mark.parametrize('players_per_sample, player_slots', [
    pytest.param((5, 5), 5, id='dense'),
    pytest.param((3, 1), 5, id='padded'),
    pytest.param((1,), 1, id='single-player'),
])
def test_eval_outputs_match_reference(model_pair, players_per_sample, player_slots):
    reference, adapted, config = model_pair
    assert _state_schema(adapted) == _state_schema(reference)

    generator = torch.Generator().manual_seed(314159)
    with torch.no_grad():
        # Exercise normalization using nontrivial buffers, without training.
        for module in reference.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.running_mean.copy_(
                    0.2 * torch.randn(module.num_features, generator=generator))
                module.running_var.copy_(
                    0.5 + torch.rand(module.num_features, generator=generator))
                module.num_batches_tracked.fill_(17)
        adapted.load_state_dict(reference.state_dict(), strict=True)

    batch_size = len(players_per_sample)
    counts = torch.tensor(players_per_sample)
    batch = {
        'dynamic': torch.randn(batch_size, player_slots, 20, config['dynamic_dim'],
                               generator=generator),
        'static': torch.randn(batch_size, player_slots, 12, generator=generator),
        # The reference represents validity as a prefix length per sample.
        'player_mask': torch.arange(player_slots)[None, :] < counts[:, None],
    }
    reference_batch = {
        'dynamic_feat': batch['dynamic'].permute(0, 3, 1, 2).contiguous(),
        'static_feat': batch['static'],
        'num_player_input': counts,
    }

    with torch.no_grad():
        # This unmodified method returns raw means/variances before any loss.
        expected = reference._Model__proc(reference_batch)
        actual = adapted(batch)

    assert tuple(actual) == OUTPUT_NAMES
    for name, reference_output in zip(OUTPUT_NAMES, expected):
        reference_output = reference_output.permute(0, 2, 3, 1).contiguous()
        assert actual[name].device.type == reference_output.device.type == 'cpu'
        assert torch.isfinite(reference_output).all(), name
        # Compare every slot, including padded queries, for all four heads.
        torch.testing.assert_close(actual[name], reference_output,
                                   rtol=1e-5, atol=1e-6, msg=f'v13 mismatch: {name}')
