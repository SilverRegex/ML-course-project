"""CPU contracts for the controlled temporal GRU / spatial attention model."""

import pytest
import torch

from nfl_gru import GRUInteractionModel


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    # Tiny CPU regressions are much faster without a server-wide thread pool.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


@pytest.fixture
def batch():
    return {
        "dynamic": torch.randn(2, 4, 20, 10),
        "static": torch.randn(2, 4, 12),
        "player_mask": torch.tensor([
            [True, True, False, True], [True, False, False, False],
        ]),
    }


def small_model(interaction=True, **kwargs):
    config = dict(horizon=7, hidden_dim=16, layers=2, heads=4, dropout=0.05)
    config.update(kwargs)
    return GRUInteractionModel(interaction=interaction, **config).cpu()


@pytest.mark.parametrize("interaction", [True, False])
def test_default_shapes_and_finite_outputs(batch, interaction):
    model = GRUInteractionModel(interaction=interaction).cpu().eval()
    with torch.no_grad():
        output = model(batch)
    assert set(output) == {
        "mean", "raw_variance", "auxiliary_mean", "auxiliary_raw_variance",
    }
    for name, value in output.items():
        channels = 4 if name.startswith("auxiliary_") else 2
        assert value.shape == (2, 4, 48, channels)
        assert value.device.type == "cpu"
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~batch["player_mask"]]) == 0


def test_configurable_features_single_layer_and_one_step(batch):
    batch["dynamic"] = batch["dynamic"][..., :6]
    model = small_model(
        dynamic_dim=6, horizon=1, hidden_dim=12, layers=1, heads=3,
    ).eval()
    assert model.temporal_encoder.dropout == 0.0
    with torch.no_grad():
        output = model(batch)
    assert output["mean"].shape == (2, 4, 1, 2)
    assert output["auxiliary_mean"].shape == (2, 4, 1, 4)


@pytest.mark.parametrize("interaction", [True, False])
def test_finite_backward_excludes_nonfinite_padding(batch, interaction):
    # Include an entirely empty play to exercise attention's empty-key case.
    batch["player_mask"][1] = False
    mask = batch["player_mask"]
    batch["dynamic"] = batch["dynamic"].masked_fill(
        ~mask[:, :, None, None], float("nan")
    ).requires_grad_()
    batch["static"] = batch["static"].masked_fill(
        ~mask[:, :, None], float("inf")
    ).requires_grad_()
    model = small_model(interaction).train()
    output = model(batch)
    assert all(torch.isfinite(value).all() for value in output.values())
    loss = sum(
        (value[mask] - torch.randn_like(value[mask])).square().mean()
        for value in output.values()
    )
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for name in ("dynamic", "static"):
        gradient = batch[name].grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[mask]) > 0
        assert torch.count_nonzero(gradient[~mask]) == 0


@pytest.mark.parametrize("interaction", [True, False])
def test_padding_content_and_added_players_are_excluded(batch, interaction):
    model = small_model(interaction).eval()
    mask = batch["player_mask"]
    poisoned = {
        "dynamic": batch["dynamic"].masked_fill(
            ~mask[:, :, None, None], float("nan")
        ),
        "static": batch["static"].masked_fill(~mask[:, :, None], float("inf")),
        "player_mask": mask,
    }
    extended = {
        "dynamic": torch.cat([
            poisoned["dynamic"], torch.full((2, 3, 20, 10), float("nan")),
        ], dim=1),
        "static": torch.cat([
            poisoned["static"], torch.full((2, 3, 12), float("inf")),
        ], dim=1),
        "player_mask": torch.cat([mask, torch.zeros(2, 3, dtype=torch.bool)], dim=1),
    }
    with torch.no_grad():
        expected = model(batch)
        poisoned_output = model(poisoned)
        extended_output = model(extended)
    for name, value in expected.items():
        torch.testing.assert_close(poisoned_output[name], value, rtol=0, atol=0)
        torch.testing.assert_close(extended_output[name][:, :4], value)
        assert torch.isfinite(extended_output[name]).all()
        assert torch.count_nonzero(extended_output[name][:, 4:]) == 0


@pytest.mark.parametrize("interaction", [True, False])
def test_eval_is_equivariant_to_player_permutation(batch, interaction):
    model = small_model(interaction).eval()
    permutation = torch.tensor([2, 0, 3, 1])
    permuted_batch = {
        name: value[:, permutation] for name, value in batch.items()
    }
    with torch.no_grad():
        expected = model(batch)
        permuted_output = model(permuted_batch)
    for name, value in expected.items():
        torch.testing.assert_close(permuted_output[name], value[:, permutation])


@pytest.mark.parametrize("interaction", [True, False])
def test_empty_play_and_single_player_match_unpadded_input(batch, interaction):
    batch["player_mask"][:] = False
    batch["player_mask"][1, 2] = True
    singleton = {name: value[1:2, 2:3] for name, value in batch.items()}
    model = small_model(interaction).eval()
    with torch.no_grad():
        output = model(batch)
        single_output = model(singleton)
    for name, value in output.items():
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[~batch["player_mask"]]) == 0
        torch.testing.assert_close(value[1:2, 2:3], single_output[name])


@pytest.mark.parametrize("interaction", [True, False])
def test_neighbor_influence_is_controlled_by_interaction(batch, interaction):
    model = small_model(interaction).eval()
    changed = {name: value.clone() for name, value in batch.items()}
    changed["dynamic"][0, 1] += 5.0
    changed["static"][0, 1] -= 3.0
    with torch.no_grad():
        original = model(batch)
        perturbed = model(changed)
    # Player 1 is real and its own prediction must remain motion-dependent.
    assert not torch.allclose(original["mean"][0, 1], perturbed["mean"][0, 1])
    if interaction:
        assert not torch.allclose(original["mean"][0, 0], perturbed["mean"][0, 0])
    else:
        for name in original:
            torch.testing.assert_close(
                original[name][0, 0], perturbed[name][0, 0], rtol=0, atol=0,
            )
    # A different play never supplies context, even with interaction enabled.
    for name in original:
        torch.testing.assert_close(original[name][1], perturbed[name][1], rtol=0, atol=0)


@pytest.mark.parametrize("interaction", [True, False])
def test_target_history_and_static_features_both_affect_prediction(batch, interaction):
    model = small_model(interaction).eval()
    history_changed = {name: value.clone() for name, value in batch.items()}
    static_changed = {name: value.clone() for name, value in batch.items()}
    # Leave the last observation unchanged to check the temporal history path.
    history_changed["dynamic"][0, 0, :-1] += 3.0
    static_changed["static"][0, 0] += torch.linspace(-2.0, 3.0, 12)
    with torch.no_grad():
        original = model(batch)["mean"][0, 0]
        history_prediction = model(history_changed)["mean"][0, 0]
        static_prediction = model(static_changed)["mean"][0, 0]
    assert not torch.allclose(original, history_prediction)
    assert not torch.allclose(original, static_prediction)


def test_only_displacement_increments_are_accumulated_in_normalized_units(batch):
    model = small_model().eval()
    increment = torch.tensor([0.25, -0.5])
    raw_variance = torch.tensor([-2.0, 0.3])
    auxiliary = torch.tensor([1.0, -2.0, 3.0, -4.0])
    auxiliary_raw_variance = torch.tensor([-3.0, -2.0, -1.0, -0.5])
    with torch.no_grad():
        for head, bias in (
            (model.mean_increment_head, increment),
            (model.raw_variance_head, raw_variance),
            (model.auxiliary_mean_head, auxiliary),
            (model.auxiliary_raw_variance_head, auxiliary_raw_variance),
        ):
            head.weight.zero_()
            head.bias.copy_(bias)
        output = model(batch)
    steps = torch.arange(1, model.horizon + 1, dtype=torch.float32)[:, None]
    expected = {
        "mean": steps * increment,
        "raw_variance": raw_variance.expand(model.horizon, -1),
        "auxiliary_mean": auxiliary.expand(model.horizon, -1),
        "auxiliary_raw_variance": auxiliary_raw_variance.expand(model.horizon, -1),
    }
    for name, value in expected.items():
        real_predictions = output[name][batch["player_mask"]]
        torch.testing.assert_close(
            real_predictions, value.expand_as(real_predictions), rtol=0, atol=0,
        )


@pytest.mark.parametrize("field,value,message", [
    ("dynamic", torch.zeros(2, 4, 19, 10), "dynamic"),
    ("dynamic", torch.zeros(2, 4, 20, 9), "dynamic"),
    ("static", torch.zeros(2, 4, 11), "static"),
    ("player_mask", torch.ones(2, 4), "player_mask"),
    ("player_mask", torch.ones(2, 3, dtype=torch.bool), "player_mask"),
])
def test_invalid_batch_shapes_and_mask_type_fail_early(batch, field, value, message):
    batch[field] = value
    with pytest.raises(ValueError, match=message):
        small_model()(batch)


@pytest.mark.parametrize("kwargs,message", [
    ({"dynamic_dim": 0}, "dynamic_dim"),
    ({"horizon": 0}, "horizon"),
    ({"layers": 0}, "layers"),
    ({"heads": 0}, "heads"),
    ({"hidden_dim": 15}, "divisible"),
    ({"dropout": 1.0}, "dropout"),
])
def test_invalid_configuration_fails_early(kwargs, message):
    with pytest.raises(ValueError, match=message):
        small_model(**kwargs)
