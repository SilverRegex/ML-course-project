"""Contracts at the launcher, factory, normalization and physical-loss entry points."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import torch

import run_leading_experiments as launcher
import train_leading as trainer
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from test_leading_dataset import pinned_reference, synthetic


TRAINER = Path(trainer.__file__).resolve()
ROOT = TRAINER.parents[1]
PLANS = ROOT / 'research/pass_frame_registry'
MODEL = 'discovery_pass_frame'
NORMALIZATION = 'research/discovery_20261127_normalization.json'


def test_matched_plans_and_selected_model_sources():
    full = launcher.validate_jobs(json.loads((PLANS / 'training_plan.json').read_bytes()))
    short = launcher.validate_jobs(json.loads((PLANS / 'preflight_plan.json').read_bytes()))
    assert len(full) == len(short) == 2
    assert {j.controls['frame'] for j in full} == {'pass', 'field'}
    assert full[0] == replace(full[1], name=full[0].name, controls=full[0].controls)
    assert launcher.model_definition(MODEL, TRAINER) == ('nfl_pass_frame.py', 'PassFrameModel')
    settings = dict(root='out', python=sys.executable, trainer=str(TRAINER), cache='cache', batch_size=64, workers=2, threads=2)
    for job, preflight in zip(full, short, strict=True):
        assert preflight == replace(job, epochs=2, ema_start=0, limit_train_plays=128, limit_val_plays=32)
        assert (job.model, job.loss, job.epochs, job.hidden_dim, job.seed) == (MODEL, 'discovery', 120, 256, 0)
        assert (job.optimizer, job.precision, job.ema_start, job.ema_decay, job.normalization) == (
            'radam', 'float32', 30, 0.9995, NORMALIZATION)
        assert (job.limit_train_plays, job.limit_val_plays) == (None, None)
        for arm in (job, preflight):
            cmd = launcher.build_command(arm, settings, 0)
            launcher.validate_trainer_options([arm], TRAINER)
            assert launcher.command_option(cmd, '--normalization') == NORMALIZATION
            assert json.loads(launcher.command_option(cmd, '--controls')) == arm.controls
    closure = launcher.training_source_hashes(TRAINER, ROOT, [full[0]])
    assert closure == launcher.training_source_hashes(TRAINER, ROOT, [full[1]])
    required = {NORMALIZATION, 'src/nfl_pass_frame.py', 'src/nfl_champion.py', 'src/nfl_leading_dataset.py',
                'src/nfl_exploration_common.py', 'src/nfl_leading_objectives.py', 'src/nfl_robust_losses.py',
                'scripts/train_champion_reference.py', 'scripts/fit_leading_normalization.py', 'src/nfl_training_state.py'}
    assert required <= closure.keys()
    assert closure['src/nfl_pass_frame.py'] == launcher.digest(ROOT / 'src/nfl_pass_frame.py')


@pytest.mark.parametrize(('loss', 'norm', 'error'), [
    ('discovery', None, 'normalization'), ('gaussian', NORMALIZATION, '(?i)discovery')])
def test_rejects_unmatched_objective_or_missing_scales_before_training(loss, norm, error, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=error):
        launcher.validate_jobs([dict(name='invalid', model=MODEL, loss=loss, normalization=norm)])
    args = ['train_leading.py', '--model', MODEL, '--device', 'cpu', '--loss', loss, '--output', str(tmp_path / 'unused')]
    if norm is not None:
        args.extend(['--normalization', norm])
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(ValueError, match=error):
        trainer.main()
    assert not (tmp_path / 'unused').exists()


def test_seeded_factory_and_field_coordinate_huber(synthetic):
    ref, cfg, frame, data = synthetic
    ds = LeadingPlayDataset(ref, cfg, frame, data)
    batch = leading_collate([ds[0], ds[1]])
    observations = trainer.observation_inputs(batch)
    initial = None
    with torch.random.fork_rng(devices=[]):
        for basis in ('field', 'pass'):
            torch.manual_seed(0)
            model = trainer.make_model(MODEL, hidden_dim=16, frame=basis, feature_multiplier=2, decoder_dim=4,
                                       layers=1, heads=4, dropout=0.).eval()
            state = model.state_dict()
            if initial is None:
                initial = state
            else:
                assert initial.keys() == state.keys()
                for k in state:
                    torch.testing.assert_close(initial[k], state[k], rtol=0, atol=0)
            mean = model(observations)['mean']
            mask = batch['target_mask']
            error = ((mean[mask].double() - batch['target'][mask].double()) * batch['target_std'].double()).abs()
            huber = torch.where(error <= .5, .5 * error.square(), .5 * (error - .25))
            weights = torch.exp(-.03 * mask.nonzero()[:, 2].double())
            expected = (huber * weights[:, None]).mean()
            components = trainer.compute_training_objective(model, batch, family=MODEL, kind='discovery', precision='float32')
            torch.testing.assert_close(components['loss'].double(), expected, rtol=2e-6, atol=1e-7)
            torch.testing.assert_close(components['position_loss'], components['loss'])
            invalid_mask = mask.clone()
            invalid_mask[0, 0, 0] = ~invalid_mask[0, 0, 0]
            with pytest.raises(ValueError, match='explicit forecast request'):
                trainer.compute_training_objective(model, dict(batch, target_mask=invalid_mask), family=MODEL, kind='discovery')
