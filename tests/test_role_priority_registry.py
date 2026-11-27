"""Registration, input augmentation, and pass-boundary identities for the role experiments."""
import json
from pathlib import Path
import sys

import pytest
import torch

import run_leading_experiments as launcher
import train_leading as trainer
from nfl_leading_dataset import LeadingPlayDataset
from nfl_role_decomposition import RoleDecompositionModel
from test_leading_dataset import assert_samples_equal, pinned_reference, synthetic


MODEL = 'discovery_role_decomposition'
TRAINER = Path(trainer.__file__).resolve()
ROOT = TRAINER.parents[1]


def test_three_role_jobs_share_sources_and_separate_schedule_from_model_controls():
    plan = json.loads((ROOT / 'research/role_priority/training_plan.json').read_bytes())
    jobs = launcher.validate_jobs(plan)
    assert len(jobs) == 3
    assert {(job.controls['mode'], job.true_release_after_pass) for job in jobs} == {
        ('role', None), ('shared', None), ('shared', 90)}
    assert launcher.model_definition(MODEL, TRAINER) == ('nfl_role_decomposition.py', 'RoleDecompositionModel')
    settings = dict(root='runs', python=sys.executable, trainer=str(TRAINER), cache='cache',
                    batch_size=64, workers=0, threads=1)
    identities = []
    for job in jobs:
        assert (job.model, job.loss, job.epochs, job.seed) == (MODEL, 'discovery', 120, 0)
        launcher.validate_trainer_options([job], TRAINER)
        command = launcher.build_command(job, settings, 0)
        assert launcher.command_option(command, '--model') == MODEL
        assert launcher.command_option(command, '--loss') == 'discovery'
        assert json.loads(launcher.command_option(command, '--controls')) == {'mode': job.controls['mode']}
        switch = launcher.command_option(command, '--true-release-after-pass')
        assert switch == ('90' if job.true_release_after_pass is not None else None)
        assert ('true_release_after_pass' in launcher.job_spec(job)) == (switch is not None)
        model = trainer.make_model(job.model, hidden_dim=16, feature_multiplier=2, heads=4, layers=1,
                                   **job.controls)
        assert isinstance(model, RoleDecompositionModel) and model.mode == job.controls['mode']
        identities.append(launcher.training_source_hashes(TRAINER, ROOT, [job]))
    assert identities[0] == identities[1] == identities[2]
    required = {'scripts/train_leading.py', 'src/nfl_role_decomposition.py', 'src/nfl_champion_context.py',
                'src/nfl_champion.py', 'src/nfl_robust_losses.py', 'src/nfl_leading_dataset.py', jobs[0].normalization}
    assert required <= identities[0].keys()


@pytest.mark.parametrize('bad', [-1, True, 1.5, '90'])
def test_invalid_schedule_fails_at_plan_validation(bad):
    with pytest.raises(ValueError, match='true_release_after_pass'):
        launcher.validate_jobs([dict(name='invalid', model=MODEL, loss='discovery', true_release_after_pass=bad)])


@pytest.mark.parametrize('loss', [None, 'temporal_huber'])
def test_role_family_requires_discovery_in_launcher_and_trainer(loss, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='requires loss=discovery'):
        launcher.validate_jobs([dict(name='invalid', model=MODEL, loss=loss)])
    output = tmp_path / 'run'
    flags = [] if loss is None else ['--loss', loss]
    monkeypatch.setattr(sys, 'argv', [str(TRAINER), '--model', MODEL, '--device', 'cpu', '--output', str(output), *flags])
    with pytest.raises(ValueError, match='Discovery model requires'):
        trainer.main()
    assert not output.exists()


def test_true_release_switch_matches_native_samples_and_restores_from_pass(synthetic):
    ref, cfg, frame, data = synthetic
    assert cfg.frame_shift_rate == .675
    scheduled = LeadingPlayDataset(ref, cfg, frame, data, train=True, seed=0)
    legacy = LeadingPlayDataset(ref, cfg, frame, data, train=True, seed=0)
    native = LeadingPlayDataset(ref, cfg, frame, data, train=True, seed=0)
    native.source.frame_shift_rate = 0.
    validation = LeadingPlayDataset(ref, cfg, frame, data)
    validation_samples = [validation[i] for i in range(len(validation))]
    config_before = dict(cfg)
    saw_augmented_boundary = False

    for epoch in (1, 90, 91, 120, 90):
        trainer.set_training_pass(scheduled, epoch, 90)
        trainer.set_training_pass(legacy, epoch)
        native.epoch = epoch
        assert scheduled.source.frame_shift_rate == (.675 if epoch <= 90 else 0.)
        for index in range(len(scheduled)):
            baseline = legacy[index]
            current = scheduled[index]
            if epoch <= 90:
                assert_samples_equal(current, baseline)
            else:
                assert_samples_equal(current, native[index])
                assert current['forecast_shift'].item() == 0
            saw_augmented_boundary |= baseline['forecast_shift'].item() > 0
    assert saw_augmented_boundary and cfg == config_before
    assert validation.source.frame_shift_rate == legacy.source.frame_shift_rate == .675
    for index, sample in enumerate(validation_samples):
        assert_samples_equal(validation[index], sample)

    # First iteration after resuming checkpoint 90 starts on pass 91 in a fresh dataset.
    restored = LeadingPlayDataset(ref, cfg, frame, data, train=True, seed=0)
    trainer.set_training_pass(restored, 91, 90)
    trainer.set_training_pass(scheduled, 91, 90)
    for index in range(len(scheduled)):
        assert_samples_equal(restored[index], scheduled[index])


def test_fresh_loader_workers_see_switch(synthetic):
    ref, cfg, frame, data = synthetic
    training = LeadingPlayDataset(ref, cfg, frame, data, train=True, seed=0)
    loader = torch.utils.data.DataLoader(training, batch_size=len(training), num_workers=1,
                                         multiprocessing_context='fork', collate_fn=trainer.leading_collate)
    for epoch in (90, 91):
        trainer.set_training_pass(training, epoch, 90)
        actual, = list(loader)
        expected = trainer.leading_collate([training[i] for i in range(len(training))])
        assert_samples_equal(actual, expected)
        if epoch == 91:
            assert actual['forecast_shift'].count_nonzero().item() == 0
