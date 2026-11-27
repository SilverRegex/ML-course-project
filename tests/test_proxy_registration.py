"""Exercise champion-proxy registration through the public trainer and launcher paths."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

import run_leading_experiments as launcher
import train_leading as trainer


MODEL = 'discovery_champion_proxy'
TRAINER = Path(trainer.__file__).resolve()
ROOT = TRAINER.parents[1]


def test_proxy_launcher_command_and_trainer_factory():
    from nfl_proxy_champion import ChampionProxyModel

    controls = {'proxy': 'turn', 'feature_multiplier': 2, 'decoder_dim': 4, 'layers': 1, 'heads': 4}
    job, = launcher.validate_jobs([dict(name='proxy', model=MODEL, loss='discovery',
                                        hidden_dim=32, controls=controls)])
    settings = dict(root='runs', trainer=str(TRAINER), python=sys.executable, cache='cache',
                    batch_size=2, workers=0, threads=1)
    command = launcher.build_command(job, settings, 0)
    assert launcher.command_option(command, '--model') == MODEL
    assert launcher.command_option(command, '--loss') == 'discovery'
    assert json.loads(launcher.command_option(command, '--controls')) == controls
    assert launcher.command_option(command, '--hidden-dim') == '32'
    trainer.validate_training_family(job.model, job.loss, 0., 'cpu')
    with patch('nfl_proxy_champion.ChampionProxyModel', wraps=ChampionProxyModel) as constructor:
        model = trainer.make_model(job.model, hidden_dim=job.hidden_dim, **job.controls)
    constructor.assert_called_once_with(hidden_dim=32, **controls)
    assert isinstance(model, ChampionProxyModel)


@pytest.mark.parametrize('loss', [None, 'temporal_huber', 'gaussian'])
def test_proxy_requires_discovery_loss_before_allocation(loss, tmp_path, monkeypatch):
    row = dict(name='proxy', model=MODEL)
    flags = []
    if loss is not None:
        row['loss'] = loss
        flags = ['--loss', loss]
    with pytest.raises(ValueError, match='requires loss=discovery'):
        launcher.validate_jobs([row])
    output = tmp_path / 'never-created'
    monkeypatch.setattr(sys, 'argv', [str(TRAINER), '--output', str(output), '--model', MODEL,
                                      '--device', 'cpu', *flags])
    with pytest.raises(ValueError, match='Discovery model requires its declared objective'):
        trainer.main()
    assert not output.exists()


def test_proxy_dependencies_are_pinned_to_the_launch_and_replay_identity():
    job = launcher.Job(name='proxy', model=MODEL, loss='discovery',
                       normalization='research/discovery_20261127_normalization.json')
    assert launcher.model_definition(MODEL, TRAINER) == ('nfl_proxy_champion.py', 'ChampionProxyModel')
    hashes = launcher.training_source_hashes(TRAINER, ROOT, [job])
    required = {'scripts/train_leading.py', 'scripts/fit_leading_normalization.py', job.normalization,
                'src/nfl_proxy_champion.py', 'src/nfl_champion.py', 'src/nfl_leading_dataset.py',
                'src/nfl_exploration_common.py', 'src/nfl_leading_objectives.py', 'src/nfl_losses.py',
                'src/nfl_robust_losses.py'}
    assert {name: hashes[name] for name in required} == {name: launcher.digest(ROOT / name) for name in required}
    assert launcher.model_source_hashes([job], ROOT) == {'src/nfl_proxy_champion.py': hashes['src/nfl_proxy_champion.py']}
    for name in ('champion', 'discovery_receiver_response'):
        other = launcher.Job(name='control', model=name)
        assert 'src/nfl_proxy_champion.py' not in launcher.training_source_hashes(TRAINER, ROOT, [other])
