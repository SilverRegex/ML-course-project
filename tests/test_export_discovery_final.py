import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import export_discovery_final as exporter
from nfl_training_state import file_hash, save_training_state


def write_json(path, value):
    path.write_text(json.dumps(value))


def make_run(run, *, use_ema=True):
    run.mkdir()
    source = run / 'source'
    trainer = source / 'scripts/train_leading.py'
    trainer.parent.mkdir(parents=True)
    trainer.write_text('# synthetic trainer snapshot\n')
    name = 'research/discovery_20261127_normalization.json'
    sidecar = source / name
    sidecar.parent.mkdir()
    sidecar.write_bytes((Path(__file__).resolve().parents[1] / name).read_bytes())
    contract = json.loads(sidecar.read_text())
    args = dict(model='champion', hidden_dim=256, controls={}, epochs=2, device='cpu',
                ema_start=0 if use_ema else 2, normalization=name)
    sources = {'scripts/train_leading.py': file_hash(trainer), name: file_hash(sidecar)}
    identity = dict(arguments=args, source_sha256=sources, dependencies={'torch': str(torch.__version__)},
                    cache_sha256=contract['parent_cache_sha256'], backend='cpu',
                    normalization_contract_sha256=contract['contract_sha256'])
    conditions = dict(arguments=dict(args, output=str(run)), training_identity=identity,
                      cache_sha256=identity['cache_sha256'], source_sha256=sources,
                      dependencies=identity['dependencies'], normalization=contract)
    write_json(run / 'conditions.json', conditions)
    write_json(run / 'result.json', dict(conditions=conditions, best_pass=1, best_rmse_yards=.5))
    final = dict(total_passes=2, validation_rmse_yards=.75, evaluated_model='ema' if use_ema else 'live',
                 elapsed_seconds=3., best_pass=1, best_rmse_yards=.5)
    records = [dict(final, **{'pass': i}) for i in (1, 2)]
    records[0]['validation_rmse_yards'] = .5
    (run / 'epochs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    write_json(run / 'status.json', dict(records[-1], state='complete'))
    model = torch.nn.Linear(2, 1)
    ema_model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(2.)
        ema_model.weight.fill_(3.)
    ema = SimpleNamespace(module=ema_model, decay=.9, updates=2) if use_ema else None
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    save_training_state(run / 'training_state', identity=identity, model=model, optimizer=optimizer,
                        scheduler=None, scaler=torch.amp.GradScaler('cpu', enabled=False),
                        ema=ema, generator=torch.Generator(),
                        completed_pass=2, best_pass=1, best_score=.5, elapsed_seconds=3.)


@pytest.mark.parametrize('use_ema', [True, False])
def test_exact_evaluated_state_and_metric(tmp_path, use_ema):
    run, output = tmp_path / 'run', tmp_path / 'final.pt'
    make_run(run, use_ema=use_ema)
    receipt = exporter.export_final(run, output, expected_passes=2)
    checkpoint = torch.load(output, weights_only=True, map_location='cpu')
    model = torch.nn.Linear(2, 1)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    expected = 3. if use_ema else 2.
    assert model.weight.tolist() == [[expected, expected]]
    assert checkpoint['epoch'] == 2 and checkpoint['rmse_yards'] == .75
    assert checkpoint['model_kind'] == ('ema' if use_ema else 'live')
    assert checkpoint['selection'] == 'fixed_final_pass'
    assert checkpoint['conditions'] == json.loads((run / 'conditions.json').read_text())
    assert checkpoint['source_training_state_sha256'] == file_hash(run / 'training_state/pass_000002.pt')
    assert receipt['sha256'] == file_hash(output)
    with pytest.raises(FileExistsError):
        exporter.export_final(run, output)
    assert receipt['sha256'] == file_hash(output)


@pytest.mark.parametrize('damage', ['budget', 'paused', 'score', 'kind', 'source', 'identity',
                                    'state_hash', 'normalization', 'status', 'pass_log', 'stale_state'])
def test_rejects_inconsistent_records(tmp_path, damage):
    run, output = tmp_path / 'run', tmp_path / 'final.pt'
    make_run(run)
    status = json.loads((run / 'status.json').read_text())
    epochs = [json.loads(row) for row in (run / 'epochs.jsonl').read_text().splitlines()]
    conditions = json.loads((run / 'conditions.json').read_text())
    requested = 2
    if damage == 'budget':
        requested = 120
    elif damage == 'paused':
        status['state'] = 'paused'
    elif damage == 'score':
        status['validation_rmse_yards'] = epochs[-1]['validation_rmse_yards'] = float('inf')
    elif damage == 'kind':
        status['evaluated_model'] = epochs[-1]['evaluated_model'] = 'live'
    elif damage == 'source':
        (run / 'source/scripts/train_leading.py').write_text('# changed\n')
    elif damage == 'identity':
        conditions['arguments']['model'] = conditions['training_identity']['arguments']['model'] = 'another'
    elif damage == 'state_hash':
        with (run / 'training_state/pass_000002.pt').open('ab') as stream:
            stream.write(b'corrupted')
    elif damage == 'normalization':
        conditions['normalization']['target_mean']['dx'] += 1.
    elif damage == 'status':
        status['validation_rmse_yards'] += .1
    elif damage == 'pass_log':
        epochs.pop(0)
    elif damage == 'stale_state':
        status['elapsed_seconds'] = epochs[-1]['elapsed_seconds'] = 5.
    write_json(run / 'status.json', status)
    (run / 'epochs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in epochs))
    write_json(run / 'conditions.json', conditions)
    write_json(run / 'result.json', dict(conditions=conditions, best_pass=1, best_rmse_yards=.5))
    with pytest.raises(ValueError):
        exporter.export_final(run, output, expected_passes=requested)
    assert not output.exists()


def test_racing_publisher_keeps_its_artifact(tmp_path, monkeypatch):
    run, output = tmp_path / 'run', tmp_path / 'final.pt'
    make_run(run)
    original_link = exporter.os.link

    def concurrent_link(source, destination):
        destination.write_bytes(b'other completed artifact')
        return original_link(source, destination)

    monkeypatch.setattr(exporter.os, 'link', concurrent_link)
    with pytest.raises(FileExistsError):
        exporter.export_final(run, output)
    assert output.read_bytes() == b'other completed artifact'
    assert not list(tmp_path.glob('.final-pass-*'))
