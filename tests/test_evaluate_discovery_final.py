"""CPU-only final-pass replay tests, including a standalone ops-directory CLI."""
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

import evaluate_discovery_final as scorer


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


@pytest.fixture
def raw_pair(tmp_path):
    path = tmp_path / 'output_2023_w17.csv'
    path.write_text('game_id,play_id,nfl_id,frame_id,x,y\n'
                    '20,1,80,1,2.3,7.9\n20,1,80,2,3.0,7.9\n20,2,90,1,8.5,10.5\n')
    files = [dict(path='data/raw/train/' + path.name, bytes=path.stat().st_size, sha256=scorer.file_hash(path))]
    plays = pd.DataFrame({'game_id': ['20', '20'], 'play_id': ['1', '2'], 'week': [17, 17]})
    return path, files, plays


def test_raw_coverage_and_subset_gate(raw_pair):
    path, files, plays = raw_pair
    raw, hashes = scorer.read_raw(path.parent, plays, files, False)
    assert len(raw) == 3 and hashes[path.name] == files[0]['sha256']
    with pytest.raises(ValueError, match='coverage'):
        scorer.read_raw(path.parent, plays.iloc[:1], files, False)
    subset, _ = scorer.read_raw(path.parent, plays.iloc[:1], files, True)
    assert list(subset.frame_id) == [1, 2]
    path.write_text(path.read_text().replace('2.3', '2.4'))
    with pytest.raises(ValueError, match='checksum'):
        scorer.read_raw(path.parent, plays, files, True)


@pytest.mark.parametrize('damage', ['extra', 'missing', 'duplicate', 'wrong_player', 'wrong_week',
                                   'label', 'nan_prediction', 'wrong_recorded_score'])
def test_raw_join_and_final_score_fail_closed(raw_pair, damage):
    path, files, plays = raw_pair
    raw, _ = scorer.read_raw(path.parent, plays, files, False)
    frame = raw.assign(pred_x=raw.x, pred_y=raw.y)
    if damage == 'extra':
        frame = pd.concat([frame, frame.iloc[0:1].assign(frame_id=8)])
    elif damage == 'missing':
        frame = frame.iloc[:-1]
    elif damage == 'duplicate':
        frame.iloc[0] = frame.iloc[1]
    elif damage == 'wrong_player':
        frame.loc[0, 'nfl_id'] = 88
    elif damage == 'wrong_week':
        frame.loc[0, 'week'] = 18
    elif damage == 'label':
        frame.loc[0, 'y'] += .001
    elif damage == 'nan_prediction':
        frame.loc[1, 'pred_x'] = np.nan
    recorded = scorer.RMSE_TOLERANCE_YARDS * 1.01 if damage == 'wrong_recorded_score' else 0.
    with pytest.raises(ValueError):
        scorer.score_raw(frame, raw, 0., recorded)


def test_sorted_keyed_parquet_and_immutable_pair(tmp_path, raw_pair):
    path, files, plays = raw_pair
    raw, _ = scorer.read_raw(path.parent, plays, files, False)
    frame = raw.assign(pred_x=raw.x + 1., pred_y=raw.y - 1.).iloc[::-1]
    sorted_frame, score = scorer.score_raw(frame, raw, 1., 1. + scorer.RMSE_TOLERANCE_YARDS / 2)
    assert score == pytest.approx(1.)
    out = tmp_path / 'score'
    scorer.publish(out, sorted_frame, {'score': score})
    assert pd.read_parquet(out / scorer.PREDICTIONS).equals(sorted_frame)
    assert json.loads((out / scorer.REPORT).read_bytes())['prediction_sha256'] == scorer.file_hash(out / scorer.PREDICTIONS)
    for name in (scorer.PREDICTIONS, scorer.REPORT):
        assert (out / name).stat().st_mode & 0o222 == 0
    with pytest.raises(FileExistsError):
        scorer.publish(out, sorted_frame, {'score': 10.})
    assert not list(tmp_path.glob('.final-evaluation-*'))
    with pytest.raises(ValueError):
        scorer.publish(tmp_path / 'invalid', sorted_frame, {'score': np.nan})
    assert not (tmp_path / 'invalid').exists()


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    """Export a synthetic completed CPU run over the real admission split, without training."""
    import export_discovery_final as exporter
    import fit_leading_normalization as normalization
    import train_leading as trainer
    from nfl_training_state import save_training_state

    cache_dir = ROOT / 'data/cache/leading_reference'
    raw_dir = ROOT / 'data/raw/train'
    if not (cache_dir / 'data.pkl').is_file() or not (raw_dir / 'output_2023_w17.csv').is_file():
        pytest.skip('The retained local cache and original raw target CSVs are needed for real-data replay')
    tmp = tmp_path_factory.mktemp('final-replay')
    run = tmp / 'run'
    run.mkdir()
    (run / 'source').mkdir()
    name = 'research/discovery_20261127_normalization.json'
    args = dict(model='discovery_path', controls=dict(direction='endpoint_shape', feature_multiplier=2,
                layers=1, heads=4, dropout=0), hidden_dim=16, epochs=2, ema_start=0, seed=0,
                limit_train_plays=128, limit_val_plays=32, batch_size=64, device='cpu',
                optimizer='radam', loss='discovery', normalization=name)
    manifest = json.loads((cache_dir / 'manifest.json').read_bytes())
    checksum = manifest['cache_sha256']
    contract = normalization.load_contract(ROOT / name, checksum)
    job = trainer.Job(name='identity', model=args['model'], optimizer=args['optimizer'], loss=args['loss'],
                      controls=args['controls'], normalization=name)
    sources = trainer.training_source_hashes(Path(trainer.__file__), workspace=ROOT, jobs=[job])
    for filename in sources:
        dest = run / 'source' / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / filename).read_bytes())
    dependencies = {n: scorer.importlib.metadata.version(n) for n in ('torch', 'numpy', 'pandas')}
    identity = dict(arguments=args, backend='cpu', cache_sha256=checksum, dependencies=dependencies,
                    source_sha256=sources, normalization_contract_sha256=contract['contract_sha256'])
    torch.set_num_threads(1)
    trainer.set_seed(0)
    with (cache_dir / 'data.pkl').open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == normalization.PINNED_CACHE_SHA256 == checksum
        stream.seek(0)
        cache = pickle.load(stream)
    ref, cfg = trainer._load_reference(normalization.SOURCE)
    train, validation = cache['training'].head(128), cache['validation'].head(32)
    dataset = trainer.LeadingPlayDataset(normalization.apply_normalization(ref, contract), cfg, validation, cache['data'])
    model = trainer.make_model(args['model'], hidden_dim=16, **args['controls'])
    ema = trainer.ReferenceEma(model, .9)
    with torch.no_grad():
        next(model.parameters()).add_(.01)
    received = []
    def inspect_forward(_, inputs):
        received.append(set(inputs[0]))
    hook = ema.module.register_forward_pre_hook(inspect_forward)
    loader = trainer.DataLoader(dataset, batch_size=64, collate_fn=trainer.leading_collate)
    score, frame = trainer.evaluate(ema.module, loader, dataset, torch.device('cpu'))
    hook.remove()
    assert received and all(set.isdisjoint(fields, {'target', 'auxiliary_target', 'target_mask'}) for fields in received)
    assert len(frame) == 1205
    conditions = dict(arguments=dict(args, output=str(run)), training_identity=identity, source_sha256=sources,
                      normalization=contract, dependencies=dependencies, cache_sha256=checksum, cache_manifest=manifest,
                      validation_plays=32, training_plays=128, validation_target_rows=len(frame), smoke_only=True,
                      git_commit='synthetic-test-record')
    write_json(run / 'conditions.json', conditions)
    write_json(run / 'split.json', {'training': train.to_dict('records'), 'validation': validation.to_dict('records')})
    write_json(run / 'result.json', dict(conditions=conditions, best_pass=1, best_rmse_yards=score / 2))
    record = dict(total_passes=2, best_pass=1, validation_rmse_yards=score, evaluated_model='ema',
                  best_rmse_yards=score / 2, elapsed_seconds=1.)
    rows = [dict(record, **{'pass': 1, 'validation_rmse_yards': score / 2}), dict(record, **{'pass': 2})]
    (run / 'epochs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write_json(run / 'status.json', dict(rows[-1], state='complete'))
    save_training_state(run / 'training_state', identity=identity, model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                        scheduler=None, scaler=torch.amp.GradScaler('cpu', enabled=False), ema=ema,
                        generator=torch.Generator(), completed_pass=2, best_pass=1, best_score=score / 2,
                        elapsed_seconds=1., include_cuda=False)
    final = tmp / 'final.pt'
    exporter.export_final(run, final, expected_passes=2)
    return tmp, run, final, frame


def test_separate_ops_cli_replays_export(exported):
    tmp, run, checkpoint, expected = exported
    ops = tmp / 'ops'
    ops.mkdir()
    sidecar = ops / 'evaluate_discovery_final.py'
    shutil.copyfile(scorer.__file__, sidecar)
    (ops / 'train_leading.py').write_text('raise AssertionError("Imported ops instead of frozen training source")')
    output = tmp / 'evaluation'
    command = [sys.executable, '-B', str(sidecar), '--checkpoint', str(checkpoint), '--run', str(run),
               '--release', str(ROOT), '--raw-dir', str(ROOT / 'data/raw/train'), '--output-dir', str(output),
               '--threads', '1', '--preflight']
    result = subprocess.run(command, cwd=ops, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=''),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / scorer.REPORT).read_bytes())
    assert report['preflight'] and report['model_kind'] == 'ema'
    assert report['raw_target_rows'] == 1205 and report['validation_plays'] == 32
    assert report['absolute_difference_yards'] <= 1e-12
    assert report['checkpoint_sha256'] == scorer.file_hash(checkpoint)
    assert report['prediction_sha256'] == scorer.file_hash(output / scorer.PREDICTIONS)
    expected[scorer.KEYS] = expected[scorer.KEYS].astype('int64')
    pd.testing.assert_frame_equal(pd.read_parquet(output / scorer.PREDICTIONS), expected.sort_values(scorer.KEYS).reset_index(drop=True))


def test_training_identity_model_and_split_gates(exported):
    _, run, final, _ = exported
    checkpoint = torch.load(final, weights_only=True, map_location='cpu')
    with pytest.raises(ValueError, match='explicit --preflight'):
        scorer.check_run(checkpoint, run, False)
    for key, value in [('selection', 'best'), ('epoch', 1), ('model_kind', 'live'), ('hidden_dim', 32)]:
        with pytest.raises(ValueError, match='fixed-final-pass'):
            scorer.check_run(dict(checkpoint, **{key: value}), run, True)
    different = dict(checkpoint, rmse_yards=999.)
    with pytest.raises(ValueError, match='final-pass RMSE'):
        scorer.check_run(different, run, True)
    altered = copy.deepcopy(checkpoint['conditions'])
    altered['source_sha256']['scripts/train_leading.py'] = '0' * 64
    with pytest.raises(ValueError, match='source identity'):
        scorer.release_modules(ROOT, altered)
    altered['training_identity']['source_sha256']['scripts/train_leading.py'] = '0' * 64
    with pytest.raises(ValueError, match='source checksum'):
        scorer.release_modules(ROOT, altered)


def test_committed_ema_weights_are_verified(exported):
    import train_champion_reference
    from nfl_training_state import load_training_state
    _, run, final, _ = exported
    checkpoint = torch.load(final, weights_only=True, map_location='cpu')
    tensor = next(v for v in checkpoint['state_dict'].values() if isinstance(v, torch.Tensor) and v.is_floating_point())
    tensor.add_(5.)
    with pytest.raises(ValueError, match='Exported weights differ'):
        scorer.validate_exported_weights(checkpoint, run, load_training_state, train_champion_reference._extra_state_equal)


def test_full_retained_validation_coverage_against_weekly_csvs(tmp_path):
    cache = ROOT / 'data/cache/leading_reference'
    if not (cache / 'split.json').is_file() or not (ROOT / 'data/raw/train/output_2023_w18.csv').is_file():
        pytest.skip('The full retained split and original weekly CSVs are required')
    retained = json.loads((cache / 'split.json').read_bytes())
    manifest = json.loads((cache / 'manifest.json').read_bytes())
    split = {k: retained[k] for k in ('training', 'validation')}
    frames = {k: pd.DataFrame(v) for k, v in split.items()}
    write_json(tmp_path / 'split.json', split)
    conditions = dict(cache_manifest=manifest, training_plays=12544, validation_plays=1559)
    val, _ = scorer.validation_split(tmp_path, frames, conditions, False)
    raw, hashes = scorer.read_raw(ROOT / 'data/raw/train', val, manifest['dataset_files'], False)
    assert len(raw) == 62758 and len(raw[scorer.KEYS[:2]].drop_duplicates()) == 1559
    assert set(hashes) == {'output_2023_w17.csv', 'output_2023_w18.csv'}
    split['validation'].pop()
    write_json(tmp_path / 'split.json', split)
    with pytest.raises(ValueError, match='Designated validation split differs'):
        scorer.validation_split(tmp_path, frames, conditions, False)


def test_checksum_failure_precedes_pickle_load(tmp_path, monkeypatch):
    import fit_leading_normalization as normalization
    contract = json.loads((ROOT / 'research/discovery_20261127_normalization.json').read_bytes())
    checksum = contract['parent_cache_sha256']
    manifest = dict(cache_sha256=checksum, cache_bytes=3)
    write_json(tmp_path / 'manifest.json', manifest)
    (tmp_path / 'data.pkl').write_bytes(b'bad')
    def forbidden(stream):
        pytest.fail('Unverified pickle was deserialized')
    monkeypatch.setattr(scorer.pickle, 'load', forbidden)
    conditions = dict(cache_manifest=manifest, normalization=contract, cache_sha256=checksum)
    with pytest.raises(ValueError, match='Cache payload checksum'):
        scorer.load_inputs(tmp_path, conditions, normalization)
