"""Guard the upload archive, model provenance and final-data staging rules."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

import prepare_kaggle_bundle as staging


@pytest.fixture
def final_run(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    conditions = {'training_weeks': list(range(1, 19)), 'validation_plays': 0}
    (run / 'conditions.json').write_text(json.dumps(conditions))
    (run / 'final.pt').write_bytes(b'locally generated test checkpoint')
    (run / 'result.json').write_text(json.dumps({
        'smoke_only': False, 'conditions': conditions,
        'checkpoint_sha256': hashlib.sha256((run / 'final.pt').read_bytes()).hexdigest()}))
    return run


def invoke(monkeypatch, run, output, *arguments):
    monkeypatch.setattr(sys, 'argv', ['prepare_kaggle_bundle.py', '--run', str(run),
                                      '--output', str(output), '--kind', 'reference', *arguments])
    staging.main()


def test_final_bundle_has_top_level_code_archive_and_exact_checksums(final_run, tmp_path, monkeypatch):
    output = tmp_path / 'staged'
    invoke(monkeypatch, final_run, output, '--owner', 'course-test-user')
    dataset = output / 'dataset'
    assert not (dataset / 'src').exists()  # CLI would skip an unarchived directory.
    with zipfile.ZipFile(dataset / 'code.zip') as archive:
        names = archive.namelist()
        assert 'src/nfl_reference_predict.py' in names
        assert 'src/nfl_neural_predict.py' in names
        assert 'src/nfl_sequence.py' in names
        for name in names:
            assert archive.read(name) == (staging.ROOT / name).read_bytes()
            assert archive.getinfo(name).date_time == (1980, 1, 1, 0, 0, 0)
    manifest = json.loads((dataset / 'bundle_manifest.json').read_text())
    assert manifest['final_all_data_model'] is True
    for name, expected in manifest['files_sha256'].items():
        assert hashlib.sha256((dataset / name).read_bytes()).hexdigest() == expected
    metadata = json.loads((output / 'notebook/kernel-metadata.json').read_text())
    assert metadata['is_private'] is True
    assert metadata['enable_internet'] is False
    assert metadata['dataset_sources'] == ['course-test-user/nfl-course-trajectory-model']
    assert metadata['competition_sources'] == ['nfl-big-data-bowl-2026-prediction']
    license_metadata = json.loads((dataset / 'dataset-metadata.json').read_text())
    assert license_metadata['licenses'] == [{'name': 'other'}]


def test_model_archive_is_deterministic(final_run, tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    invoke(monkeypatch, final_run, first)
    invoke(monkeypatch, final_run, second)
    assert (first / 'dataset/code.zip').read_bytes() == (second / 'dataset/code.zip').read_bytes()


@pytest.mark.parametrize('invalid', ['smoke', 'missing_week', 'validation'])
def test_final_bundle_refuses_unqualified_models(final_run, tmp_path, monkeypatch, invalid):
    if invalid == 'smoke':
        result = json.loads((final_run / 'result.json').read_text())
        result['smoke_only'] = True
        (final_run / 'result.json').write_text(json.dumps(result))
    else:
        conditions = json.loads((final_run / 'conditions.json').read_text())
        if invalid == 'missing_week':
            conditions['training_weeks'] = list(range(1, 17))
        else:
            conditions['validation_plays'] = 1
        (final_run / 'conditions.json').write_text(json.dumps(conditions))
    with pytest.raises(ValueError):
        invoke(monkeypatch, final_run, tmp_path / 'refused')
    assert not (tmp_path / 'refused').exists()


def test_final_bundle_rejects_checkpoint_modified_after_completion(final_run, tmp_path, monkeypatch):
    (final_run / 'final.pt').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='checksum'):
        invoke(monkeypatch, final_run, tmp_path / 'refused')


def test_validation_checkpoint_requires_explicit_verification_flag(final_run, tmp_path, monkeypatch):
    (final_run / 'final.pt').rename(final_run / 'best.pt')
    with pytest.raises(ValueError, match='Expected all-data'):
        invoke(monkeypatch, final_run, tmp_path / 'refused')
    invoke(monkeypatch, final_run, tmp_path / 'verified', '--allow-validation-model')
    manifest = json.loads((tmp_path / 'verified/dataset/bundle_manifest.json').read_text())
    assert manifest['final_all_data_model'] is False
