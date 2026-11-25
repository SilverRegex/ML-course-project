"""Check resumable delivery and rejection of mismatched Kaggle predictions."""
from enum import Enum
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pandas as pd
import pytest

import submit_kaggle as submission
import upload_kaggle_dataset as upload


class Status(Enum):
    COMPLETE = 1
    ERROR = 2


class Response:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


class FakeApi:
    def __init__(self):
        self.pushes = self.submits = 0

    def get_config_value(self, name):
        return 'test-owner'

    def dataset_status(self, dataset, format):
        assert dataset == 'test-owner/model'
        # Version 2 was uploaded later; a resume must keep version 1 pinned.
        return json.dumps({'status': 'ready', 'current_version_number': 2})

    def kernels_push(self, folder, timeout):
        self.pushes += 1
        metadata = json.loads((Path(folder) / 'kernel-metadata.json').read_text())
        assert metadata['dataset_sources'] == ['test-owner/model/1']
        return Response({'ref': '/code/test-owner/inference', 'versionNumber': 1})

    def kernels_status(self, kernel):
        assert kernel == 'test-owner/inference/1'
        return SimpleNamespace(status=Status.COMPLETE, failure_message='')

    def kernels_output(self, kernel, path, **kwargs):
        output = Path(path)
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'id': ['b', 'a'], 'x': [2., 1.], 'y': [4., 3.]}).to_parquet(
            output / 'submission.parquet', index=False)
        (output / 'inference_environment.json').write_text('{}')

    def kernels_logs(self, kernel):
        return 'fixture execution log\n'

    def competition_submit_code(self, *args, **kwargs):
        self.submits += 1
        assert kwargs['kernel'] == 'test-owner/inference'
        assert kwargs['kernel_version'] == 1
        return Response({'ref': 12345, 'message': 'Submitted'})

    def get_submission(self, reference):
        assert reference == 12345
        result = Response({'ref': reference, 'status': 'complete', 'publicScore': '0.5'})
        result.status = Status.COMPLETE
        result.public_score = '0.5'
        result.private_score = ''
        result.error_description = ''
        return result


def test_restart_keeps_dataset_version_and_does_not_submit_twice(tmp_path, monkeypatch):
    bundle, records, output = (tmp_path / name for name in ('bundle', 'records', 'output'))
    dataset, notebook = bundle / 'dataset', bundle / 'notebook'
    dataset.mkdir(parents=True)
    notebook.mkdir()
    (dataset / 'model.pt').write_bytes(b'fixture model')
    manifest = {'final_all_data_model': True, 'competition': 'test-competition',
                'files_sha256': {'model.pt': hashlib.sha256(b'fixture model').hexdigest()}}
    (dataset / 'bundle_manifest.json').write_text(json.dumps(manifest))
    (notebook / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'test-owner/inference', 'is_private': True,
        'dataset_sources': ['test-owner/model/1']}))
    local = tmp_path / 'local.parquet'
    pd.DataFrame({'id': ['a', 'b'], 'x': [1., 2.], 'y': [3., 4.]}).to_parquet(local)
    api = FakeApi()
    monkeypatch.setitem(sys.modules, 'kaggle', SimpleNamespace(api=api))
    monkeypatch.setattr(submission, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['submit_kaggle.py', '--bundle', str(bundle),
                                    '--records', str(records), '--output', str(output),
                                    '--local-submission', str(local)])
    submission.main()
    submission.main()
    assert api.pushes == api.submits == 1
    verification = json.loads((records / 'kernel_verification.json').read_text())
    assert verification['max_coordinate_difference_yards'] == 0


def test_public_mock_difference_stops_before_submission(tmp_path):
    local = tmp_path / 'local.parquet'
    pd.DataFrame({'id': ['a', 'b'], 'x': [1.1, 2.], 'y': [3., 4.]}).to_parquet(local)
    with pytest.raises(ValueError, match='differ'):
        submission.verify_outputs(FakeApi(), 'test-owner/inference/1', tmp_path, local, tmp_path)


def test_resume_starts_at_server_confirmed_offset(tmp_path, monkeypatch):
    # Exercise the storage protocol without importing the live authenticated
    # Kaggle package; tests must also run on a machine without credentials.
    result_types = SimpleNamespace(COMPLETE=1, EXPIRED=2, INCOMPLETE=3, FAILED=4)
    monkeypatch.setitem(sys.modules, 'kaggle.api.kaggle_api_extended', SimpleNamespace(
        ResumableUploadResult=result_types, TqdmBufferedReader=lambda handle, progress: handle))
    path = tmp_path / 'model.pt'
    path.write_bytes(b'0123456789')
    calls = []

    def put(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(status_code=308, headers={'Range': 'bytes=0-5'})
        assert kwargs['data'].read() == b'6789'
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(upload.requests, 'put', put)
    result = upload.bounded_upload(None, str(path), 'https://example.invalid/upload', True, resume=True)
    assert result == result_types.COMPLETE
    assert calls[1]['headers']['Content-Range'] == 'bytes 6-9/10'
    assert all('timeout' in call for call in calls)


def test_signed_urls_and_access_tokens_are_not_logged():
    error = RuntimeError('request KGAT_fixturetoken failed for https://example.invalid/?Signature=private')
    message = submission.safe_error(error)
    assert 'fixturetoken' not in message
    assert 'Signature' not in message


def test_autoexpanded_code_matches_archive_and_detects_changed_modules(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'submissions/kaggle_inference.py'
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'read_bundle_file')
    namespace = {'io': io, 'zipfile': zipfile}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    archive_path = tmp_path / 'code.zip'
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo('src/example.py', date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, b'example = 1\n')
    original = archive_path.read_bytes()
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(tmp_path / 'code')
    archive_path.unlink()
    assert namespace['read_bundle_file'](tmp_path, 'code.zip') == original
    (tmp_path / 'code/src/example.py').write_text('example = 2\n')
    assert namespace['read_bundle_file'](tmp_path, 'code.zip') != original


@pytest.mark.parametrize('layout', ['competitions/nfl-big-data-bowl-2026-prediction',
                                   'nfl-big-data-bowl-2026-prediction'])
def test_competition_mount_supports_current_and_legacy_layouts(tmp_path, layout):
    source = Path(__file__).resolve().parents[1] / 'submissions/kaggle_inference.py'
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'locate_competition')
    mount = tmp_path / layout
    (mount / 'kaggle_evaluation').mkdir(parents=True)

    def relocated_path(value):
        return tmp_path / value.removeprefix('/kaggle/input/')

    namespace = {'Path': relocated_path, 'os': SimpleNamespace(environ={})}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['locate_competition']() == str(mount)
