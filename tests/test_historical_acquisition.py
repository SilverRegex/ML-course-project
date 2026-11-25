"""Local payload mocks only: no Kaggle import, credentials, or external requests."""

import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
import requests

import fetch_historical as acquisition


CSV = b'gameId,week\n2018090600,1\n'


class Response:
    def __init__(self, body=b'', headers=None, status=200):
        self.body = body
        self.headers = dict(headers or {})
        self.status_code = status
        self.request = SimpleNamespace(url='https://local.invalid/object', headers={'Accept-Encoding': 'gzip'})
        self.closed = False

    def iter_content(self, chunk_size):
        yield b''
        for start in range(0, len(self.body), 3):
            yield self.body[start:start + 3]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('External network is forbidden for acquisition unit tests')
    monkeypatch.setattr(requests.sessions.Session, 'request', forbidden)


@pytest.fixture
def locations(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    folder = tmp_path / 'downloads'
    folder.mkdir()
    monkeypatch.setattr(acquisition, 'RAW', raw)
    monkeypatch.setattr(acquisition, 'PILOT', tmp_path / 'pilot')
    monkeypatch.setattr(acquisition, 'LOG', tmp_path / 'events.log')
    return raw, folder


def range_mock(monkeypatch, body, *, mutate=None):
    seen = []
    def get(url, headers, stream, timeout):
        assert url == 'https://local.invalid/object'
        assert headers['Accept-Encoding'] == 'identity'
        assert headers['If-Range'] in ('"version-1"', 'Wed, 25 Nov 2026 00:00:00 GMT')
        start, end = map(int, headers['Range'].removeprefix('bytes=').split('-'))
        part = body[start:end + 1]
        response = Response(part, {'Content-Range': f'bytes {start}-{end}/{len(body)}',
                                   'Content-Length': str(len(part)), 'ETag': '"version-1"',
                                   'Last-Modified': 'Wed, 25 Nov 2026 00:00:00 GMT'}, status=206)
        if mutate:
            mutate(response)
        seen.append(response)
        return response
    monkeypatch.setattr(requests, 'get', get)
    return seen


def initial_range_response(body):
    return Response(headers={'Content-Length': str(len(body)), 'Accept-Ranges': 'bytes', 'ETag': '"version-1"'})


def test_ordinary_streaming_headers_size_hash_and_close(locations):
    _, folder = locations
    response = Response(CSV, {'Content-Length': str(len(CSV)), 'Content-Type': 'text/csv',
                              'ETag': '"version-1"', 'X-Unlisted': 'omit'})
    transport = {}
    target = folder / 'games.csv'
    acquisition.download_response(response, target, 8, transport)
    assert target.read_bytes() == CSV and response.closed
    assert transport['mode'] == 'ordinary bounded streaming; transport below 50MB'
    assert transport['actual_transfer_content_length'] == len(CSV)
    assert 'X-Unlisted' not in transport['headers']
    assert acquisition.digest(target) == hashlib.sha256(CSV).hexdigest()


def test_urllib3_style_streaming(locations):
    _, folder = locations
    reader = io.BytesIO(CSV)
    response = SimpleNamespace(headers={'Content-Length': str(len(CSV))}, status_code=200,
                               read=reader.read, close=reader.close)
    acquisition.download_response(response, folder / 'games.csv', 8, {})
    assert reader.closed
    assert (folder / 'games.csv').read_bytes() == CSV


@pytest.mark.parametrize('headers,status', [({}, 200), ({'Content-Length': 'unknown'}, 200),
                                           ({'Content-Length': '0'}, 200),
                                           ({'Content-Length': '2000000000'}, 200),
                                           ({'Content-Length': '2', 'Content-Encoding': 'gzip'}, 200),
                                           ({'Content-Length': '2'}, 206), ({'Content-Length': '2'}, 403)])
def test_invalid_initial_headers_fail_before_writing(locations, headers, status):
    _, folder = locations
    target = folder / 'games.csv'
    response = Response(b'xx', headers, status)
    with pytest.raises(acquisition.AcquisitionError):
        acquisition.download_response(response, target, 8, {})
    assert response.closed and not target.exists()


@pytest.mark.parametrize('body', [b'x', b'xxx'])
def test_stream_length_mismatch_fails(locations, body):
    _, folder = locations
    response = Response(body, {'Content-Length': '2'})
    with pytest.raises(acquisition.AcquisitionError, match='Content-Length'):
        acquisition.download_response(response, folder / 'games.csv', 8, {})
    assert response.closed


def test_stream_deadline_and_existing_file_are_not_ignored(locations, monkeypatch):
    _, folder = locations
    target = folder / 'games.csv'
    response = Response(CSV, {'Content-Length': str(len(CSV))})
    times = iter([0., 601.])
    monkeypatch.setattr(acquisition.time, 'monotonic', lambda: next(times))
    with pytest.raises(acquisition.AcquisitionError, match='deadline'):
        acquisition.download_response(response, target, 8, {})
    target.write_bytes(b'keep')
    with pytest.raises(acquisition.AcquisitionError, match='refusing overwrite'):
        acquisition.download_response(response, target, 8, {})
    assert target.read_bytes() == b'keep'


def test_parallel_ranges_are_disjoint_and_reassemble_exactly(locations, monkeypatch):
    _, folder = locations
    body = bytes(range(31))
    seen = range_mock(monkeypatch, body)
    response = initial_range_response(body)
    target = folder / 'games.csv'
    acquisition.ranges_download(response, target, len(body), 8)
    assert target.read_bytes() == body and response.closed
    assert len(seen) == 8 and all(item.closed for item in seen)
    assert not list(folder.glob('*.range*'))


def test_actual_transfer_length_controls_parallel_choice(locations, monkeypatch):
    _, folder = locations
    monkeypatch.setattr(acquisition, 'PARALLEL_THRESHOLD', len(CSV))
    range_mock(monkeypatch, CSV)
    transport = {}
    acquisition.download_response(initial_range_response(CSV), folder / 'games.csv', 4, transport)
    assert transport['mode'] == 'parallel disjoint byte ranges'
    assert transport['range_workers'] == 4
    assert (folder / 'games.csv').read_bytes() == CSV


@pytest.mark.parametrize('field,value', [('Content-Range', 'bytes 0-0/999'),
                                       ('Content-Length', '999'), ('ETag', '"version-2"'),
                                       ('ETag', None), ('Content-Encoding', 'gzip'),
                                       ('status', 200), ('short_body', True), ('long_body', True)])
def test_bad_range_responses_never_produce_assembled_file(locations, monkeypatch, field, value):
    _, folder = locations
    def mutate(response):
        if field == 'status':
            response.status_code = value
        elif field == 'short_body':
            response.body = response.body[:-1]
        elif field == 'long_body':
            response.body += b'!'
        elif value is None:
            response.headers.pop(field)
        else:
            response.headers[field] = value
    range_mock(monkeypatch, CSV, mutate=mutate)
    target = folder / 'games.csv'
    with pytest.raises(acquisition.AcquisitionError):
        acquisition.ranges_download(initial_range_response(CSV), target, len(CSV), 4)
    assert not target.exists()


@pytest.mark.parametrize('headers', [{}, {'Accept-Ranges': 'none'}, {'Accept-Ranges': 'bytes'},
                                    {'Accept-Ranges': 'bytes', 'ETag': 'W/"weak"'},
                                    {'Accept-Ranges': 'bytes', 'ETag': '"v"', 'Content-Encoding': 'gzip'}])
def test_ranges_require_capability_and_usable_identity(locations, headers):
    _, folder = locations
    with pytest.raises(acquisition.AcquisitionError):
        acquisition.ranges_download(Response(headers=headers), folder / 'games.csv', len(CSV), 4)
    assert not (folder / 'games.csv').exists()


def test_weak_etag_falls_back_to_last_modified(locations, monkeypatch):
    _, folder = locations
    range_mock(monkeypatch, CSV)
    response = initial_range_response(CSV)
    response.headers.update(ETag='W/"weak"', **{'Last-Modified': 'Wed, 25 Nov 2026 00:00:00 GMT'})
    acquisition.ranges_download(response, folder / 'games.csv', len(CSV), 4)
    assert (folder / 'games.csv').read_bytes() == CSV


def test_plain_csv_is_parsed_and_recorded(locations):
    raw, folder = locations
    (folder / 'games.csv').write_bytes(CSV)
    result = acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert result['state'] == 'complete' and (raw / 'games.csv').read_bytes() == CSV
    assert result['sha256'] == hashlib.sha256(CSV).hexdigest()
    assert result['schema']['columns'] == ['gameId', 'week']
    assert result['schema']['row_count'] == 1
    assert result['transport']['server_auto_compressed'] is False


def test_zip_stream_crc_size_and_csv_schema(locations):
    raw, folder = locations
    with zipfile.ZipFile(folder / 'games.csv.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('games.csv', CSV)
    result = acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert result['transport']['server_auto_compressed'] is True
    assert len(result['transport']['zip_crc32']) == 8
    assert (raw / 'games.csv').read_bytes() == CSV
    assert result['transport']['downloaded_sha256'] == acquisition.digest(folder / 'games.csv.zip')


@pytest.mark.parametrize('members', [['other.csv'], ['games.csv', 'extra.csv'], ['../games.csv'],
                                    ['nested/games.csv'], ['/games.csv']])
def test_unexpected_zip_members_are_rejected_without_extraction(locations, members):
    raw, folder = locations
    with zipfile.ZipFile(folder / 'games.csv.zip', 'w') as archive:
        for member in members:
            archive.writestr(member, CSV)
    with pytest.raises(acquisition.AcquisitionError, match='archive members'):
        acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert not (raw / 'games.csv').exists()
    assert not (folder / 'games.csv.extracted').exists()


def test_zip_crc_corruption_is_not_published(locations):
    raw, folder = locations
    archive_path = folder / 'games.csv.zip'
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('games.csv', CSV)
    content = archive_path.read_bytes()
    position = content.index(CSV)
    archive_path.write_bytes(content[:position] + b'!' + content[position + 1:])
    with pytest.raises(zipfile.BadZipFile, match='CRC'):
        acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert not (raw / 'games.csv').exists()


@pytest.mark.parametrize('zipped', [False, True])
def test_listed_csv_size_mismatch_is_not_published(locations, zipped):
    raw, folder = locations
    if zipped:
        with zipfile.ZipFile(folder / 'games.csv.zip', 'w') as archive:
            archive.writestr('games.csv', CSV)
    else:
        (folder / 'games.csv').write_bytes(CSV)
    with pytest.raises(acquisition.AcquisitionError, match='listing'):
        acquisition.finish_csv('games.csv', folder, len(CSV) + 1, {})
    assert not (raw / 'games.csv').exists()


@pytest.mark.parametrize('body', [b'', b'a,a\n1,2\n', b',b\n1,2\n', b'a,b\n',
                                b'a,b\n1,2,3\n', b'a,b\n1\n', b'a,b\n"unterminated,2\n'])
def test_malformed_csv_headers_and_rows_are_rejected(locations, body):
    raw, folder = locations
    (folder / 'games.csv').write_bytes(body)
    with pytest.raises((acquisition.AcquisitionError, csv.Error)):
        acquisition.finish_csv('games.csv', folder, max(1, len(body)), {})
    assert not (raw / 'games.csv').exists()


def test_bom_and_explicit_empty_fields_are_valid_nulls(locations):
    _, folder = locations
    path = folder / 'games.csv'
    path.write_bytes(b'\xef\xbb\xbfa,b\n1,\n2,NA\n')
    schema = acquisition.csv_schema(path)
    assert schema['columns'] == ['a', 'b'] and schema['null_counts'] == {'a': 0, 'b': 2}


def test_existing_final_csv_is_immutable(locations):
    raw, folder = locations
    raw.mkdir()
    target = raw / 'games.csv'
    target.write_bytes(CSV)
    inode = target.stat().st_ino
    (folder / 'games.csv').write_bytes(CSV)
    acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert target.stat().st_ino == inode
    (folder / 'games.csv').write_bytes(CSV.replace(b',1', b',2'))
    with pytest.raises(acquisition.AcquisitionError, match='refusing overwrite'):
        acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert target.read_bytes() == CSV


def test_all_low_level_write_apis_reject_workspace_escape(locations, monkeypatch):
    _, folder = locations
    outside = acquisition.ROOT.parent / 'cpu_historical_forbidden_file'
    assert not outside.exists()
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.write_json(outside, {})
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.download_response(Response(CSV, {'Content-Length': str(len(CSV))}), outside, 4, {})
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.ranges_download(initial_range_response(CSV), outside, len(CSV), 4)
    (folder / 'games.csv').write_bytes(CSV)
    monkeypatch.setattr(acquisition, 'RAW', outside)
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.finish_csv('games.csv', folder, len(CSV), {})
    assert not outside.exists()


def test_symlinked_write_destinations_are_rejected(locations, tmp_path):
    _, folder = locations
    escape = tmp_path / 'escape'
    escape.symlink_to(acquisition.ROOT.parent, target_is_directory=True)
    target = escape / 'cpu_historical_forbidden_file'
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.write_json(target, {})
    (folder / 'games.csv.extracted').symlink_to(target)
    (folder / 'games.csv').write_bytes(CSV)
    with pytest.raises(acquisition.AcquisitionError, match='workspace'):
        acquisition.finish_csv('games.csv', folder, len(CSV), {})


def test_urllib3_error_status_is_checked_before_streaming(locations):
    _, folder = locations
    reader = io.BytesIO(b'denied')
    response = SimpleNamespace(headers={'Content-Length': '6'}, status=403,
                               read=reader.read, close=reader.close)
    with pytest.raises(acquisition.AcquisitionError, match='HTTP 200'):
        acquisition.download_response(response, folder / 'games.csv', 8, {})
    assert reader.closed and not (folder / 'games.csv').exists()


def test_sanitized_403_does_not_claim_rules_or_save_response_body():
    error = RuntimeError('raw request internals omitted')
    error.response = SimpleNamespace(status_code=403, text='opaque access denied')
    record = acquisition.safe_error(error)
    assert record['http_status'] == 403
    assert 'cause unconfirmed' in record['reason']
    assert 'opaque' not in json.dumps(record) and 'raw request' not in json.dumps(record)
