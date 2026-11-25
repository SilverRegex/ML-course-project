"""Create a private Kaggle dataset with bounded, resumable storage requests.

The official CLI upload has no request timeout. This wrapper uses the same
resumable protocol, suppresses signed URLs in errors, and stores upload state
under runtime/kaggle/tmp. Credentials still come from the official client.
"""
import argparse
import io
import json
import os
from pathlib import Path
import tempfile
from types import MethodType

import requests


ROOT = Path(__file__).resolve().parents[1]


def bounded_upload(api, path, url, quiet, resume=False):
    from kaggle.api.kaggle_api_extended import ResumableUploadResult, TqdmBufferedReader
    from tqdm import tqdm
    file_size = os.path.getsize(path)
    try:
        start_at = 0
        if resume:
            response = requests.put(url, headers={'Content-Length': '0',
                                    'Content-Range': f'bytes */{file_size}'}, timeout=(20, 60))
            if response.status_code in (200, 201):
                return ResumableUploadResult.COMPLETE
            if response.status_code in (404, 410):
                return ResumableUploadResult.EXPIRED
            if response.status_code != 308:
                print(json.dumps({'event': 'resume_failed', 'http_status': response.status_code}), flush=True)
                return ResumableUploadResult.FAILED
            uploaded = response.headers.get('Range')
            if uploaded:
                start_at = int(uploaded.split('-')[-1]) + 1
        headers = {'Content-Length': str(file_size - start_at)}
        if start_at:
            headers['Content-Range'] = f'bytes {start_at}-{file_size - 1}/{file_size}'
        print(json.dumps({'event': 'upload', 'file': Path(path).name,
                          'start_byte': start_at, 'total_bytes': file_size}), flush=True)
        with io.open(path, 'rb', buffering=0) as handle:
            handle.seek(start_at)
            with tqdm(total=file_size, initial=start_at, unit='B', unit_scale=True, disable=quiet) as progress:
                response = requests.put(url, data=TqdmBufferedReader(handle, progress),
                                        headers=headers, timeout=(20, 90))
        if response.status_code in (200, 201):
            return ResumableUploadResult.COMPLETE
        if response.status_code in (308, 503):
            return ResumableUploadResult.INCOMPLETE
        print(json.dumps({'event': 'upload_failed', 'http_status': response.status_code}), flush=True)
        return ResumableUploadResult.FAILED
    except requests.RequestException as error:
        print(json.dumps({'event': 'upload_connection_error', 'type': type(error).__name__}), flush=True)
        return ResumableUploadResult.INCOMPLETE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if any(not path.resolve().is_relative_to(ROOT) for path in (args.dataset, args.receipt)):
        raise ValueError('Upload files and records must remain in the workspace')
    temporary = ROOT / 'runtime/kaggle/tmp'
    temporary.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(temporary)
    tempfile.tempdir = str(temporary)
    import kaggle
    from submit_kaggle import safe_error
    api = kaggle.api
    api.upload_complete = MethodType(bounded_upload, api)
    try:
        response = api.dataset_create_new(str(args.dataset), public=False, quiet=False)
        payload = response.to_dict()
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(payload, indent=2) + '\n')
        print(json.dumps(payload), flush=True)
        if payload.get('error'):
            raise RuntimeError(payload['error'])
    except Exception as error:
        print(json.dumps({'event': 'error', 'type': type(error).__name__,
                          'message': safe_error(error)}), flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
