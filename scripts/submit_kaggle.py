"""Submit a verified final bundle and retain exact Kaggle versions and receipts.

Credentials are loaded by the official Kaggle client, never supplied as script
arguments. Existing receipts resume polling without pushing or submitting again.
The private model dataset must already be uploaded and ready.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=str) + '\n')
    temporary.replace(path)


def safe_error(error):
    # API errors can contain signed storage URLs. Retain the diagnosis only.
    text = re.sub(r'KGAT_[A-Za-z0-9_-]+', '[REDACTED]', str(error))
    return re.sub(r'https?://[^\s"\'<>]+', '[URL REDACTED]', text)


def emit(event, **fields):
    print(json.dumps({'time_utc': utc_now(), 'event': event, **fields}), flush=True)


def wait_kernel(api, kernel, records, timeout, interval):
    started = time.monotonic()
    while True:
        response = api.kernels_status(kernel)
        payload = {'checked_at_utc': utc_now(), 'kernel': kernel,
                   'status': response.status.name,
                   'failure_message': response.failure_message}
        save(records / 'kernel_status.json', payload)
        emit('kernel_status', **payload)
        if response.status.name == 'COMPLETE':
            return
        if response.status.name in {'ERROR', 'CANCEL_REQUESTED', 'CANCEL_ACKNOWLEDGED'}:
            try:
                (records / 'kernel_execution.log').write_text(api.kernels_logs(kernel))
            except Exception as error:
                emit('failure_log_download_error', error=safe_error(error))
            raise RuntimeError(f'Kernel failed: {response.failure_message}')
        if time.monotonic() - started > timeout:
            raise TimeoutError('Kernel has not finished; rerun this command to resume polling')
        time.sleep(interval)


def verify_outputs(api, kernel, output, local_submission, records):
    api.kernels_output(kernel, str(output),
                       file_pattern=r'(^submission\.parquet$|^inference_environment\.json$|.*\.log$)',
                       quiet=True)
    remote = pd.read_parquet(output / 'submission.parquet')
    local = pd.read_parquet(local_submission)
    if list(remote.columns) != ['id', 'x', 'y'] or remote.id.duplicated().any():
        raise ValueError('Kaggle mock submission columns or row IDs are invalid')
    if len(remote) != len(local) or set(remote.id) != set(local.id):
        raise ValueError('Kaggle mock submission does not cover the local request IDs')
    joined = local.merge(remote, on='id', validate='one_to_one', suffixes=('_local', '_kaggle'))
    expected = joined[['x_local', 'y_local']].to_numpy()
    actual = joined[['x_kaggle', 'y_kaggle']].to_numpy()
    if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=0, atol=1e-3):
        raise ValueError('Kaggle mock predictions differ from verified local serving by more than 0.001 yards')
    environment = json.loads((output / 'inference_environment.json').read_text())
    (records / 'kernel_execution.log').write_text(api.kernels_logs(kernel))
    save(records / 'inference_environment.json', environment)
    payload = {'verified_at_utc': utc_now(), 'kernel': kernel, 'rows': len(remote),
               'request_ids_exact_set': True, 'finite': True,
               'max_coordinate_difference_yards': float(np.max(np.abs(actual - expected))),
               'absolute_tolerance_yards': 1e-3,
               'submission_sha256': hashlib.sha256((output / 'submission.parquet').read_bytes()).hexdigest(),
               'purpose': 'Kaggle runtime public mock inference; not hidden-data scoring'}
    save(records / 'kernel_verification.json', payload)
    emit('mock_verification_complete', **payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-submission', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=7200)
    parser.add_argument('--poll-interval', type=int, default=20)
    args = parser.parse_args()
    if not 5 <= args.poll_interval <= 60 or args.timeout <= 0:
        raise ValueError('Use a positive timeout and a polling interval of 5–60 seconds')
    for path in (args.bundle, args.records, args.output, args.local_submission):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError('Submission files and records must remain in the project workspace')
    args.records.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.bundle / 'dataset'
    notebook = args.bundle / 'notebook'
    manifest = json.loads((dataset / 'bundle_manifest.json').read_text())
    metadata = json.loads((notebook / 'kernel-metadata.json').read_text())
    if not manifest['final_all_data_model'] or not metadata['is_private']:
        raise ValueError('Expected a final all-label model and private inference notebook')
    for name, expected in manifest['files_sha256'].items():
        if hashlib.sha256((dataset / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Bundle checksum mismatch: {name}')

    import kaggle
    api = kaggle.api
    owner = api.get_config_value('username')
    if metadata['id'].split('/')[0] != owner:
        raise ValueError('Authenticated Kaggle owner differs from notebook metadata')
    dataset_parts = metadata['dataset_sources'][0].split('/')
    if len(dataset_parts) not in (2, 3):
        raise ValueError('Expected an owner/dataset identifier with an optional version')
    dataset_id = '/'.join(dataset_parts[:2])
    status = json.loads(api.dataset_status(dataset_id, format='json'))
    save(args.records / 'dataset_status.json', status)
    if status['status'] != 'ready':
        raise RuntimeError(f'Dataset is not ready: {status["status"]}')
    version = int(dataset_parts[2]) if len(dataset_parts) == 3 else status['current_version_number']
    metadata['dataset_sources'] = [f'{dataset_id}/{version}']
    save(notebook / 'kernel-metadata.json', metadata)
    save(args.records / 'kernel-metadata.json', metadata)
    receipt_path = args.records / 'kernel_push.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
    else:
        receipt = api.kernels_push(str(notebook), timeout='1800').to_dict()
        save(receipt_path, receipt)
    if receipt.get('error') or any(receipt.get(key) for key in (
            'invalidDatasetSources', 'invalidCompetitionSources', 'invalidKernelSources')):
        raise RuntimeError(f'Kaggle refused notebook metadata: {receipt}')
    kernel_ref = receipt['ref'].removeprefix('/code/')
    kernel_version = receipt['versionNumber']
    if kernel_ref != metadata['id'] or kernel_version < 1:
        raise ValueError('Kaggle notebook receipt has an unexpected address or version')
    exact_kernel = f'{kernel_ref}/{kernel_version}'
    emit('kernel_saved', kernel=exact_kernel, dataset_version=version)
    wait_kernel(api, exact_kernel, args.records, args.timeout, args.poll_interval)
    verify_outputs(api, exact_kernel, args.output, args.local_submission, args.records)

    receipt_path = args.records / 'submission_create.json'
    if receipt_path.exists():
        submission = json.loads(receipt_path.read_text())
    else:
        submission = api.competition_submit_code(
            'submission.parquet',
            'Full labeled-data fit; seed 0, 97 fixed passes selected by temporal validation',
            competition=manifest['competition'], kernel=kernel_ref,
            kernel_version=kernel_version, quiet=True).to_dict()
        save(receipt_path, submission)
    reference = submission.get('ref')
    if not reference:
        raise RuntimeError(f'No official submission reference: {submission}')
    emit('official_submission_created', reference=reference, receipt=submission)
    started = time.monotonic()
    while True:
        result = api.get_submission(reference)
        payload = result.to_dict()
        # The SDK omits default enum/string fields from to_dict. Keep pending
        # status and unavailable scores explicit in the research record.
        payload.update({'status': result.status.name,
                        'publicScore': result.public_score or None,
                        'privateScore': result.private_score or None,
                        'checkedAtUtc': utc_now(), 'errorDescription': result.error_description})
        save(args.records / 'submission_status.json', payload)
        emit('submission_status', reference=reference, status=result.status.name,
             public_score=result.public_score, private_score=result.private_score,
             error=result.error_description)
        if result.status.name == 'COMPLETE':
            return
        if result.status.name == 'ERROR':
            raise RuntimeError(f'Official scoring failed: {result.error_description}')
        if time.monotonic() - started > args.timeout:
            raise TimeoutError('Scoring is still pending; rerun this command to resume polling')
        time.sleep(args.poll_interval)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        emit('error', type=type(error).__name__, message=safe_error(error))
        raise SystemExit(1)
