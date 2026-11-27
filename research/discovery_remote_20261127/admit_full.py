"""Validate the 18 real CLI runs and write the full queue for this remote release."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd().resolve()
RELEASE = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/discovery-56f234f')
if ROOT != RELEASE:
    raise RuntimeError('Run only from the frozen t_a800 discovery release')
sys.path.insert(0, str(ROOT / 'scripts'))
from run_next_iteration_after_current import (completion, digest, queue_counts, read_json,
                                              validate_jobs, verify_complete, verify_queue_identity)


def publish(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    pre = ROOT / 'out/neural/discovery_preflight'
    ops = ROOT / 'out/neural/discovery_ops'
    spec = read_json(ROOT / 'research/discovery_20261127_plan.json')
    gates = read_json(ops / 'preflight_plan.json')['jobs']
    plan = read_json(pre / 'plan.json')
    state = read_json(pre / 'state.json')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if commit != '56f234fe00c0549821d668b38084716544ee59b0' or len(gates) != 18:
        raise ValueError('Unexpected release or cardinality')
    verify_queue_identity(state, plan)
    if queue_counts(state, [j['name'] for j in gates])['complete'] != len(gates):
        raise ValueError('Incomplete CUDA preflight')
    norm = read_json(ROOT / 'research/discovery_20261127_normalization.json')['contract_sha256']

    def verify(pair):
        job, original = pair
        delta = {k for k in job.keys() | original.keys() if job.get(k) != original.get(k)}
        if delta != {'epochs', 'limit_train_plays', 'limit_val_plays', 'ema_start', 'ema_decay', 'min_free_mib'}:
            raise ValueError('Preflight configuration diverges from full job: ' + job['name'])
        name = job['name']
        directory = pre / 'runs' / name
        record = read_json(pre / 'jobs' / (name + '.json'))
        if not completion(directory, validate_jobs([job])[0], record):
            raise ValueError('Missing preflight completion: ' + name)
        cond = read_json(directory / 'conditions.json')
        if (cond['git_commit'] != commit or cond['training_plays'] != 128 or cond['validation_plays'] != 32
                or cond['cache_sha256'] != spec['cache_sha256'] or cond['normalization']['contract_sha256'] != norm):
            raise ValueError('Preflight data/source differs: ' + name)
        profile = verify_complete(directory, job, preflight=True, expected_sources=plan['job_source_sha256'][name])
        profile.update(gpu=record['gpu'], gpu_uuid=record['gpu_uuid'])
        return profile

    # The existing validator loads the verified cache and unpickles each state. Bound memory/IO.
    with ThreadPoolExecutor(max_workers=2) as pool:
        profiles = list(pool.map(verify, zip(gates, spec['jobs'], strict=True)))
    peak = {v['name']: v['peak_gpu_memory_bytes'] for v in profiles}
    accepted = deepcopy(spec['jobs'])
    for job in accepted:
        job['min_free_mib'] = 256 * math.ceil((peak[job['name']] / 2**20 * 1.30 + 1536) / 256)
    validate_jobs(accepted)
    publish(ops / 'remote_acceptance.json', {'training_commit': commit, 'preflight_plan_id': plan['plan_id'],
            'cache_sha256': spec['cache_sha256'], 'normalization_contract_sha256': norm,
            'source_plan_sha256': digest(ROOT / 'research/discovery_20261127_plan.json'), 'profiles': profiles})
    publish(ops / 'full_plan.json', {'purpose': '16 candidates and two references, t_a800 only',
            'memory_policy': 'Per-configuration measured peak times 1.30 plus 1536 MiB, rounded up to 256 MiB',
            'cache_sha256': spec['cache_sha256'], 'jobs': accepted})
    print('Verified all 18 complete states, prediction keys/labels and RMSE; full plan ready.', flush=True)


if __name__ == '__main__':
    main()
