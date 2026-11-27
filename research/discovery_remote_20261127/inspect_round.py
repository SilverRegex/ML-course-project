"""Print a read-only JSON snapshot; pipe into the remote release's Python via SSH."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


base = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/discovery-56f234f/out/neural')
root, ops = base / 'discovery_full', base / 'discovery_ops'
s = read(root / 'state.json')
watch = read(ops / 'watchdog/status.json')
assert s['plan_id'] == read(root / 'plan.json')['plan_id'] == read(ops / 'watchdog_manifest.json')['processes'][0]['plan_id']
jobs = {}
for name, v in s['jobs'].items():
    entry = {'state': v['state']}
    jobs[name] = entry
    if v['state'] == 'pending':
        continue
    entry.update({k: v[k] for k in ('error', 'alert', 'reason', 'exit_code') if k in v})
    d = root / 'runs' / name
    receipt = root / 'jobs' / (name + '.json')
    if receipt.exists():
        launch = read(receipt)
        entry.update(gpu=launch['gpu'], gpu_uuid=launch['gpu_uuid'])
    pointer = d / 'training_state/latest.json'
    if pointer.exists():
        latest = read(pointer)
        entry['committed_pass'] = latest['completed_pass']
        entry['checkpoint_sha256'] = latest['sha256']
    log = root / 'logs' / (name + '.log')
    if log.exists():
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size - 16384))
            for line in reversed(f.read().splitlines()):
                try:
                    e = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if e.get('event') == 'training_progress' or 'validation_rmse_yards' in e:
                    entry['trainer_report'] = {k: e[k] for k in ('pass', 'batch', 'total_batches', 'skipped_optimizer_steps',
                        'validation_rmse_yards', 'best_rmse_yards', 'best_pass', 'evaluated_model', 'pass_seconds') if k in e}
                    break
print(json.dumps({'captured_utc': datetime.now(timezone.utc).isoformat(), 'scheduler_time_utc': s['time_utc'],
                  'plan_id': s['plan_id'], 'counts': dict(Counter(v['state'] for v in jobs.values())),
                  'jobs': jobs, 'inventory': s['gpus'], 'watchdog': watch}, indent=2, allow_nan=False))
