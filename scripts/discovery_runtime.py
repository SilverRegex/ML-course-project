"""Independent read-only process/heartbeat watchdog; never retries trainers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import psutil


def inspect_process(identity, process_factory=psutil.Process):
    try:
        process = process_factory(identity['pid'])
        if abs(process.create_time() - identity['created']) > .01:
            return 'identity_changed'
        if process.status() == psutil.STATUS_ZOMBIE:
            return 'exited'
        command = process.cmdline()
        if command != identity['command']:
            # Linux can expose empty argv while a process is exiting. Confirm
            # exit before distinguishing it from a live command mismatch.
            if not command and (not process.is_running() or process.status() == psutil.STATUS_ZOMBIE):
                return 'exited'
            return 'command_changed'
        return 'running'
    except psutil.NoSuchProcess:
        return 'exited'
    except psutil.AccessDenied:
        return 'identity_unreadable'


def inspect_manifest(manifest, now=None):
    now = time.time() if now is None else now
    entries = []
    for entry in manifest['processes']:
        state = inspect_process(entry)
        heartbeat = Path(entry['heartbeat'])
        heartbeat_error = None
        try:
            age = now - heartbeat.stat().st_mtime
        except OSError as error:
            age = None
            heartbeat_error = str(error)
        alert = state not in ('running', 'exited')
        if state == 'exited':
            alert = True
            # Read a declared completion state, without trusting a stale
            # running status or automatically relaunching a dead controller.
            if heartbeat_error is None:
                try:
                    value = json.loads(heartbeat.read_text())
                    jobs = value.get('jobs', {}) if isinstance(value, dict) else {}
                    bound = (value.get('launcher_pid') == entry['pid']
                             and value.get('plan_id') == entry.get('plan_id')
                             and entry.get('plan_id') is not None)
                    fresh = heartbeat.stat().st_mtime >= entry['created']
                    complete = (isinstance(jobs, dict) and bool(jobs) and
                                all(isinstance(v, dict) and v.get('state') == 'complete' for v in jobs.values()))
                    alert = not (bound and fresh and complete)
                except (ValueError, OSError, AttributeError, KeyError):
                    pass
        if state == 'running' and (age is None or age > manifest['stale_seconds']):
            alert = True
        entries.append({'pid': entry['pid'], 'process_state': state,
                        'heartbeat_age_seconds': age, 'heartbeat_error': heartbeat_error, 'alert': alert})
    return {'time_utc': datetime.now(timezone.utc).isoformat(),
            'watchdog_pid': os.getpid(), 'entries': entries,
            'alert': any(v['alert'] for v in entries)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=15.)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.interval <= 60:
        raise ValueError('Interval must be1..60seconds')
    manifest = json.loads(args.manifest.read_text())
    if not manifest['processes'] or not 30 <= manifest['stale_seconds'] <= 3600:
        raise ValueError('Explicit process identities and bounded freshness required')
    args.output.mkdir(parents=True, exist_ok=True)
    while True:
        value = inspect_manifest(manifest)
        encoded = json.dumps(value, allow_nan=False)
        partial = args.output / 'status.partial'
        partial.write_text(encoded + '\n')
        partial.replace(args.output / 'status.json')
        if value['alert']:
            with (args.output / 'alerts.jsonl').open('a') as stream:
                stream.write(encoded + '\n')
            print(encoded, flush=True)
        if args.once:
            return
        if all(v['process_state'] == 'exited' for v in value['entries']):
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
