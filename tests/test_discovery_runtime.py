import json
from types import SimpleNamespace

import psutil
import pytest

import discovery_runtime as runtime


@pytest.mark.parametrize('mode,expected', [
    ('running', 'running'), ('zombie', 'exited'), ('reused', 'identity_changed'),
    ('mismatch', 'command_changed'), ('empty_live', 'command_changed'),
    ('exit_race', 'exited'), ('vanished', 'exited'), ('denied', 'identity_unreadable')])
def test_owned_identity_and_exit_races(mode, expected):
    def create(pid):
        if mode == 'vanished':
            raise psutil.NoSuchProcess(pid)
        if mode == 'denied':
            raise psutil.AccessDenied(pid)
        return SimpleNamespace(create_time=lambda: 11 if mode == 'reused' else 10,
            status=lambda: psutil.STATUS_ZOMBIE if mode == 'zombie' else psutil.STATUS_RUNNING,
            cmdline=lambda: ([] if mode in ('empty_live', 'exit_race') else
                             ['wrong'] if mode == 'mismatch' else ['python', 'trainer']),
            is_running=lambda: mode != 'exit_race')
    assert runtime.inspect_process({'pid': 1, 'created': 10, 'command': ['python', 'trainer']}, create) == expected


def test_one_failed_controller_does_not_mask_other_processes(tmp_path, monkeypatch):
    path = tmp_path / 'heartbeat.json'
    path.write_text(json.dumps({'jobs': {'a': {'state': 'running'}}}))
    monkeypatch.setattr(runtime, 'inspect_process', lambda entry: 'exited' if entry['pid'] == 1 else 'running')
    manifest = {'stale_seconds': 60, 'processes': [
        {'pid': i, 'heartbeat': str(path)} for i in (1, 2)]}
    result = runtime.inspect_manifest(manifest)
    assert result['alert'] and len(result['entries']) == 2
    assert result['entries'][0]['alert'] and not result['entries'][1]['alert']


def test_completion_requires_same_run_and_instance(tmp_path, monkeypatch):
    path = tmp_path / 'heartbeat.json'
    monkeypatch.setattr(runtime, 'inspect_process', lambda entry: 'exited')
    manifest = {'stale_seconds': 60, 'processes': [
        {'pid': 1, 'created': 1, 'heartbeat': str(path), 'plan_id': 'current'}]}
    path.write_text(json.dumps({'launcher_pid': 1, 'plan_id': 'old',
                               'jobs': {'a': {'state': 'complete'}}}))
    assert runtime.inspect_manifest(manifest)['alert']
    path.write_text(json.dumps({'launcher_pid': 1, 'plan_id': 'current',
                               'jobs': {'a': {'state': 'complete'}}}))
    assert not runtime.inspect_manifest(manifest)['alert']
    path.write_text('[]')
    assert runtime.inspect_manifest(manifest)['alert']


def test_unreadable_heartbeat_is_local_alert(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'inspect_process', lambda entry: 'running')
    manifest = {'stale_seconds': 60, 'processes': [
        {'pid': 1, 'heartbeat': str(tmp_path / 'missing')}]}
    value = runtime.inspect_manifest(manifest)
    assert value['alert'] and value['entries'][0]['heartbeat_error']
