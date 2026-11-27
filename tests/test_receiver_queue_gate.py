"""The follow-up may use only genuinely released, eligible physical cards."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = spec_from_file_location('receiver_gate', Path(__file__).resolve().parents[1] / 'research/receiver_response/run_after_discovery.py')
gate = module_from_spec(spec)
spec.loader.exec_module(gate)


def devices():
    return [SimpleNamespace(index=i, free_mib=free) for i, free in enumerate([30000, 8300, 7300, 16000])]


def test_wait_for_prior_queue_even_if_memory_available():
    rows = {'a': {'state': 'running', 'gpu': 0}, 'b': {'state': 'pending'}}
    assert gate.free_cards({'jobs': rows}, rows, devices()) == []


def test_reserve_only_sufficient_memory_without_using_running_card():
    rows = {'a': {'state': 'running', 'gpu': 0}, 'b': {'state': 'complete'}}
    assert [d.index for d in gate.free_cards({'jobs': rows}, rows, devices())] == [3, 1]


@pytest.mark.parametrize('row', [{'state': 'failed'}, {'state': 'running', 'gpu': 0}])
def test_refuse_failed_or_duplicate_owner(row):
    rows = {'a': {'state': 'running', 'gpu': 0}, 'b': row}
    with pytest.raises(ValueError):
        gate.free_cards({'jobs': rows}, rows, devices())
