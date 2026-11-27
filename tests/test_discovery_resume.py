import json

import pytest

from train_leading import reconcile_epoch_log, reconcile_uncommitted_artifacts


def test_orphan_selection_and_state_are_preserved_outside_resume_path(tmp_path):
    state = tmp_path / 'training_state'
    for n in (2, 3):
        folder = state / 'selected' / f'pass_{n:06d}'
        folder.mkdir(parents=True)
        (folder / 'best.pt').write_bytes(b'checkpoint')
    (state / 'pass_000003.pt').write_bytes(b'uncommitted')
    reconcile_uncommitted_artifacts(tmp_path, 2)
    assert (state / 'selected/pass_000002/best.pt').read_bytes() == b'checkpoint'
    assert not (state / 'selected/pass_000003').exists()
    assert len(list((tmp_path / 'uncommitted_recovery').rglob('best.pt'))) == 1
    assert len(list((tmp_path / 'uncommitted_recovery').rglob('pass_000003.pt'))) == 1
    reconcile_uncommitted_artifacts(tmp_path, 2)


def test_partial_final_epoch_keeps_only_committed_prefix(tmp_path):
    path = tmp_path / 'epochs.jsonl'
    path.write_text('{"pass":1}\n{"pass":2}\n{"pas')
    reconcile_epoch_log(tmp_path, 2)
    assert [json.loads(v)['pass'] for v in path.read_text().splitlines()] == [1, 2]
    assert len(list(tmp_path.glob('uncommitted_epoch_log*'))) == 1


def test_corrupt_committed_epoch_never_rewritten(tmp_path):
    path = tmp_path / 'epochs.jsonl'
    original = '{"pass":1}\n{"pas'
    path.write_text(original)
    with pytest.raises(ValueError, match='Invalid committed'):
        reconcile_epoch_log(tmp_path, 2)
    assert path.read_text() == original
