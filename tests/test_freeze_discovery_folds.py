"""CPU-only tests of the season metadata, outer-fold assignments, and frozen artifact."""

from collections import Counter
import hashlib
import json

import pytest

import freeze_discovery_folds as freeze


@pytest.fixture
def cache(tmp_path, monkeypatch):
    split = {'training': [], 'validation': []}
    for week in range(1, 19):
        label = 'training' if week <= 16 else 'validation'
        for slot in range(4 + week % 3):
            game = week * 100 + slot
            for play in range(1, 2 + slot % 3):
                split[label].append(dict(game_id=str(game), play_id=str(play),
                                         game_play_id=f'{game}_{play}', week=week))
    payload = b'Only its checksum is read; this fixture is deliberately not a pickle.'
    (tmp_path / 'data.pkl').write_bytes(payload)
    (tmp_path / 'split.json').write_text(json.dumps(split))
    manifest = dict(cache_sha256=hashlib.sha256(payload).hexdigest(), cache_bytes=len(payload),
                    training_plays=len(split['training']), validation_plays=len(split['validation']),
                    dataset_files=[{'path': f'data/raw/train/{kind}_2023_w{week:02}.csv'}
                                   for week in range(1, 19) for kind in ('input', 'output')])
    manifest_bytes = json.dumps(manifest).encode()
    (tmp_path / 'manifest.json').write_bytes(manifest_bytes)
    fingerprints = {}
    for label, rows in split.items():
        keys = sorted((int(r['game_id']), int(r['play_id']), r['game_play_id'], r['week']) for r in rows)
        fingerprints[f'{label}_keys_sha256'] = freeze.json_hash(keys)
    reference = {'split': fingerprints, 'parent_cache_sha256': manifest['cache_sha256'],
                 'parent_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest()}
    reference['contract_sha256'] = freeze.json_hash(reference)
    reference_file = tmp_path / 'reference.json'
    reference_file.write_text(json.dumps(reference))
    monkeypatch.setattr(freeze, 'SPLIT_REFERENCE', reference_file)
    monkeypatch.setattr(freeze, 'REFERENCE_SHA256', reference['contract_sha256'])
    return tmp_path


def test_exhaustive_games_publication_and_fingerprints(cache):
    output = cache / 'new/folds.json'
    result = freeze.freeze(cache, output)
    before = output.stat().st_mtime_ns
    assert freeze.freeze(cache, output, check=True) == freeze.freeze(cache, output) == result
    assert output.stat().st_mtime_ns == before
    assert json.loads(output.read_text()) == result
    loaded = json.loads(output.read_text())
    assert loaded.pop('manifest_sha256') == freeze.json_hash(loaded)
    assignments = [fold['held_out_game_ids_by_week'] for fold in result['folds']]
    assert freeze.json_hash(assignments) == result['assignment_sha256']

    split = json.loads((cache / 'split.json').read_text())
    records = split['training'] + split['validation']
    plays = Counter(int(row['game_id']) for row in records)
    source_games = {int(row['game_id']): row['week'] for row in records}
    seen = set()
    for fold in result['folds']:
        weekly = fold['held_out_game_ids_by_week']
        ids = [game for week, games in weekly.items() for game in games if source_games[game] == int(week)]
        assert len(ids) == sum(map(len, weekly.values())) == fold['held_out_games']
        assert len(set(ids)) == len(ids) and seen.isdisjoint(ids)
        seen.update(ids)
        assert sum(plays[game] for game in ids) == fold['held_out_plays']
        assert fold['training_plays'] + fold['held_out_plays'] == len(records) == result['total_plays']
        assert fold['training_games'] + len(ids) == len(source_games) == result['total_games']
    assert seen == set(source_games)
    for week in range(1, 19):
        counts = [len(fold[str(week)]) for fold in assignments]
        assert max(counts) - min(counts) <= 1


def test_assignment_independent_of_input_order_outcomes_and_play_counts(cache):
    original = freeze.build_manifest(cache)
    split_path = cache / 'split.json'
    split = json.loads(split_path.read_text())
    for rows in split.values():
        rows.reverse()
        for row in rows:
            row['outcome'] = 123
    split_path.write_text(json.dumps(split))
    reordered = freeze.build_manifest(cache)
    assert reordered['folds'] == original['folds']
    assert reordered['assignment_sha256'] == original['assignment_sha256']
    assert reordered['source']['split_file_sha256'] != original['source']['split_file_sha256']
    # One entry per game suffices to reproduce the full assignment, without play counts.
    games = {int(r['game_id']): r['week'] for rows in split.values() for r in rows}
    assert freeze.assign_folds(games) == [fold['held_out_game_ids_by_week'] for fold in original['folds']]


@pytest.mark.parametrize('change, message', [('missing_week', 'Missing or unexpected weeks'),
                                              ('duplicate_play', 'Duplicate play'),
                                              ('conflicting_week', 'multiple weeks'),
                                              ('changed_game', 'play keys differ'),
                                              ('changed_identity', 'Invalid game/play/week')])
def test_reject_changed_play_metadata(cache, change, message):
    path = cache / 'split.json'
    split = json.loads(path.read_text())
    rows = split['training']
    if change == 'missing_week':
        split['training'] = [row for row in rows if row['week'] != 1]
    elif change == 'duplicate_play':
        rows.append(rows[0])
    elif change == 'conflicting_week':
        row = next(r for r in rows if r['play_id'] == '2')
        row['week'] += 1
    elif change == 'changed_game':
        rows[0].update(game_id='9999', game_play_id='9999_1')
    else:
        rows[0]['game_id'] = 100.5
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match=message):
        freeze.build_manifest(cache)


@pytest.mark.parametrize('duplicate', [True, False])
def test_reject_missing_or_repeated_week_file(cache, duplicate):
    path = cache / 'manifest.json'
    manifest = json.loads(path.read_text())
    files = manifest['dataset_files']
    if duplicate:
        files.append(files[0])
    else:
        files.pop(0)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='exactly one input and one output file per week'):
        freeze.build_manifest(cache)


@pytest.mark.parametrize('filename, message', [('data.pkl', 'cache checksum'),
                                               ('manifest.json', 'manifest checksum'),
                                               ('reference.json', 'reference checksum')])
def test_reject_mismatched_cache_and_source_fingerprints(cache, filename, message):
    path = cache / filename
    if filename == 'reference.json':
        changed = json.loads(path.read_text())
        changed['split']['training_keys_sha256'] = '0' * 64
        path.write_text(json.dumps(changed))
    elif filename == 'manifest.json':
        path.write_bytes(path.read_bytes() + b'\n')
    else:
        path.write_bytes(b'x' * path.stat().st_size)
    with pytest.raises(ValueError, match=message):
        freeze.build_manifest(cache)


def test_existing_freeze_cannot_be_overwritten(cache):
    output = cache / 'folds.json'
    with pytest.raises(FileNotFoundError):
        freeze.freeze(cache, output, check=True)
    result = freeze.freeze(cache, output)
    result['folds'][0]['held_out_game_ids_by_week']['1'].clear()
    changed = json.dumps(result).encode()
    output.write_bytes(changed)
    with pytest.raises(ValueError, match='Existing fold manifest differs'):
        freeze.freeze(cache, output)
    assert output.read_bytes() == changed


def test_checked_in_assignments_follow_published_rule_and_seed():
    # Reconstruct using an independent implementation of the published algorithm.
    result = json.loads(freeze.OUTPUT.read_bytes())
    assert result['seed'] == 20261127 and result['fold_count'] == 3
    assert [fold['fold'] for fold in result['folds']] == [1, 2, 3]
    seen = []
    assigned = {}
    for fold in result['folds']:
        for week, games in fold['held_out_game_ids_by_week'].items():
            for game in games:
                seen.append((int(week), game))
                assigned[game] = fold['fold']
    assert len(seen) == len(assigned) == result['total_games'] == 272
    assert sum(fold['held_out_plays'] for fold in result['folds']) == result['total_plays'] == 14103
    ordered = sorted(seen, key=lambda item: (item[0], hashlib.sha256(
        f'20261127:{item[0]}:{item[1]}'.encode('ascii')).hexdigest(), item[1]))
    assert [assigned[game] for _, game in ordered] == [i % 3 + 1 for i in range(len(ordered))]
    assert {week for week, _ in seen} == set(range(1, 19))
    assert result.pop('manifest_sha256') == freeze.json_hash(result)
