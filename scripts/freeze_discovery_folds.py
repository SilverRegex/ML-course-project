"""Freeze three week-balanced outer folds for confirmation on the retained 2023 season.

Run `python scripts/freeze_discovery_folds.py` from the project, or add `--check`
to verify an existing freeze. Only game IDs and week numbers enter the assignment.
The published normalization contract supplies the original split fingerprints.
Preprocessing for a confirmation fit must use its own outer training games.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/cache/leading_reference'
OUTPUT = ROOT / 'research/discovery_confirmation/game_folds.json'
SPLIT_REFERENCE = ROOT / 'research/discovery_20261127_normalization.json'
REFERENCE_SHA256 = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
SEED = 20261127
FOLD_COUNT = 3
WEEKS = range(1, 19)
SPLIT_WEEKS = {'training': range(1, 17), 'validation': range(17, 19)}


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_week_files(manifest):
    expected = [f'data/raw/train/{kind}_2023_w{week:02}.csv'
                for week in WEEKS for kind in ('input', 'output')]
    actual = [entry['path'] for entry in manifest['dataset_files']]
    if Counter(actual) != Counter(expected):
        raise ValueError('Expected exactly one input and one output file per week 1 through 18')


def retained_games(split, expected_hashes):
    """Check the same numeric play-key fingerprints used by the retained cache contract."""
    games = {}
    plays_per_game = Counter()
    for label, weeks in SPLIT_WEEKS.items():
        keys = []
        for row in split[label]:
            game, play = int(row['game_id']), int(row['play_id'])
            week, identity = row['week'], row['game_play_id']
            if (str(game) != str(row['game_id']) or str(play) != str(row['play_id'])
                    or game <= 0 or play <= 0 or identity != f'{game}_{play}' or type(week) is not int):
                raise ValueError('Invalid game/play/week identity')
            keys.append((game, play, identity, week))
        if {key[3] for key in keys} != set(weeks):
            raise ValueError(f'Missing or unexpected weeks in retained {label} split')
        if len({key[2] for key in keys}) != len(keys):
            raise ValueError(f'Duplicate play in retained {label} split')
        for game, _, _, week in keys:
            if games.setdefault(game, week) != week:
                raise ValueError(f'Game {game} occurs in multiple weeks')
            plays_per_game[game] += 1
        if json_hash(sorted(keys)) != expected_hashes[label]:
            raise ValueError(f'Retained {label} play keys differ from the pinned split')
    return games, plays_per_game


def assign_folds(games):
    by_week = defaultdict(list)
    for game, week in games.items():
        by_week[week].append(game)
    if set(by_week) != set(WEEKS):
        raise ValueError('Assignment requires exactly weeks 1 through 18')

    folds = [dict() for _ in range(FOLD_COUNT)]
    offset = 0
    for week in WEEKS:
        def rank(game):
            return hashlib.sha256(f'{SEED}:{week}:{game}'.encode('ascii')).digest(), game

        ordered = sorted(by_week[week], key=rank)
        for index, fold in enumerate(folds):
            start = (index - offset) % FOLD_COUNT
            fold[str(week)] = sorted(ordered[start::FOLD_COUNT])
        offset = (offset + len(ordered)) % FOLD_COUNT

    assigned = [game for fold in folds for week_games in fold.values() for game in week_games]
    if len(assigned) != len(games) or set(assigned) != set(games):
        raise ValueError('Held-out game lists must be disjoint and exhaustive')
    for week in WEEKS:
        groups = [fold[str(week)] for fold in folds]
        counts = [len(group) for group in groups]
        if max(counts) - min(counts) > 1 or set().union(*groups) != set(by_week[week]):
            raise ValueError(f'Unequal weekly allocation or misplaced game in week {week}')
    return folds


def build_manifest(cache_dir=CACHE):
    reference = json.loads(SPLIT_REFERENCE.read_bytes())
    if reference.pop('contract_sha256') != REFERENCE_SHA256 or json_hash(reference) != REFERENCE_SHA256:
        raise ValueError('Published split reference checksum mismatch')
    manifest_bytes = (cache_dir / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    check_week_files(manifest)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != reference['parent_manifest_sha256']:
        raise ValueError('Retained cache manifest checksum mismatch')
    with (cache_dir / 'data.pkl').open('rb') as stream:
        cache_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        if os.fstat(stream.fileno()).st_size != manifest['cache_bytes']:
            raise ValueError('Retained cache size mismatch')
    if cache_hash != manifest['cache_sha256'] or cache_hash != reference['parent_cache_sha256']:
        raise ValueError('Retained cache checksum mismatch')

    split_bytes = (cache_dir / 'split.json').read_bytes()
    split = json.loads(split_bytes)
    key_hashes = {label: reference['split'][f'{label}_keys_sha256'] for label in SPLIT_WEEKS}
    games, plays_per_game = retained_games(split, key_hashes)
    if any(len(split[label]) != manifest[f'{label}_plays'] for label in SPLIT_WEEKS):
        raise ValueError('Cache manifest and retained split disagree on play counts')

    total_plays = plays_per_game.total()
    assignments = assign_folds(games)
    folds = []
    for index, weekly in enumerate(assignments, 1):
        held_out = [game for group in weekly.values() for game in group]
        plays = sum(plays_per_game[game] for game in held_out)
        folds.append(dict(fold=index, held_out_game_ids_by_week=weekly,
                          held_out_games=len(held_out), training_games=len(games) - len(held_out),
                          held_out_plays=plays, training_plays=total_plays - plays))
    result = {
        'schema': 'discovery-confirmation-game-folds-v1', 'seed': SEED, 'fold_count': FOLD_COUNT,
        'population': 'All retained plays in the previously used 2023 season, weeks 1 through 18.',
        'rule': ('Process weeks in ascending order. Within each week sort games by SHA-256 of the '
                 'ASCII string seed:week:game_id, breaking ties by numeric game ID. Assign in a '
                 'continuous 1, 2, 3 cycle across weeks. Each fold trains on the other two folds.'),
        'source': {'cache_sha256': cache_hash, 'cache_manifest_sha256': manifest_hash,
                   'split_file_sha256': hashlib.sha256(split_bytes).hexdigest(),
                   'play_keys_sha256': key_hashes, 'split_reference_contract_sha256': REFERENCE_SHA256},
        'total_games': len(games), 'total_plays': total_plays,
        'assignment_sha256': json_hash(assignments), 'folds': folds,
    }
    result['manifest_sha256'] = json_hash(result)
    return result


def freeze(cache_dir, output, check=False):
    manifest = build_manifest(cache_dir)
    encoded = (json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode()
    if check or output.exists():
        if output.read_bytes() != encoded:
            raise ValueError('Existing fold manifest differs from the recomputed freeze')
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent) as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, output)
        except FileExistsError:
            if output.read_bytes() != encoded:
                raise ValueError('Concurrent fold manifest differs from the recomputed freeze')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE, help='Retained cache containing split.json')
    parser.add_argument('--check', action='store_true', help='Verify the checked-in fold manifest')
    args = parser.parse_args()
    result = freeze(args.cache, OUTPUT, args.check)
    print(f'{OUTPUT}: {result["total_games"]} games, {result["total_plays"]} plays, '
          f'assignment SHA-256 {result["assignment_sha256"]}')
