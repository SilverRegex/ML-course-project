"""Check public-source provenance and selected data/geometry assumptions.

Only named NumPy preprocessing methods are extracted from the archived code.
Notebook imports, training loops, model loading and inference are not executed.
"""

import ast
import copy
import hashlib
import gzip
import json
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path('research/public_solutions')
FEATURE_NAMES = ['x', 'y', 's', 'a', 'dir', 'o']
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}


def dataset_method(ref, method_name):
    path = ROOT / 'code' / ref / 'source.py'
    lines = path.read_text().splitlines()
    source = '\n'.join('' if line.lstrip().startswith(('!', '%')) else line for line in lines)
    module = ast.parse(source)
    dataset = next(node for node in module.body
                   if isinstance(node, ast.ClassDef) and node.name == 'TrainDataset')
    method = next(node for node in dataset.body
                  if isinstance(node, ast.FunctionDef) and node.name == method_name)
    return path, method


def extracted_method(ref, method_name):
    path, method = dataset_method(ref, method_name)
    module = ast.Module(body=[copy.deepcopy(method)], type_ignores=[])
    namespace = {'np': np, 'random': random,
                 'src_feat_idx': FEATURE_INDEX, 'FIELD_HEIGHT': 53.3}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[method_name]


def passer_coordinate_fixture(ref):
    path, method = dataset_method(ref, '__getitem__')
    # Isolate the assignments that select passer coordinates, before scaling.
    statements = []
    for node in method.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = {name.id for target in node.targets for name in ast.walk(target)
                   if isinstance(name, ast.Name)}
        uses_self = any(isinstance(name, ast.Name) and name.id == 'self'
                        for name in ast.walk(node.value))
        if targets.intersection({'passer_xy', 'passer_last_xy'}) and not uses_self:
            statements.append(copy.deepcopy(node))
    input_data = np.zeros((2, 3, 6))
    input_data[0, -1] = [25.0, 10.0, 2.0, 0.0, 30.0, 40.0]
    namespace = {'i_data': input_data, 'passer_idx': 0, 'receiver_idx': 1,
                 'src_feat_idx': FEATURE_INDEX}
    module = ast.Module(body=statements, type_ignores=[])
    exec(compile(module, str(path), 'exec'), namespace)
    selected = np.asarray(namespace['passer_last_xy'])
    return {'fixture_passer_features': input_data[0, -1].tolist(),
            'feature_order': FEATURE_NAMES,
            'selected_value': selected.tolist(),
            'selected_shape': list(selected.shape),
            'selects_xy': bool(np.array_equal(selected, [25.0, 10.0])),
            'source_file': str(path),
            'assignment_lines': [node.lineno for node in statements]}


def heading_fixture():
    ref = 'chack3/nfl2026-1st-place-train'
    flip = extracted_method(ref, '__flipud__')
    rotate = extracted_method(ref, '__rotation__')
    raw_heading = 60.0
    math_heading = 90.0 - raw_heading
    speed = 2.0
    velocity = speed * np.array([np.sin(np.deg2rad(raw_heading)),
                                  np.cos(np.deg2rad(raw_heading))])
    input_data = np.zeros((2, 3, 6))
    input_data[:, :, 0] = np.array([10.0, 20.0])[:, None] + 0.1 * velocity[0] * np.arange(3)
    input_data[:, :, 1] = np.array([10.0, 15.0])[:, None] + 0.1 * velocity[1] * np.arange(3)
    input_data[:, :, 2] = speed
    input_data[:, :, 4:6] = math_heading
    output_data = input_data[:, -1:, :2] + velocity * 0.1
    ball = np.array([30.0, 20.0])
    config = SimpleNamespace(flipud_rate=1.0, angle_std_rate=0.0,
                             angle_uni_rate=1.0, angle_std=0.0)

    flipped, _, _ = flip(config, input_data.copy(), output_data.copy(), ball.copy())
    flipped_heading = np.deg2rad(flipped[0, -1, 4])
    flipped_velocity = speed * np.array([np.cos(flipped_heading), np.sin(flipped_heading)])
    expected_flip = velocity * [1.0, -1.0]
    np.testing.assert_allclose(flipped_velocity, expected_flip, atol=1e-12)

    with patch('numpy.random.uniform', return_value=90.0):
        rotated, _, _, _ = rotate(config, input_data.copy(), output_data.copy(), ball.copy())
    rotated_heading = np.deg2rad(rotated[0, -1, 4])
    rotated_velocity = speed * np.array([np.cos(rotated_heading), np.sin(rotated_heading)])
    expected_rotation = np.array([-velocity[1], velocity[0]])
    np.testing.assert_allclose(rotated_velocity, expected_rotation, atol=1e-12)

    wrong_raw_heading = np.deg2rad((360.0 - raw_heading) % 360.0)
    wrong_raw_velocity = speed * np.array([np.sin(wrong_raw_heading), np.cos(wrong_raw_heading)])
    return {
        'conditions': 'Speed 2 yd/s, raw heading 60 degrees, counterclockwise rotation 90 degrees',
        'raw_velocity_xy': velocity.tolist(),
        'math_angle_after_conversion_degrees': math_heading,
        'flip_velocity_xy': flipped_velocity.tolist(),
        'rotation_velocity_xy': rotated_velocity.tolist(),
        'source_flip_and_rotation_are_consistent_after_angle_conversion': True,
        'raw_heading_formula_for_y_reflection': '(180 - heading) % 360',
        'raw_heading_formula_for_counterclockwise_rotation': '(heading - rotation_angle) % 360',
        'directly_using_math_flip_on_raw_heading_max_velocity_error': float(
            np.max(np.abs(wrong_raw_velocity - expected_flip))),
    }


def horizon_check():
    inputs = pd.read_parquet('data/clean/input.parquet',
                             columns=['game_id', 'play_id', 'num_frames_output', 'week'])
    plays = inputs.drop_duplicates(['game_id', 'play_id']).copy()
    plays['game_play_id'] = plays.game_id.astype(str) + '_' + plays.play_id.astype(str)
    excluded = ['2023091100_3167', '2023122100_1450', '2023091001_3216',
                '2023112606_4180', '2023121009_3594']
    retained = plays[~plays.game_play_id.isin(excluded)]
    return {
        'source': 'Provided full-season 2023 data, 14108 plays before exclusions',
        'excluded_play_horizons': plays[plays.game_play_id.isin(excluded)].to_dict('records'),
        'maximum_retained_horizon': int(retained.num_frames_output.max()),
        'retained_plays_above_30_frames': int(retained.num_frames_output.gt(30).sum()),
        'retained_plays_above_40_frames': int(retained.num_frames_output.gt(40).sum()),
        'weeks_17_18_maximum_horizon': int(plays[plays.week.isin([17, 18])].num_frames_output.max()),
        'mock_maximum_horizon': int(pd.read_csv('data/raw/test_input.csv',
                                               usecols=['num_frames_output']).num_frames_output.max()),
        'input_parquet_sha256': hashlib.sha256(Path('data/clean/input.parquet').read_bytes()).hexdigest(),
    }


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for record in manifest['notebooks']:
        source = ROOT / record['source_file']
        payload = source.read_bytes()
        if record.get('compression') == 'gzip':
            payload = gzip.decompress(payload)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != record['source_sha256']:
            raise ValueError(f'Source checksum mismatch for {record["ref"]}')
    repository_files = 0
    for path in (ROOT / 'github').glob('*/*/source_manifest.json'):
        repository = json.loads(path.read_text())
        for record in repository['files']:
            data = (path.parent / record['path']).read_bytes()
            if record.get('compression') == 'gzip':
                data = gzip.decompress(data)
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'GitHub checksum mismatch for {record["path"]}')
            repository_files += 1
    result = {
        'verified_kaggle_notebooks': len(manifest['notebooks']),
        'verified_github_source_files': repository_files,
        'champion_passer_fixture': passer_coordinate_fixture('chack3/nfl2026-1st-place-train'),
        'community_reproduction_passer_fixture': passer_coordinate_fixture('yunsuxiaozi/nfl2026-public-3rd-train-6'),
        'heading_transforms': heading_fixture(),
        'horizons': horizon_check(),
    }
    path = ROOT / 'code_checks.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
