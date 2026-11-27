"""Local cohort, isolation, normalization and assembly checks. No training jobs."""
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import crossfit as cf
import folds


@pytest.fixture(scope='module')
def population():
    manifest, train = folds.inputs()
    return train, folds.raw_rows(train, manifest, folds.RAW, coordinates=True)


def test_fold_freeze_is_reproducible_and_covers_identical_raw_keys(population):
    plan = cf.frozen()
    assert folds.build_manifest() == plan
    train, raw = population
    seen = []
    weeks = []
    for fold in plan['folds']:
        fitting, held = cf.membership(train, fold, False)
        held_games = set(map(int, held.game_id))
        fit_games = set(map(int, fitting.game_id))
        assert len(held_games) == 80 and len(fit_games) == 160
        assert not held_games & fit_games
        assert len(held_games | fit_games) == 240
        assert len(fitting) + len(held) == 12544
        assert set(fitting.week) == set(held.week) == set(range(1, 17))
        rows = raw[raw.game_id.isin(held_games)]
        assert folds.key_hash(rows) == fold['held_out_keys_sha256']
        seen.extend(held_games)
        weeks.append(Counter(held[['game_id','week']].drop_duplicates().week))
    assert len(seen) == len(set(seen)) == 240
    assert len(raw) == 498849 and not raw.duplicated(folds.KEYS).any()
    for week in range(1, 17):
        sizes = [w[week] for w in weeks]
        assert max(sizes) - min(sizes) <= 1


def test_private_fitter_leaves_the_temporal_contract_intact(population):
    train, _ = population
    a, b = cf.membership(train, cf.frozen()['folds'][0], False)
    view = dict(training=a, validation=b)
    with pytest.raises(ValueError, match='precede'):
        cf.temporal_norm.split_keys(view)
    assert cf.norm_module().split_keys(view) == folds.split_keys(view)
    with pytest.raises(ValueError, match='occurs in both'):
        folds.split_keys(dict(training=a, validation=a.iloc[:1]))
    with pytest.raises(ValueError, match='weeks 1 through 16'):
        folds.split_keys(dict(training=a, validation=b.iloc[:1].assign(week=17)))


def test_all_fitted_target_moments_match_raw_complement(population):
    _, raw = population
    for fold in cf.frozen()['folds']:
        contract = cf.temporal_norm.load_contract(cf.HERE/'normalization'/f"fold_{fold['fold']}.json", folds.CACHE_HASH)
        assert contract['contract_sha256'] == cf.NORMALIZATIONS[fold['fold']]
        n = len(raw[raw.game_id.isin(fold['training_games'])])
        assert set(contract['target_count'].values()) == {n}
        assert n == len(raw) - fold['held_out_rows']
        assert contract['split']['training_games'] == 160
        assert contract['split']['training_plays'] == len(population[0])-fold['held_out_plays']


def test_normalizer_cannot_access_held_game_values():
    manifest, train, data = cf.load_parent(cf.CACHE)
    fit, held = cf.membership(train, cf.frozen()['folds'][0], True)
    allowed = set(fit.game_play_id)

    class TrainingData(dict):
        def __getitem__(self, key):
            assert key in allowed, 'Read held-out values while fitting normalization'
            return super().__getitem__(key)

    got, _, _ = cf.normalization(fit, held, TrainingData(data), manifest)
    assert got['split']['training_plays'] == 128
    assert got['split']['validation_keys_sha256'] == folds.hash_json(folds.play_keys(held))
    assert got['contract_sha256'] != cf.NORMALIZATIONS[1]


@pytest.fixture(scope='module')
def assembly_inputs(tmp_path_factory, population):
    """Exercise production-scale merge/membership using explicitly artificial forecasts and checkpoints."""
    root = tmp_path_factory.mktemp('synthetic_assembly')
    train, raw = population
    args = SimpleNamespace(device='cpu', threads=1, workers=0, smoke=False)
    runs = []
    for f in cf.frozen()['folds']:
        fold = f['fold']
        run = root/f'fold_{fold}'
        state_dir = run/'training_state'
        state_dir.mkdir(parents=True)
        fitting, held = cf.membership(train, f, False)
        truth = raw[raw.game_id.isin(f['held_out_games'])].reset_index(drop=True)
        forecasts = truth.assign(fold=np.int64(fold), pred_x=truth.x+1, pred_y=truth.y-2)[folds.COLUMNS]
        forecasts.to_parquet(run/'predictions.parquet', index=False)
        contract = cf.temporal_norm.load_contract(cf.HERE/'normalization'/f'fold_{fold}.json', folds.CACHE_HASH)
        identity = cf.identity(f, fitting, held, contract, args)
        cf.put(run/'identity.json', identity)
        cf.put(run/'normalization.json', contract)
        steps = len(fitting)//64
        state = state_dir/'pass_000120.pt'
        torch.save(dict(format_version=1, completed_pass=120, identity=identity, selection=None,
                        ema=dict(updates=90*steps, decay=.9995, state={})), state)
        h = cf.file_hash(state)
        cf.put(state_dir/'latest.json', dict(file=state.name, completed_pass=120, format_version=1, sha256=h))
        cf.put(run/'receipt.json', dict(fold=fold, smoke=False, raw_verified=True, final_pass=120,
            model_kind='ema', identity_sha256=cf.hash_json(identity), assignment_sha256=cf.ASSIGNMENT,
            normalization_sha256=contract['contract_sha256'], ema_updates=90*steps, optimizer_updates=120*steps,
            rows=len(forecasts), prediction_keys_sha256=folds.key_hash(forecasts),
            predictions_sha256=cf.file_hash(run/'predictions.parquet'), raw_rmse_yards=float(np.sqrt(2.5)),
            state_sha256=h))
        runs.append(run)
    return runs


def test_assembly_exact_coverage_and_raw_units(assembly_inputs, tmp_path):
    args = SimpleNamespace(cache=cf.CACHE, raw_dir=cf.RAW, output=tmp_path/'synthetic', runs=assembly_inputs[::-1])
    receipt = cf.merge(args)
    output = pd.read_parquet(args.output/'teacher.parquet')
    assert list(output) == folds.COLUMNS
    assert len(output) == 498849 and receipt['games'] == 240
    assert receipt['teacher_sha256'] == cf.file_hash(args.output/'teacher.parquet')
    assert not output.duplicated(folds.KEYS).any()


@pytest.mark.parametrize('problem', ['duplicate_fold','smoke','in_sample','pass_119','corrupt_state','swapped_keys'])
def test_assembly_rejects_wrong_teacher_before_publish(assembly_inputs, tmp_path, problem):
    from shutil import copytree
    bad = tmp_path/'bad'
    copytree(assembly_inputs[0],bad)
    runs = [bad, *assembly_inputs[1:]]
    receipt = json.loads((bad/'receipt.json').read_bytes())
    if problem == 'duplicate_fold':
        runs[-1] = bad
    elif problem == 'smoke':
        receipt['smoke'] = True
    elif problem == 'in_sample':
        identity = json.loads((bad/'identity.json').read_bytes())
        identity['training_games'][0] = identity['held_out_games'][0]
        receipt['identity_sha256'] = cf.hash_json(identity)
        (bad/'identity.json').write_text(json.dumps(identity))
    elif problem == 'pass_119':
        receipt['final_pass'] = 119
    elif problem == 'corrupt_state':
        with (bad/'training_state/pass_000120.pt').open('ab') as stream:
            stream.write(b'corrupt checkpoint')
    else:
        table = pd.read_parquet(bad/'predictions.parquet')
        table.loc[0,'game_id'] = -1
        table.to_parquet(bad/'predictions.parquet',index=False)
        receipt['predictions_sha256'] = cf.file_hash(bad/'predictions.parquet')
    (bad/'receipt.json').write_text(json.dumps(receipt))
    output = tmp_path/'result'
    with pytest.raises(ValueError):
        cf.merge(SimpleNamespace(cache=cf.CACHE,raw_dir=cf.RAW,output=output,runs=runs))
    assert not output.exists()
