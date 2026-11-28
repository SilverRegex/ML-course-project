"""Independent real-data prelaunch checks; no model fitting or outcome scoring.

Run with CUDA_VISIBLE_DEVICES='' .venv-neural/bin/python
research/final_ensemble/test_final.py. The acceptance receipt records the exact
source generation checked; rerunning after a source change needs a new receipt.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT/'src'), str(ROOT/'scripts')]
import common
import train as campaign
import fit_leading_normalization as normalization
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import SOURCE, _load_reference


class PrelaunchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('Hide GPUs for independent CPU prelaunch checks')
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        cls.begun = time.monotonic()
        cls.manifest, cls.roster, cls.cache = common.load_parent()
        cls.assignment = common.read(HERE/'game_folds.json')
        contract_path = common.RUN/'normalization/fold_0_smoke.json'
        if contract_path.exists():
            cls.contract = normalization.load_contract(contract_path, common.CACHE_SHA)
        else:
            held = cls.roster[cls.roster.game_id.isin(cls.assignment['folds'][0]['held_games'])].head(4).reset_index(drop=True)
            fit = cls.roster[~cls.roster.game_id.isin(held.game_id)].head(128).reset_index(drop=True)
            spec = importlib.util.spec_from_file_location('independent_gate_normalization', normalization.__file__)
            fitter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fitter)
            fitter.split_keys = common.split_keys
            reference, cfg = _load_reference(SOURCE)
            view = dict(training=fit, validation=held,
                        data={key: cls.cache['data'][key] for key in fit.game_play_id},
                        source_configuration=cls.manifest['source_configuration'],
                        source_sha256=cls.manifest['source_sha256'])
            cls.contract = fitter.fit_contract(view, reference, cfg, common.CACHE_SHA)
        reference, cls.cfg = _load_reference(SOURCE)
        cls.reference = normalization.apply_normalization(reference, cls.contract)
        cls.report = dict(schema='corrected-final-prelaunch-checks-v1', cache_sha256=common.CACHE_SHA,
                          assignment_sha256=common.digest(cls.assignment),
                          smoke_normalization_sha256=cls.contract['contract_sha256'], checks=[])

    def test_01_full_population_and_folds(self):
        roster, plan = self.roster, self.assignment
        self.assertEqual((len(roster), roster.game_id.nunique()), (14103, 272))
        self.assertEqual(set(roster.week), set(range(1, 19)))
        self.assertEqual(plan['population_sha256'], common.digest(common.play_keys(roster)))
        self.assertEqual((plan['plays'], plan['games'], plan['rows']), (14103, 272, 561607))
        universe = set(map(int, roster.game_id))
        held_seen = []
        for number, fold in enumerate(plan['folds'], 1):
            fit, held = set(fold['fit_games']), set(fold['held_games'])
            self.assertEqual(fold['fold'], number)
            self.assertFalse(fit & held)
            self.assertEqual(fit | held, universe)
            fitting = roster[roster.game_id.isin(fit)]
            holding = roster[roster.game_id.isin(held)]
            self.assertEqual(common.digest(common.play_keys(fitting)), fold['fit_keys_sha256'])
            self.assertEqual(common.digest(common.play_keys(holding)), fold['held_play_keys_sha256'])
            self.assertEqual((len(fitting), len(holding)), (fold['fit_plays'], fold['held_plays']))
            held_seen.extend(held)
        self.assertEqual(len(held_seen), len(set(held_seen)))
        self.assertEqual(set(held_seen), universe)
        keys = common.raw_labels(roster, self.manifest)
        self.assertEqual(len(keys), 561607)
        self.assertFalse(keys.duplicated(common.KEYS).any())
        cached = pd.concat([item['o_df'][common.KEYS] for item in self.cache['data'].values()], ignore_index=True)
        for key in common.KEYS:
            cached[key] = cached[key].astype('int64')
        self.assertEqual(common.key_hash(cached), common.key_hash(keys))
        self.assertEqual(len(cached), len(keys))
        for fold in plan['folds']:
            part = keys[keys.game_id.isin(fold['held_games'])]
            self.assertEqual((len(part), common.key_hash(part)), (fold['held_rows'], fold['held_keys_sha256']))
        from train_champion_reference import EXCLUSIONS
        self.assertEqual(len(EXCLUSIONS), 5)
        self.assertFalse(set(roster.game_play_id) & set(EXCLUSIONS))
        self.report['checks'].append(dict(name='raw_all18_cohort_and_game_exclusion', plays=14103,
                                          games=272, rows=len(keys), raw_keys_sha256=common.key_hash(keys)))

    def test_02_train_only_normalization(self):
        # Reproduce the documented smoke membership without calling the mutable
        # campaign loader or accessing a held feature/target object in the fitter.
        held = self.roster[self.roster.game_id.isin(self.assignment['folds'][0]['held_games'])].head(4).reset_index(drop=True)
        fit = self.roster[~self.roster.game_id.isin(held.game_id)].head(128).reset_index(drop=True)
        allowed = {key: self.cache['data'][key] for key in fit.game_play_id}
        view = dict(training=fit, validation=held, data=allowed,
                    source_configuration=self.manifest['source_configuration'],
                    source_sha256=self.manifest['source_sha256'])
        spec = importlib.util.spec_from_file_location('independent_final_normalization', normalization.__file__)
        fitter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fitter)
        fitter.split_keys = common.split_keys
        fitter.verify_cache_binding(self.contract, view)
        reference, cfg = _load_reference(SOURCE)
        actual = fitter.fit_contract(view, reference, cfg, common.CACHE_SHA)
        for key in ('feature_mean', 'feature_std', 'target_mean', 'target_std',
                    'feature_count', 'target_count', 'split', 'recipe'):
            self.assertEqual(actual[key], self.contract[key], key)
        count = sum(int(np.prod(item['o_data'].shape[:2])) for item in allowed.values())
        self.assertEqual(set(actual['target_count'].values()), {count})
        self.assertFalse(set(fit.game_id) & set(held.game_id))
        # Full fitting explicitly accepts empty held metadata; selection fitting
        # must reject any held game among fitting games, including disjoint plays.
        full_view = dict(training=self.roster, validation=self.roster.iloc[:0])
        self.assertEqual(common.split_keys(full_view)[1], [])
        with self.assertRaises(ValueError):
            common.split_keys(dict(training=self.roster.iloc[:1], validation=self.roster.iloc[:1]))
        self.report['checks'].append(dict(name='normalization_recomputed_from_fitting_entries_only',
                                          fitting_plays=len(fit), held_plays=len(held), requested_rows=count))

    def test_03_cached_and_raw_observations(self):
        worst = {family: 0.0 for family in campaign.FAMILIES}
        plays = []
        directions = set()
        generator = np.random.default_rng(5873)
        for week, week_roster in self.roster.groupby('week'):
            raw = common.raw_week('input', int(week), week_roster, self.manifest)
            summary = raw.drop_duplicates(common.KEYS[:2])
            chosen = summary.groupby('play_direction', sort=True).head(1)[common.KEYS[:2]]
            selected = week_roster.merge(chosen, on=common.KEYS[:2], validate='one_to_one').reset_index(drop=True)
            dataset = LeadingPlayDataset(self.reference, self.cfg, selected, self.cache['data'],
                                         train=False, include_route_history=True)
            for index, record in selected.iterrows():
                obs = raw[(raw.game_id == int(record.game_id)) & (raw.play_id == int(record.play_id))]
                meta = obs.loc[obs.player_to_predict].drop_duplicates('nfl_id').sort_values('nfl_id')
                horizon = int(meta.num_frames_output.iloc[0])
                request = pd.DataFrame(dict(game_id=int(record.game_id), play_id=int(record.play_id),
                                            nfl_id=np.repeat(meta.nfl_id.to_numpy(), horizon),
                                            frame_id=np.tile(np.arange(1, horizon+1), len(meta))))
                request = request.iloc[generator.permutation(len(request))].reset_index(drop=True)
                shuffled = obs.iloc[generator.permutation(len(obs))].reset_index(drop=True)
                parsed = campaign.serving.parse_play(request, shuffled)
                direct = campaign.serving.encode(parsed, self.contract)
                direct['route_landmarks'] = campaign.landmarks(parsed, self.contract)
                cached = leading_collate([dataset[index]])
                for family in campaign.FAMILIES:
                    a, b = campaign.selected(cached, family), campaign.selected(direct, family)
                    self.assertEqual(set(a), set(b), family)
                    for name in a:
                        self.assertEqual(a[name].shape, b[name].shape, (family, name))
                        if a[name].is_floating_point():
                            error = float((a[name]-b[name]).abs().max())
                            worst[family] = max(worst[family], error)
                            self.assertLess(error, 2e-5, (week, record.game_play_id, family, name))
                        else:
                            self.assertTrue(torch.equal(a[name], b[name]), (family, name))
                twice = campaign.reflected(campaign.reflected(shuffled))
                for name in ('x', 'y', 'ball_land_x', 'ball_land_y'):
                    np.testing.assert_allclose(twice[name], shuffled[name], rtol=0, atol=2e-14)
                for name in ('dir', 'o'):
                    error = ((twice[name]-shuffled[name]+180.) % 360.)-180.
                    self.assertLess(float(np.abs(error).max()), 1e-12)
                self.assertEqual(len(np.unique(parsed.take)), len(request))
                expected = parsed.ids[:parsed.targets][parsed.take//parsed.horizon]
                np.testing.assert_array_equal(expected, request.nfl_id)
                np.testing.assert_array_equal(parsed.take % parsed.horizon + 1, request.frame_id)
                directions.add(bool(parsed.left))
                plays.append([int(week), int(record.game_id), int(record.play_id)])
            print(f'Raw/cache parity: week {int(week)}, {len(plays)} plays checked', flush=True)
        self.assertEqual(directions, {False, True})
        self.assertEqual(len(plays), 36)
        self.report['checks'].append(dict(name='raw_vs_cached_observation_features', plays=plays,
                                          both_directions=True, randomized_request_and_history_order=True,
                                          max_absolute_normalized_feature_error=worst, tolerance=2e-5))

    def test_04_final_update_counts(self):
        steps, omitted = divmod(14103, 64)
        self.assertEqual((steps, omitted), (220, 23))
        self.assertEqual((120*steps, 90*steps), (26400, 19800))
        self.assertEqual((14103+63)//64, 221)
        self.report['checks'].append(dict(name='fixed_final_update_budget', batch_size=64, backbone_passes=120,
                                          optimizer_updates=26400, ema_updates=19800,
                                          shuffled_tail_plays_per_pass=omitted, full_play_head_batches=221))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrelaunchChecks)
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    if result.wasSuccessful():
        report = PrelaunchChecks.report
        report.update(passed=True, seconds=time.monotonic()-PrelaunchChecks.begun,
                      source_sha256={str(path.relative_to(ROOT)): common.sha(path) for path in
                                     (Path(__file__), HERE/'train.py', HERE/'common.py', HERE/'game_folds.json',
                                      ROOT/'src/nfl_leading_dataset.py', ROOT/'src/nfl_route_history.py',
                                      Path(normalization.__file__), Path(campaign.serving.__file__))})
        target = common.RUN/'prelaunch_acceptance.json'
        common.put(target, report)
        print(json.dumps(dict(passed=True, receipt=str(target), seconds=report['seconds'])), flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
