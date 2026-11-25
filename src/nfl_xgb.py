"""Baseline 2: gradient-boosted trees on constant-velocity residuals.

Two XGBoost regressors predict (x - cv_x) and (y - cv_y) per player-frame row,
using release-frame kinematics, history summaries, landing-point geometry,
role encoding, forecast time, and neighbour/team-shape features.
"""
import json

import numpy as np
import pandas as pd
import nfl_feats as nf

CATS = ['player_side', 'player_role', 'player_position', 'play_direction']

# features constant within a play/player (release-time context)
BASE = ['s', 'a', 'dir_sin', 'dir_cos', 'o_sin', 'o_cos', 'vx', 'vy', 'dir_o_diff',
        'n_obs', 'height_in', 'weight_lb', 'age_days',
        'b_dist', 'b_ang_sin', 'b_ang_cos', 'bx', 'by', 'closing', 'b_perp',
        't_to_land', 'reach_at_H', 'b_covers', 'dir_sign',
        'x_from_land', 'y_from_land', 'depth_from_yardline', 'land_from_yardline',
        'num_frames_output', 'absolute_yardline_number']
HIST = [f'{n}_{W}' for W in (5, 10, 20)
        for n in ('s_mean', 's_max', 'a_mean', 'a_max', 'path', 'dir_std', 'n',
                  'dx_net', 'dy_net', 's_acc', 'straight')]
NBR = [f'{p}{k}_{q}' for p in ('tm', 'op') for k in (1, 2, 3)
       for q in ('dist', 'closing', 'relx', 'rely', 'rvx', 'rvy')] + \
      ['n_tm', 'n_op', 'off_cx', 'off_cy', 'off_sx', 'off_sy', 'off_n',
       'def_cx', 'def_cy', 'def_sx', 'def_sy', 'def_n',
       'grp_dx', 'grp_dy', 'oth_dx', 'oth_dy', 'sep_cx', 'sep_cy']
TIME = ['t', 't_norm']
LAND = ['b_dist', 'b_ang_sin', 'b_ang_cos', 'bx', 'by', 'closing', 'b_perp',
        't_to_land', 'b_covers', 'x_from_land', 'y_from_land', 'land_from_yardline']
CATEGORY_ATTRIBUTE = 'nfl_categories'
VERSION_ATTRIBUTE = 'nfl_feature_version'


def design_matrix(df: pd.DataFrame, cats=None):
    """Fit category labels once on training rows, then reuse them for other rows.

    Unknown or missing labels use code -1. History features must be rebuilt
    with the current feature definition before they enter a new model.
    """
    if 'feature_version' not in df or not df.feature_version.eq(nf.FEATURE_VERSION).all():
        raise ValueError('Feature definitions changed; rebuild with scripts/build_cache.py')
    if cats is None:
        cats = {c: df[c].astype('category').cat.categories.tolist() for c in CATS}
    X = df[BASE + HIST + NBR].astype(np.float32).copy()
    for c in CATS:
        X[c] = pd.Categorical(df[c], categories=cats[c]).codes.astype(np.int32)
    X['t'] = df['t'].astype(np.float32)
    X['t_norm'] = df['t_norm'].astype(np.float32)
    X['t_sq'] = (df['t'] ** 2).astype(np.float32)
    X['cv_speed'] = np.hypot(df.vx, df.vy).astype(np.float32)
    # velocity of the constant-velocity path evaluated at t
    X['dt_x'] = (nf.DT * df['t'] * df['vx']).astype(np.float32)
    X['dt_y'] = (nf.DT * df['t'] * df['vy']).astype(np.float32)
    if np.isinf(X.to_numpy()).any():
        raise ValueError('Design matrix contains infinite feature values')
    return X, cats


def align_cats(X, cats):
    """Encode raw categorical labels. Integer codes cannot be realigned safely."""
    for c in CATS:
        if pd.api.types.is_numeric_dtype(X[c]):
            raise ValueError('Pass raw labels to design_matrix(df, cats=training_categories)')
        X[c] = pd.Categorical(X[c], categories=cats[c]).codes.astype(np.int32)
    return X


def attach_model_metadata(model, cats):
    """Save training labels and feature version inside the XGBoost model file."""
    labels = {c: list(cats[c]) for c in CATS}
    model.set_attr(**{CATEGORY_ATTRIBUTE: json.dumps(labels, sort_keys=True),
                      VERSION_ATTRIBUTE: str(nf.FEATURE_VERSION)})


def categories_from_models(models):
    """Read and check metadata before using a pair of coordinate models."""
    categories = []
    for axis in ('x', 'y'):
        model = models[axis]
        raw = model.attr(CATEGORY_ATTRIBUTE)
        if raw is None or model.attr(VERSION_ATTRIBUTE) != str(nf.FEATURE_VERSION):
            raise ValueError(
                'Saved model lacks current feature/category metadata; '
                'rebuild caches and retrain with scripts/baseline_xgb.py')
        labels = json.loads(raw)
        if set(labels) != set(CATS) or any(not isinstance(labels[c], list) for c in CATS):
            raise ValueError('Saved model contains invalid category metadata')
        categories.append(labels)
    if categories[0] != categories[1]:
        raise ValueError('Coordinate models use different training category mappings')
    return categories[0]


def predict_residual(model, matrix):
    """Validation and serving both use the early-stopping-selected trees."""
    import xgboost as xgb

    best = model.attr('best_iteration')
    rounds = model.num_boosted_rounds() if best is None else int(best) + 1
    if not 1 <= rounds <= model.num_boosted_rounds():
        raise ValueError('Saved best_iteration is outside the model tree range')
    return model.predict(xgb.DMatrix(matrix), iteration_range=(0, rounds))
