# Cell 0
"""
royXGB Kaggle Inference Notebook
===================================
🏒 Patrick Roy Edition (#33) - XGBoost ensemble
ahem... Jordan Edition #23 (only ran 1 5-fold.) 🏀

🏈🏈🏈 NFL BIG DATA BOWL 2025 - Prediction 🏈🏈🏈

by: Peter Cebo

Dataset: https://www.kaggle.com/datasets/cebo26033/stanley-cup-rings-plugging-my-ears/data
"""

import os
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from pathlib import Path

import kaggle_evaluation.nfl_inference_server

# ============================================================================
# CONFIG
# ============================================================================

# Kaggle dataset path (update if needed)
MODEL_DIR = Path('/kaggle/input/stanley-cup-rings-plugging-my-ears/royXGB')

# Which models to use: 'all' (33), 'lowo' (18), or 'fold' (5)
MODEL_SET = 'all'

OFFENSE_POSITIONS = ['WR', 'TE', 'RB', 'FB', 'QB']
DEFENSE_POSITIONS = ['CB', 'FS', 'SS', 'S', 'MLB', 'ILB', 'OLB', 'LB', 'DE', 'DT', 'NT']
CHASER_THRESHOLD = 7

FEATURES_65 = [
    'frame_offset', 'time_sec', 'frame_squared', 'log_frame', 'is_early', 'is_mid', 'is_late',
    's', 'a', 'dir', 'o', 's_x', 's_y', 'a_x', 'a_y',
    'x', 'y', 'dist_from_sideline', 'dist_from_endzone',
    'dist_to_ball', 'angle_to_ball', 'closing_speed', 'time_to_ball', 'ball_pull_dx', 'ball_pull_dy',
    'physics_dx', 'physics_dy', 'adjusted_dx', 'adjusted_dy',
    'dir_change_1', 'dir_change_2', 'dir_change_3',
    's_roll3', 's_ema', 's_max_3', 's_min_3', 'speed_trend',
    'vec_to_nearest_opp_x', 'vec_to_nearest_opp_y', 'dist_to_nearest_opp', 'angle_to_nearest_opp', 'dist_from_los',
    'geo_vector_x', 'geo_vector_y', 'geo_distance', 'geo_required_vx', 'geo_required_vy',
    'velocity_x_delta', 'velocity_y_delta',
    'a_lag1', 'a_lag2', 'a_lag3',
    'velocity_x_std_3', 'velocity_y_std_3', 's_std_3',
    'velocity_x_lag2', 'velocity_y_lag2', 'velocity_x_lag3', 'velocity_y_lag3', 'velocity_x_lag5', 'velocity_y_lag5',
    'velocity_x_diff2', 'velocity_y_diff2', 'velocity_x_diff3', 'velocity_y_diff3',
]

# ============================================================================
# GLOBAL MODEL CACHE
# ============================================================================

MODELS = None

def load_models():
    """Load all model sets into memory."""
    global MODELS
    
    if MODELS is not None:
        return MODELS
    
    MODELS = {'lowo': {}, 'fold': {}}
    
    # Load LOWO models (18 weeks)
    for week in range(1, 19):
        MODELS['lowo'][week] = {}
        for pos_group in ['offense', 'd_chaser', 'd_zone']:
            dx_path = MODEL_DIR / f'lowo_w{week:02d}_{pos_group}_dx.json'
            dy_path = MODEL_DIR / f'lowo_w{week:02d}_{pos_group}_dy.json'
            
            if dx_path.exists() and dy_path.exists():
                model_dx = xgb.XGBRegressor()
                model_dy = xgb.XGBRegressor()
                model_dx.load_model(dx_path)
                model_dy.load_model(dy_path)
                MODELS['lowo'][week][pos_group] = {'dx': model_dx, 'dy': model_dy}
    
    # Load 5-fold models
    for fold in range(5):
        MODELS['fold'][fold] = {}
        for pos_group in ['offense', 'd_chaser', 'd_zone']:
            dx_path = MODEL_DIR / f'fold_{fold}_{pos_group}_dx.json'
            dy_path = MODEL_DIR / f'fold_{fold}_{pos_group}_dy.json'
            
            if dx_path.exists() and dy_path.exists():
                model_dx = xgb.XGBRegressor()
                model_dy = xgb.XGBRegressor()
                model_dx.load_model(dx_path)
                model_dy.load_model(dy_path)
                MODELS['fold'][fold][pos_group] = {'dx': model_dx, 'dy': model_dy}
    
    print(f"Loaded {len(MODELS['lowo'])} LOWO + {len(MODELS['fold'])} fold model sets")
    return MODELS

# ============================================================================
# HELPERS
# ============================================================================

def normalize_play_direction(df):
    """Normalize all plays to 'left' direction."""
    df = df.copy()
    if 'play_direction' not in df.columns:
        return df
    
    right = df['play_direction'] == 'right'
    if right.sum() > 0:
        df.loc[right, 'x'] = 120.0 - df.loc[right, 'x']
        df.loc[right, 'y'] = 53.3 - df.loc[right, 'y']
        for col in ['dir', 'o']:
            if col in df.columns:
                df.loc[right, col] = (df.loc[right, col] + 180.0) % 360.0
        if 'ball_land_x' in df.columns:
            df.loc[right, 'ball_land_x'] = 120.0 - df.loc[right, 'ball_land_x']
        if 'ball_land_y' in df.columns:
            df.loc[right, 'ball_land_y'] = 53.3 - df.loc[right, 'ball_land_y']
    
    return df

def unnormalize_predictions(pred_x, pred_y, play_direction):
    """Convert predictions back to original coordinate system."""
    pred_x = np.array(pred_x)
    pred_y = np.array(pred_y)
    
    right = np.array(play_direction) == 'right'
    if right.sum() > 0:
        pred_x[right] = 120.0 - pred_x[right]
        pred_y[right] = 53.3 - pred_y[right]
    
    return pred_x, pred_y

def angle_diff(a1, a2):
    """Calculate angle difference handling wraparound."""
    diff = a1 - a2
    return ((diff + 180) % 360) - 180

def classify_position_group(position, dist_to_ball):
    """Classify player into position group."""
    if position in OFFENSE_POSITIONS:
        return 'offense'
    elif position in DEFENSE_POSITIONS:
        return 'd_chaser' if dist_to_ball <= CHASER_THRESHOLD else 'd_zone'
    return 'offense'  # fallback

def compute_spatial_features_for_play(play_df, target_nfl_id):
    """Compute spatial features for a single player in a play."""
    features = {}
    positions = play_df[['x', 'y']].values
    nfl_ids = play_df['nfl_id'].values
    sides = play_df['player_side'].values
    
    target_idx = np.where(nfl_ids == target_nfl_id)[0]
    if len(target_idx) == 0:
        return features
    
    target_idx = target_idx[0]
    target_pos = positions[target_idx]
    target_side = sides[target_idx]
    
    target_vx = play_df.iloc[target_idx].get('s_x', 0)
    target_vy = play_df.iloc[target_idx].get('s_y', 0)
    
    opp_mask = sides != target_side
    opp_pos = positions[opp_mask]
    
    if len(opp_pos) > 0:
        opp_dists = np.linalg.norm(opp_pos - target_pos, axis=1)
        sorted_idx = np.argsort(opp_dists)
        nearest_opp = opp_pos[sorted_idx[0]]
        vec_to_opp = nearest_opp - target_pos
        
        features['vec_to_nearest_opp_x'] = vec_to_opp[0]
        features['vec_to_nearest_opp_y'] = vec_to_opp[1]
        features['dist_to_nearest_opp'] = opp_dists[sorted_idx[0]]
        
        vel_vec = np.array([target_vx, target_vy])
        vel_mag = np.linalg.norm(vel_vec)
        opp_mag = np.linalg.norm(vec_to_opp)
        if vel_mag > 0.1 and opp_mag > 0.1:
            cos_angle = np.dot(vel_vec, vec_to_opp) / (vel_mag * opp_mag)
            features['angle_to_nearest_opp'] = np.arccos(np.clip(cos_angle, -1, 1))
        else:
            features['angle_to_nearest_opp'] = 0
    else:
        features['vec_to_nearest_opp_x'] = 0
        features['vec_to_nearest_opp_y'] = 0
        features['dist_to_nearest_opp'] = 30
        features['angle_to_nearest_opp'] = 0
    
    offense_mask = np.array([s == 'Offense' for s in sides])
    if offense_mask.sum() > 0:
        los_x = np.mean(positions[offense_mask, 0])
        features['dist_from_los'] = target_pos[0] - los_x
    else:
        features['dist_from_los'] = 0
    
    return features

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(input_df, test_df):
    """
    Engineer all 65 features for prediction.
    
    Args:
        input_df: Input tracking data
        test_df: Test rows to predict (game_id, play_id, nfl_id, frame_id)
    
    Returns:
        DataFrame with features and prediction targets
    """
    
    # Store play directions for unnormalization later
    play_dirs = input_df[['game_id', 'play_id', 'play_direction']].drop_duplicates()
    
    # Normalize FIRST
    input_df = normalize_play_direction(input_df)
    
    # THEN compute velocity components
    dir_rad = np.radians(input_df['dir'])
    input_df['s_x'] = input_df['s'] * np.cos(dir_rad)
    input_df['s_y'] = input_df['s'] * np.sin(dir_rad)
    input_df['a_x'] = input_df['a'] * np.cos(dir_rad)
    input_df['a_y'] = input_df['a'] * np.sin(dir_rad)
    
    # Players to predict
    mask = input_df['player_to_predict'] == True
    players = input_df[mask].copy()
    players = players.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])
    g = ['game_id', 'play_id', 'nfl_id']
    
    # Base features
    players['dist_to_ball'] = np.sqrt(
        (players['x'] - players['ball_land_x'])**2 +
        (players['y'] - players['ball_land_y'])**2
    )
    players['dist_from_sideline'] = np.minimum(players['y'], 53.3 - players['y'])
    players['dist_from_endzone'] = np.minimum(players['x'], 120.0 - players['x'])
    
    # Direction lags
    for lag in [1, 2, 3]:
        players[f'dir_lag{lag}'] = players.groupby(g)['dir'].shift(lag)
    
    # Speed features
    players['s_roll3'] = players.groupby(g)['s'].transform(lambda x: x.rolling(3, min_periods=1).mean())
    players['s_ema'] = players.groupby(g)['s'].transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())
    players['s_max_3'] = players.groupby(g)['s'].transform(lambda x: x.rolling(3, min_periods=1).max())
    players['s_min_3'] = players.groupby(g)['s'].transform(lambda x: x.rolling(3, min_periods=1).min())
    players['s_lag1'] = players.groupby(g)['s'].shift(1)
    players['speed_trend'] = players['s'] - players['s_lag1'].fillna(players['s'])
    
    # Velocity deltas
    players['s_x_lag1'] = players.groupby(g)['s_x'].shift(1)
    players['s_y_lag1'] = players.groupby(g)['s_y'].shift(1)
    players['velocity_x_delta'] = players['s_x'] - players['s_x_lag1'].fillna(players['s_x'])
    players['velocity_y_delta'] = players['s_y'] - players['s_y_lag1'].fillna(players['s_y'])
    
    # Velocity lags 2, 3, 5
    for lag in [2, 3, 5]:
        players[f's_x_lag{lag}'] = players.groupby(g)['s_x'].shift(lag)
        players[f's_y_lag{lag}'] = players.groupby(g)['s_y'].shift(lag)
        players[f'velocity_x_lag{lag}'] = players[f's_x_lag{lag}']
        players[f'velocity_y_lag{lag}'] = players[f's_y_lag{lag}']
    
    # Velocity diffs
    for lag in [2, 3]:
        players[f'velocity_x_diff{lag}'] = players['s_x'] - players[f's_x_lag{lag}'].fillna(players['s_x'])
        players[f'velocity_y_diff{lag}'] = players['s_y'] - players[f's_y_lag{lag}'].fillna(players['s_y'])
    
    # Acceleration lags
    for lag in [1, 2, 3]:
        players[f'a_lag{lag}'] = players.groupby(g)['a'].shift(lag)
    
    # Velocity std
    players['velocity_x_std_3'] = players.groupby(g)['s_x'].transform(lambda x: x.rolling(3, min_periods=1).std()).fillna(0)
    players['velocity_y_std_3'] = players.groupby(g)['s_y'].transform(lambda x: x.rolling(3, min_periods=1).std()).fillna(0)
    players['s_std_3'] = players.groupby(g)['s'].transform(lambda x: x.rolling(3, min_periods=1).std()).fillna(0)
    
    # Get last frame per player
    last_frames = players.groupby(g).last().reset_index()
    
    # Compute spatial features
    spatial_features_dict = {}
    for (game_id, play_id), play_df in input_df.groupby(['game_id', 'play_id']):
        last_frame_id = play_df['frame_id'].max()
        play_last = play_df[play_df['frame_id'] == last_frame_id]
        predict_players = play_last[play_last['player_to_predict'] == True]['nfl_id'].values
        
        for nfl_id in predict_players:
            key = (game_id, play_id, nfl_id)
            spatial_features_dict[key] = compute_spatial_features_for_play(play_last, nfl_id)
    
    # Build samples from test_df
    samples = []
    last_dict = last_frames.set_index(g).to_dict('index')
    
    for _, row in test_df.iterrows():
        key = (row['game_id'], row['play_id'], row['nfl_id'])
        frame_offset = int(row['frame_id'])
        
        if key not in last_dict:
            # Fallback - no data for this player
            samples.append({
                'game_id': key[0], 'play_id': key[1], 'nfl_id': key[2],
                'frame_id': frame_offset,
                'pred_dx': 0, 'pred_dy': 0,
                'pos_group': 'offense',
                'play_direction': 'left',
            })
            continue
        
        last = last_dict[key]
        spatial_feats = spatial_features_dict.get(key, {})
        
        last_x, last_y = last['x'], last['y']
        last_s, last_a = last['s'], last['a']
        last_dir, last_o = last['dir'], last['o']
        last_s_x, last_s_y = last['s_x'], last['s_y']
        last_a_x, last_a_y = last['a_x'], last['a_y']
        ball_x, ball_y = last['ball_land_x'], last['ball_land_y']
        dist_to_ball = last['dist_to_ball']
        position = last['player_position']
        
        # Get play direction for this play
        play_dir_row = play_dirs[(play_dirs['game_id'] == key[0]) & (play_dirs['play_id'] == key[1])]
        play_direction = play_dir_row['play_direction'].values[0] if len(play_dir_row) > 0 else 'left'
        
        dir_change_1 = angle_diff(last_dir, last.get('dir_lag1', last_dir)) if pd.notna(last.get('dir_lag1')) else 0
        dir_change_2 = angle_diff(last_dir, last.get('dir_lag2', last_dir)) if pd.notna(last.get('dir_lag2')) else 0
        dir_change_3 = angle_diff(last_dir, last.get('dir_lag3', last_dir)) if pd.notna(last.get('dir_lag3')) else 0
        
        ball_dx = ball_x - last_x
        ball_dy = ball_y - last_y
        dist = max(dist_to_ball, 0.1)
        norm = max(np.sqrt(ball_dx**2 + ball_dy**2), 0.01)
        
        pos_group = classify_position_group(position, dist_to_ball)
        
        dt = frame_offset / 10.0
        time_remaining = max(dt, 0.1)
        physics_dx = last_s_x * dt
        physics_dy = last_s_y * dt
        adjusted_dx = last_s_x * dt + 0.5 * last_a_x * dt * dt
        adjusted_dy = last_s_y * dt + 0.5 * last_a_y * dt * dt
        
        sample = {
            'game_id': key[0], 'play_id': key[1], 'nfl_id': key[2],
            'frame_id': frame_offset,
            'pos_group': pos_group,
            'play_direction': play_direction,
            'last_x': last_x,
            'last_y': last_y,
            
            # Features
            'frame_offset': frame_offset,
            'time_sec': dt,
            'frame_squared': frame_offset ** 2,
            'log_frame': np.log1p(frame_offset),
            'is_early': int(frame_offset <= 10),
            'is_mid': int(10 < frame_offset <= 20),
            'is_late': int(frame_offset > 20),
            's': last_s, 'a': last_a, 'dir': last_dir, 'o': last_o,
            's_x': last_s_x, 's_y': last_s_y, 'a_x': last_a_x, 'a_y': last_a_y,
            'x': last_x, 'y': last_y,
            'dist_from_sideline': last.get('dist_from_sideline', min(last_y, 53.3 - last_y)),
            'dist_from_endzone': last.get('dist_from_endzone', min(last_x, 120.0 - last_x)),
            'dist_to_ball': dist_to_ball,
            'angle_to_ball': np.arctan2(ball_dy, ball_dx),
            'closing_speed': last_s_x * (ball_dx/norm) + last_s_y * (ball_dy/norm),
            'time_to_ball': min(dist / max(last_s, 0.1), 10.0),
            'ball_pull_dx': (1.0 / (1.0 + dist)) * ball_dx / norm,
            'ball_pull_dy': (1.0 / (1.0 + dist)) * ball_dy / norm,
            'physics_dx': physics_dx, 'physics_dy': physics_dy,
            'adjusted_dx': adjusted_dx, 'adjusted_dy': adjusted_dy,
            'dir_change_1': dir_change_1, 'dir_change_2': dir_change_2, 'dir_change_3': dir_change_3,
            's_roll3': last.get('s_roll3', last_s) if pd.notna(last.get('s_roll3')) else last_s,
            's_ema': last.get('s_ema', last_s) if pd.notna(last.get('s_ema')) else last_s,
            's_max_3': last.get('s_max_3', last_s) if pd.notna(last.get('s_max_3')) else last_s,
            's_min_3': last.get('s_min_3', last_s) if pd.notna(last.get('s_min_3')) else last_s,
            'speed_trend': last.get('speed_trend', 0) if pd.notna(last.get('speed_trend')) else 0,
            'vec_to_nearest_opp_x': spatial_feats.get('vec_to_nearest_opp_x', 0),
            'vec_to_nearest_opp_y': spatial_feats.get('vec_to_nearest_opp_y', 0),
            'dist_to_nearest_opp': spatial_feats.get('dist_to_nearest_opp', 30),
            'angle_to_nearest_opp': spatial_feats.get('angle_to_nearest_opp', 0),
            'dist_from_los': spatial_feats.get('dist_from_los', 0),
            'geo_vector_x': physics_dx, 'geo_vector_y': physics_dy,
            'geo_distance': np.sqrt(physics_dx**2 + physics_dy**2),
            'geo_required_vx': ball_dx / time_remaining,
            'geo_required_vy': ball_dy / time_remaining,
            'velocity_x_delta': last.get('velocity_x_delta', 0) if pd.notna(last.get('velocity_x_delta')) else 0,
            'velocity_y_delta': last.get('velocity_y_delta', 0) if pd.notna(last.get('velocity_y_delta')) else 0,
            'a_lag1': last.get('a_lag1', last_a) if pd.notna(last.get('a_lag1')) else last_a,
            'a_lag2': last.get('a_lag2', last_a) if pd.notna(last.get('a_lag2')) else last_a,
            'a_lag3': last.get('a_lag3', last_a) if pd.notna(last.get('a_lag3')) else last_a,
            'velocity_x_std_3': last.get('velocity_x_std_3', 0) if pd.notna(last.get('velocity_x_std_3')) else 0,
            'velocity_y_std_3': last.get('velocity_y_std_3', 0) if pd.notna(last.get('velocity_y_std_3')) else 0,
            's_std_3': last.get('s_std_3', 0) if pd.notna(last.get('s_std_3')) else 0,
            'velocity_x_lag2': last.get('velocity_x_lag2', last_s_x) if pd.notna(last.get('velocity_x_lag2')) else last_s_x,
            'velocity_y_lag2': last.get('velocity_y_lag2', last_s_y) if pd.notna(last.get('velocity_y_lag2')) else last_s_y,
            'velocity_x_lag3': last.get('velocity_x_lag3', last_s_x) if pd.notna(last.get('velocity_x_lag3')) else last_s_x,
            'velocity_y_lag3': last.get('velocity_y_lag3', last_s_y) if pd.notna(last.get('velocity_y_lag3')) else last_s_y,
            'velocity_x_lag5': last.get('velocity_x_lag5', last_s_x) if pd.notna(last.get('velocity_x_lag5')) else last_s_x,
            'velocity_y_lag5': last.get('velocity_y_lag5', last_s_y) if pd.notna(last.get('velocity_y_lag5')) else last_s_y,
            'velocity_x_diff2': last.get('velocity_x_diff2', 0) if pd.notna(last.get('velocity_x_diff2')) else 0,
            'velocity_y_diff2': last.get('velocity_y_diff2', 0) if pd.notna(last.get('velocity_y_diff2')) else 0,
            'velocity_x_diff3': last.get('velocity_x_diff3', 0) if pd.notna(last.get('velocity_x_diff3')) else 0,
            'velocity_y_diff3': last.get('velocity_y_diff3', 0) if pd.notna(last.get('velocity_y_diff3')) else 0,
        }
        
        samples.append(sample)
    
    return pd.DataFrame(samples)

# ============================================================================
# PREDICTION
# ============================================================================

def predict_with_models(samples_df, models, model_set='all'):
    """
    Generate predictions by averaging across model sets.
    
    Args:
        samples_df: DataFrame with features
        models: Dict of loaded models
        model_set: 'all' (33), 'lowo' (18), or 'fold' (5)
    
    Returns:
        Arrays of pred_dx, pred_dy
    """
    
    n_samples = len(samples_df)
    all_dx_preds = []
    all_dy_preds = []
    
    # Determine which model sets to use
    if model_set == 'all':
        model_keys = [('lowo', w) for w in range(1, 19)] + [('fold', f) for f in range(5)]
    elif model_set == 'lowo':
        model_keys = [('lowo', w) for w in range(1, 19)]
    elif model_set == 'fold':
        model_keys = [('fold', f) for f in range(5)]
    else:
        raise ValueError(f"Unknown model_set: {model_set}")
    
    for model_type, model_id in model_keys:
        model_dict = models[model_type].get(model_id, {})
        if not model_dict:
            continue
        
        dx_preds = np.zeros(n_samples)
        dy_preds = np.zeros(n_samples)
        
        for pos_group in ['offense', 'd_chaser', 'd_zone']:
            if pos_group not in model_dict:
                continue
            
            mask = samples_df['pos_group'] == pos_group
            if mask.sum() == 0:
                continue
            
            X = samples_df.loc[mask, FEATURES_65].fillna(0)
            
            dx_preds[mask] = model_dict[pos_group]['dx'].predict(X)
            dy_preds[mask] = model_dict[pos_group]['dy'].predict(X)
        
        all_dx_preds.append(dx_preds)
        all_dy_preds.append(dy_preds)
    
    # Average across all model sets
    avg_dx = np.mean(all_dx_preds, axis=0)
    avg_dy = np.mean(all_dy_preds, axis=0)
    
    return avg_dx, avg_dy

# ============================================================================
# MAIN PREDICT FUNCTION (Kaggle API)
# ============================================================================

def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame:
    """
    Kaggle prediction function.
    
    Args:
        test: Polars DataFrame with columns [game_id, play_id, nfl_id, frame_id]
        test_input: Polars DataFrame with tracking data
    
    Returns:
        Polars DataFrame with columns [game_id, play_id, nfl_id, frame_id, x, y]
    """
    
    # Load models on first call
    models = load_models()
    
    # Convert to pandas
    test_df = test.to_pandas()
    input_df = test_input.to_pandas()
    
    # Engineer features
    samples_df = engineer_features(input_df, test_df)
    
    # Predict with ensemble
    pred_dx, pred_dy = predict_with_models(samples_df, models, model_set=MODEL_SET)
    
    # Convert dx/dy to absolute positions (normalized)
    pred_x = samples_df['last_x'].values + pred_dx
    pred_y = samples_df['last_y'].values + pred_dy
    
    # Unnormalize back to original coordinates
    pred_x, pred_y = unnormalize_predictions(pred_x, pred_y, samples_df['play_direction'].values)
    
    # Build output DataFrame
    output = pl.DataFrame({
        'x': pred_x,
        'y': pred_y,
    })
    
    return output

# ============================================================================
# MAIN
# ============================================================================

inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/nfl-big-data-bowl-2026-prediction/',))

# Cell 1

