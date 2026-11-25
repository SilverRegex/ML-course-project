# Cell 0
import os

import kaggle_evaluation.nfl_inference_server
import datetime
import logging
from tqdm import tqdm
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import polars as pl
import numpy as np
import os
from scipy.spatial import distance
import math
import gc
import pickle
import logging
import os
import sys
import datetime
import pandas as pd
import numpy as np
import os
from scipy.spatial import distance  # cupyx.scipy -> scipy
import math
from scipy.signal import savgol_filter
import polars.selectors as cs
import time
import warnings

warnings.filterwarnings("ignore")


FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3
FIELD_LENGTH, FIELD_WIDTH = 120.0, 53.3
FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3

# Cell 1
FEATURE_SETS = {
    "ALL": [
        "x",
        "y",
        "player_to_predict",
        "absolute_yardline_number",
        "player_weight",
        "s",
        "a",
        "dir",
        "o",
        "num_frames_output",
        "ball_land_x",
        "ball_land_y",
        "dist_from_left_sideline",
        "dist_from_right_sideline",
        "dist_from_own_endzone",
        "dist_from_opp_endzone",
        "player_height_feet",
        "velocity_x",
        "velocity_y",
        "orientation_x",
        "orientation_y",
        "direction_x",
        "direction_y",
        "distance_to_target_x",
        "distance_to_target_y",
        "distance_to_ball",
        "angle_to_ball",
        "velocity_toward_ball",
        "ball_direction_x",
        "ball_direction_y",
        "closing_speed",
        "momentum_x",
        "momentum_y",
        "kinetic_energy",
        "orientation_diff",
        "throw_frame_id",
        "time_since_pass",
        "time_to_endpoint",
        "geo_endpoint_x",
        "geo_endpoint_y",
        "velocity_x_delta",
        "velocity_y_delta",
        "distance_to_ball_delta",
        "dir_delta",
        "velocity_x_delta_delta",
        "velocity_y_delta_delta",
        "distance_to_ball_delta_delta",
        "velocity_x_lag1",
        "velocity_y_lag1",
        "velocity_x_delta_lag1",
        "velocity_y_delta_lag1",
        "velocity_x_lag2",
        "velocity_y_lag2",
        "velocity_x_delta_lag2",
        "velocity_y_delta_lag2",
        "velocity_x_lag3",
        "velocity_y_lag3",
        "velocity_x_delta_lag3",
        "velocity_y_delta_lag3",
        "velocity_x_lag5",
        "velocity_y_lag5",
        "velocity_x_delta_lag5",
        "velocity_y_delta_lag5",
        "velocity_x_lag7",
        "velocity_y_lag7",
        "velocity_x_delta_lag7",
        "velocity_y_delta_lag7",
        "x_rolling_mean_3",
        "y_rolling_mean_3",
        "velocity_x_rolling_mean_3",
        "velocity_x_rolling_std_3",
        "velocity_y_rolling_mean_3",
        "velocity_y_rolling_std_3",
        "velocity_x_delta_rolling_mean_3",
        "velocity_x_delta_rolling_std_3",
        "velocity_y_delta_rolling_mean_3",
        "velocity_y_delta_rolling_std_3",
        "x_rolling_mean_5",
        "y_rolling_mean_5",
        "velocity_x_rolling_mean_5",
        "velocity_x_rolling_std_5",
        "velocity_y_rolling_mean_5",
        "velocity_y_rolling_std_5",
        "velocity_x_delta_rolling_mean_5",
        "velocity_x_delta_rolling_std_5",
        "velocity_y_delta_rolling_mean_5",
        "velocity_y_delta_rolling_std_5",
        "x_rolling_mean_7",
        "y_rolling_mean_7",
        "velocity_x_rolling_mean_7",
        "velocity_x_rolling_std_7",
        "velocity_y_rolling_mean_7",
        "velocity_y_rolling_std_7",
        "velocity_x_delta_rolling_mean_7",
        "velocity_x_delta_rolling_std_7",
        "velocity_y_delta_rolling_mean_7",
        "velocity_y_delta_rolling_std_7",
        "velocity_x_ema_0.1",
        "velocity_y_ema_0.1",
        "velocity_x_ema_0.3",
        "velocity_y_ema_0.3",
        "velocity_x_ema_0.5",
        "velocity_y_ema_0.5",
        "curvature_signed",
        "curvature_abs",
        "curvature_signed_rolling_mean_3",
        "curvature_signed_rolling_std_3",
        "curvature_abs_rolling_mean_3",
        "curvature_abs_rolling_std_3",
        "curvature_signed_rolling_mean_5",
        "curvature_signed_rolling_std_5",
        "curvature_abs_rolling_mean_5",
        "curvature_abs_rolling_std_5",
        "curvature_signed_rolling_mean_7",
        "curvature_signed_rolling_std_7",
        "curvature_abs_rolling_mean_7",
        "curvature_abs_rolling_std_7",
        "dist_to_closest_opponent_to_ball",
        "dist_to_closest_teammate_to_ball",
        "dist_to_opponent_centroid",
        "dist_to_teammate_centroid",
        "opponent_team_std_x",
        "opponent_team_std_y",
        "teammate_team_std_x",
        "teammate_team_std_y",
        "dist_to_closest_opponent",
        "dist_to_2nd_closest_opponent",
        "vel_x_closest_opponent",
        "vel_y_closest_opponent",
        "rel_vel_x_closest_opponent",
        "rel_vel_y_closest_opponent",
        "closest_opponent_cross",
        "opponents_within_3_yards",
        "opponents_within_5_yards",
        "dist_to_closest_teammate",
        "vel_x_closest_teammate",
        "vel_y_closest_teammate",
        "rel_vel_x_closest_teammate",
        "rel_vel_y_closest_teammate",
        "closest_teammate_cross",
        "teammates_within_5_yards",
        "dist_to_closest_opponent_delta",
        "dist_to_closest_teammate_delta",
        "velocity_alignment",
        "velocity_perpindicular",
        "acceleration_alignment",
        "acceleration_perpindicular",
        "passer_x",
        "passer_y",
        "passer_distance",
        "vel_to_passer_alignment",
        "vel_to_passer_perp",
        "bearing_to_passer_signed",
        "bearing_to_passer_sin",
        "bearing_to_passer_cos",
        "pass_distance_x",
        "pass_distance_y",
        "pass_distance",
        "pass_speed",
        "pass_speed_x",
        "pass_speed_y",
        "cos_sim_to_ball_dir",
        "age",
        "max_risk_opponent",
        "dist_to_max_risk_opponent",
        "sum_risk_opponents",
    ],
    "TOP50": [
        "acceleration_alignment",
        "age",
        "angle_to_ball",
        "ball_direction_x",
        "ball_direction_y",
        "ball_land_y",
        "bearing_to_passer_sin",
        "closest_opponent_cross",
        "closing_speed",
        "dir",
        "dist_from_left_sideline",
        "dist_from_right_sideline",
        "dist_to_2nd_closest_opponent",
        "dist_to_closest_opponent",
        "dist_to_opponent_centroid",
        "dist_to_teammate_centroid",
        "distance_to_ball_delta_delta",
        "distance_to_ball_delta",
        "distance_to_ball",
        "distance_to_target_x",
        "distance_to_target_y",
        "momentum_x",
        "momentum_y",
        "num_frames_output",
        "pass_distance",
        "pass_speed_x",
        "pass_speed_y",
        "pass_speed",
        "passer_distance",
        "rel_vel_x_closest_opponent",
        "rel_vel_y_closest_opponent",
        "rel_vel_y_closest_teammate",
        "s",
        "time_since_pass",
        "vel_to_passer_alignment",
        "vel_x_closest_opponent",
        "vel_y_closest_opponent",
        "velocity_perpindicular",
        "velocity_toward_ball",
        "velocity_x_delta_delta",
        "velocity_x_delta_lag1",
        "velocity_x_delta_lag3",
        "velocity_x_delta_lag5",
        "velocity_x_delta_rolling_mean_3",
        "velocity_x_delta_rolling_std_5",
        "velocity_x_delta_rolling_std_7",
        "velocity_x_delta",
        "velocity_x_ema_0.1",
        "velocity_x_ema_0.3",
        "velocity_x_ema_0.5",
        "velocity_x_lag7",
        "velocity_x_rolling_mean_3",
        "velocity_x_rolling_std_3",
        "velocity_x",
        "velocity_y_delta_delta",
        "velocity_y_delta_lag1",
        "velocity_y_delta_lag3",
        "velocity_y_delta_lag5",
        "velocity_y_delta_rolling_mean_3",
        "velocity_y_delta_rolling_mean_5",
        "velocity_y_delta_rolling_std_5",
        "velocity_y_delta_rolling_std_7",
        "velocity_y_delta",
        "velocity_y_ema_0.3",
        "velocity_y_ema_0.5",
        "velocity_y_lag1",
        "velocity_y_lag7",
        "velocity_y_rolling_mean_3",
        "velocity_y_rolling_std_3",
        "velocity_y",
        "x",
        "y",
    ],
    "BASE": [
        "absolute_yardline_number",  # ヤードライン
        "acceleration_alignment",  # 加速度とボール方向の内積
        "acceleration_perpindicular",  # 加速度とボール方向の外積
        "age",  # 年齢
        "ball_direction_x",  # ボール落下地点への方向ベクトルX
        "ball_direction_y",  # ボール落下地点への方向ベクトルY
        "ball_land_x",  # ボール落下地点X
        "ball_land_y",  # ボール落下地点Y
        "bearing_to_passer_cos",  # パサーへの方位 (Cos)
        "bearing_to_passer_sin",  # パサーへの方位 (Sin)
        "closing_speed",  # ボールへの接近速度
        "cos_sim_to_ball_dir",  # 選手の向きとパス方向のコサイン類似度
        "dist_from_left_sideline",  # サイドラインからの距離
        "dist_from_opp_endzone",  # エンドゾーンからの距離
        "dist_from_own_endzone",  # エンドゾーンからの距離
        "dist_from_right_sideline",  # サイドラインからの距離
        "dist_to_2nd_closest_opponent",  # 2番目に近い敵への距離
        "dist_to_closest_opponent_delta",  # 最も近い敵との距離の変化
        "dist_to_closest_opponent_to_ball",  # (ボールに)最も近い敵への距離
        "dist_to_closest_opponent",  # 最も近い敵への距離
        "dist_to_closest_teammate_delta",  # 最も近い味方との距離の変化
        "dist_to_closest_teammate_to_ball",  # (ボールに)最も近い味方への距離
        "dist_to_closest_teammate",  # 最も近い味方への距離
        "dist_to_opponent_centroid",  # 敵チーム重心への距離
        "dist_to_teammate_centroid",  # 味方チーム重心への距離
        "distance_to_ball_delta_delta",  # ボールへの距離の変化のデ
        "distance_to_ball_delta",  # ボールへの距離の変化
        "distance_to_ball",  # ボール落下地点への距離
        "num_frames_output",  # 予測対象の総フレーム数
        "orientation_x",  # 向きのSin (o より優先)
        "orientation_y",  # 向きのCos (o より優先)
        "pass_distance",  # パス飛距離
        "pass_speed_x",  # パス平均速度X
        "pass_speed_y",  # パス平均速度Y
        "pass_speed",  # パス平均速度
        "passer_distance",  # パサーへの距離
        "passer_x",  # パサーのX座標 (フレームごと)
        "passer_y",  # パサーのY座標 (フレームごと)
        "player_height_feet",  # 身長 (フィート)
        "player_to_predict",  # 予測対象フラグ
        "player_weight",  # 体重
        "rel_vel_x_closest_opponent",  # 最も近い敵との相対速度X
        "rel_vel_x_closest_teammate",  # 最も近い味方との相対速度X
        "rel_vel_y_closest_opponent",  # 最も近い敵との相対速度Y
        "rel_vel_y_closest_teammate",  # 最も近い味方との相対速度Y
        "time_since_pass",  # パスからの経過時間
        "vel_to_passer_alignment",  # パサーに向かう速度
        "vel_to_passer_perp",  # パサーへの垂直速度
        "velocity_alignment",  # 速度とボール方向の内積
        "velocity_perpindicular",  # 速度とボール方向の外積
        "velocity_toward_ball",  # ボールに向かう速度
        "velocity_x_delta_delta",  # X方向の躍度 (Jerk)
        "velocity_x_delta",  # X方向の加速度 (a より優先)
        "velocity_x",  # X方向の速度 (s, dir より優先)
        "velocity_y_delta_delta",  # Y方向の躍度 (Jerk)
        "velocity_y_delta",  # Y方向の加速度 (a より優先)
        "velocity_y",  # Y方向の速度 (s, dir より優先)
        "x",  # 現在のX座標
        "y",  # 現在のY座標
        "geo_endpoint_x",
        "geo_endpoint_y",
    ],
    "RAW": [
        "a",
        "absolute_yardline_number",
        "ball_land_x",
        "ball_land_y",
        "dir",
        "frame_id",
        "game_id",
        "nfl_id",
        "num_frames_output",
        "o",
        "play_direction",
        "play_id",
        "player_birth_date",
        "player_height",
        "player_name",
        "player_side",
        "player_to_predict",
        "player_weight",
        "s",
        "x",
        "y",
    ],
    "MINIMAL": [
        "a",
        "absolute_yardline_number",
        "age",
        "ball_land_x",
        "ball_land_y",
        "bearing_to_passer_signed",
        "closest_opponent_cross",
        "closing_speed",
        "dir",
        "dist_from_left_sideline",
        "dist_from_opp_endzone",
        "dist_from_own_endzone",
        "dist_from_right_sideline",
        "dist_to_2nd_closest_opponent",
        "dist_to_closest_opponent",
        "dist_to_closest_teammate",
        "distance_to_ball",
        "num_frames_output",
        "o",
        "pass_distance_x",
        "pass_distance_y",
        "pass_speed_x",
        "pass_speed_y",
        "passer_distance",
        "player_height_feet",
        "player_weight",
        "time_since_pass",
        "vel_to_passer_alignment",
        "vel_x_closest_opponent",
        "vel_y_closest_opponent",
        "velocity_x_delta",
        "velocity_x",
        "velocity_y_delta",
        "velocity_y",
        "x",
        "y",
        "player_to_predict",
        # Fourier encoding(n_fourier_features = 9)
        # そのまま使う特徴量 (n_other_features = 28)
    ],
    "FINAL": [
        "a",
        "absolute_yardline_number",
        "age",
        "ball_land_x",
        "ball_land_y",
        "bearing_to_passer_signed",
        "closest_opponent_cross",
        "closing_speed",
        "direction_x",
        "direction_y",
        "dist_from_left_sideline",
        "dist_from_opp_endzone",
        "dist_from_own_endzone",
        "dist_from_right_sideline",
        "dist_to_2nd_closest_opponent",
        "dist_to_closest_opponent",
        "dist_to_closest_teammate",
        "distance_to_ball",
        "num_frames_output",
        "orientation_x",
        "orientation_y",
        "pass_distance_x",
        "pass_distance_y",
        "pass_speed_x",
        "pass_speed_y",
        "passer_distance",
        "player_height_feet",
        "player_weight",
        "time_since_pass",
        "vel_to_passer_alignment",
        "vel_x_closest_opponent",
        "vel_y_closest_opponent",
        "velocity_x_delta_delta",
        "velocity_x_delta",
        "velocity_x",
        "velocity_y_delta_delta",
        "velocity_y_delta",
        "velocity_y",
        "x",
        "y",
        "player_to_predict",
        "geo_endpoint_x",
        "geo_endpoint_y",
    ],
}

ID_COLS = ["game_id", "play_id", "nfl_id", "frame_id"]
N_SPLITS = 5

PLAYER_POSITIONS = {
    "WR": 0,
    "CB": 1,
    "FS": 2,
    "TE": 3,
    "QB": 4,
    "SS": 5,
    "RB": 6,
    "ILB": 7,
    "OLB": 8,
    "MLB": 9,
    "FB": 10,
    "DE": 11,
    "S": 12,
    "DT": 13,
    "NT": 14,
    "T": 15,
    "LB": 16,
    "P": 17,
    "K": 18,
    "UNK": 19,
}
PLAYER_ROLE = {
    "Defensive Coverage": 0,
    "Other Route Runner": 1,
    "Targeted Receiver": 2,
    "Passer": 3,
    "UNK": 4,
}

# Cell 2
def cdist_manual(XA, XB):
    """Numpy版 cdist"""
    XA_sq = np.sum(XA**2, axis=1)[:, None]
    XB_sq = np.sum(XB**2, axis=1)[None, :]
    cross = XA @ XB.T
    # 負の値がsqrtエラーを引き起こすのを防ぐ
    return np.sqrt(np.maximum(XA_sq + XB_sq - 2 * cross, 0.0))


def calculate_pairwise_risk(
    coords, vels, sigma_ttca=1.8, sigma_dca=0.3, sigma_bearing=2.0
):
    """
    論文 Snapshot (Uhlemann et al., 2025) に基づく衝突リスク行列を計算する

    coords: (N, 2) - 全プレイヤーの位置 [x, y]
    vels:   (N, 2) - 全プレイヤーの速度 [vx, vy]

    Returns:
        risk_matrix: (N, N) - 各ペア間の衝突リスクスコア (0.0 ~ 1.0)
    """
    N = coords.shape[0]
    if N < 2:
        return np.zeros((N, N))

    # 1. 相対位置と相対速度 (Broadcasting: N, N, 2)
    # r_ij = p_j - p_i
    p_rel = coords[None, :, :] - coords[:, None, :]
    v_rel = vels[None, :, :] - vels[:, None, :]

    # 2. 内積とノルムの二乗
    # p_rel . v_rel
    dot_p_v = np.sum(p_rel * v_rel, axis=2)
    # |v_rel|^2
    v_rel_sq = np.sum(v_rel**2, axis=2)
    # |p_rel|^2
    p_rel_sq = np.sum(p_rel**2, axis=2)

    # 3. Time-to-Closest-Approach (ttca)
    # ttca = - (p . v) / |v|^2
    # 0除算回避
    v_rel_sq_safe = np.where(v_rel_sq < 1e-6, 1e-6, v_rel_sq)
    ttca = -dot_p_v / v_rel_sq_safe

    # 過去の接近(ttca < 0)は考慮せず、現在は発散しているとみなし ttca=0 (現在時刻) として扱うか、
    # 遠ざかっているためリスク小とする。ここでは現在時刻を基準とするため負の値は0にクリップ
    ttca = np.maximum(ttca, 0.0)

    # 4. Distance-to-Closest-Approach (dca)
    # 未来の相対位置: p_future = p_rel + v_rel * ttca
    p_future = p_rel + v_rel * ttca[:, :, None]
    dca = np.linalg.norm(p_future, axis=2)

    # 5. Bearing Angle Derivative (alpha_dot)
    # 2D cross product: (x * vy - y * vx) / |p|^2
    cross_prod = p_rel[:, :, 0] * v_rel[:, :, 1] - p_rel[:, :, 1] * v_rel[:, :, 0]
    p_rel_sq_safe = np.where(p_rel_sq < 1e-6, 1e-6, p_rel_sq)
    bearing_deriv = cross_prod / p_rel_sq_safe

    # 6. Risk Formula
    term_ttca = (ttca / sigma_ttca) ** 2
    term_dca = (dca / sigma_dca) ** 2
    term_bearing = (bearing_deriv / sigma_bearing) ** 2

    risk = np.exp(-0.5 * (term_ttca + term_dca + term_bearing))

    # 自分自身とのリスクは0
    np.fill_diagonal(risk, 0.0)

    return risk


def unrelative_feats(df: pl.DataFrame) -> pl.DataFrame:
    dist_from_left_sideline = pl.col("y")
    dist_from_right_sideline = FIELD_Y_MAX - pl.col("y")
    dist_from_own_endzone = pl.col("x")
    dist_from_opp_endzone = FIELD_X_MAX - pl.col("x")
    df = df.with_columns(
        dist_from_left_sideline.alias("dist_from_left_sideline"),
        dist_from_right_sideline.alias("dist_from_right_sideline"),
        dist_from_own_endzone.alias("dist_from_own_endzone"),
        dist_from_opp_endzone.alias("dist_from_opp_endzone"),
    )
    return df


def basic_features(df: pl.DataFrame) -> pl.DataFrame:
    """Polars の Expression を使ってベクトル化"""

    # player_height
    height_extracted = pl.col("player_height").str.extract_groups(r"^(\d+)[\s-]+(\d+)$")
    player_height_feet = (
        height_extracted.struct.field("1").cast(pl.Float64)
        + height_extracted.struct.field("2").cast(pl.Float64) / 12.0
    )

    # 角度と速度
    dir_rad = pl.col("dir").fill_null(0) * (np.pi / 180)
    o_rad = pl.col("o").fill_null(0) * (np.pi / 180)
    velocity_x = pl.col("s") * dir_rad.sin()
    velocity_y = pl.col("s") * dir_rad.cos()

    # ボールへの距離・角度
    distance_to_target_x = pl.col("ball_land_x") - pl.col("x")
    distance_to_target_y = pl.col("ball_land_y") - pl.col("y")
    distance_to_ball = (
        distance_to_target_x.pow(2) + distance_to_target_y.pow(2)
    ).sqrt()
    angle_to_ball = pl.arctan2(distance_to_target_y, distance_to_target_x)
    ball_direction_x = distance_to_target_x / (distance_to_ball + 1e-6)
    ball_direction_y = distance_to_target_y / (distance_to_ball + 1e-6)

    # 物理特徴量
    mass_kg = pl.col("player_weight").fill_null(200.0) / 2.20462

    orientation_diff = (pl.col("o") - pl.col("dir")).abs()
    orientation_diff_wrapped = pl.min_horizontal(
        orientation_diff, 360 - orientation_diff
    )

    # Polarsのwith_columnsで一括追加
    df = df.with_columns(
        player_height_feet.alias("player_height_feet"),
        velocity_x.alias("velocity_x"),
        velocity_y.alias("velocity_y"),
        o_rad.sin().alias("orientation_x"),
        o_rad.cos().alias("orientation_y"),
        dir_rad.sin().alias("direction_x"),
        dir_rad.cos().alias("direction_y"),
        distance_to_target_x.alias("distance_to_target_x"),
        distance_to_target_y.alias("distance_to_target_y"),
        distance_to_ball.alias("distance_to_ball"),
        angle_to_ball.alias("angle_to_ball"),
        (velocity_x * angle_to_ball.cos() + velocity_y * angle_to_ball.sin()).alias(
            "velocity_toward_ball"
        ),
        ball_direction_x.alias("ball_direction_x"),
        ball_direction_y.alias("ball_direction_y"),
        (velocity_x * ball_direction_x + velocity_y * ball_direction_y).alias(
            "closing_speed"
        ),
        (
            pl.when(pl.col("player_side") == "Offense")
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
        ).alias("is_offense"),
        (mass_kg * velocity_x).alias("momentum_x"),
        (mass_kg * velocity_y).alias("momentum_y"),
        (0.5 * mass_kg * pl.col("s").pow(2)).alias("kinetic_energy"),
        orientation_diff_wrapped.alias("orientation_diff"),
    )

    # プレイ内のスローフレームIDをjoin
    throw_frame_ids = df.group_by(["game_id", "play_id"]).agg(
        pl.col("frame_id").max().alias("throw_frame_id")
    )

    df = df.join(throw_frame_ids, on=["game_id", "play_id"], how="left")

    df = df.with_columns(
        (pl.col("frame_id") - pl.col("throw_frame_id")).alias("time_since_pass")
    )

    return df


def sequence_features(df: pl.DataFrame) -> pl.DataFrame:
    """Polars の Window 関数 (over) を使って一括処理"""
    df = df.sort(["game_id", "play_id", "nfl_id", "frame_id"])

    group_cols = ["game_id", "play_id", "nfl_id"]
    new_features_exprs = []  # Polarsの式を格納するリスト

    # --- Deltas ---
    delta_cols_to_calc = ["velocity_x", "velocity_y", "distance_to_ball", "dir"]
    delta_exprs = [
        pl.col(col).diff().over(group_cols).alias(f"{col}_delta")
        for col in delta_cols_to_calc
        if col in df.columns
    ]
    new_features_exprs.extend(delta_exprs)
    df = df.with_columns(delta_exprs)  # すぐに列を追加

    # --- Delta-Deltas ---
    delta_delta_cols_to_calc = [
        "velocity_x_delta",
        "velocity_y_delta",
        "distance_to_ball_delta",
    ]
    delta_delta_exprs = [
        pl.col(col).diff().over(group_cols).alias(f"{col}_delta")
        for col in delta_delta_cols_to_calc
        if col in df.columns
    ]
    new_features_exprs.extend(delta_delta_exprs)
    df = df.with_columns(delta_delta_exprs)

    # --- Lags ---
    lag_cols_to_calc = [
        "velocity_x",
        "velocity_y",
        "velocity_x_delta",
        "velocity_y_delta",
    ]
    lag_exprs = []
    for lag in [1, 2, 3, 5, 7]:
        lag_exprs.extend(
            [
                pl.col(col).shift(lag).over(group_cols).alias(f"{col}_lag{lag}")
                for col in lag_cols_to_calc
                if col in df.columns
            ]
        )
    new_features_exprs.extend(lag_exprs)

    # --- Rolling ---
    rolling_cols_to_calc = [
        "x",
        "y",
        "velocity_x",
        "velocity_y",
        "velocity_x_delta",
        "velocity_y_delta",
    ]
    rolling_exprs = []
    for window in [3, 5, 7]:
        for col in rolling_cols_to_calc:
            if col in df.columns:
                rolling_exprs.append(
                    pl.col(col)
                    .rolling_mean(window, min_periods=1)
                    .over(group_cols)
                    .alias(f"{col}_rolling_mean_{window}")
                )
                # 元のコードの `if col != "x" or col != "y":` は常にTrueになるバグ
                # `and` が意図したものと解釈して修正
                if col != "x" and col != "y":
                    rolling_exprs.append(
                        pl.col(col)
                        .rolling_std(window, min_periods=1)
                        .over(group_cols)
                        .alias(f"{col}_rolling_std_{window}")
                    )
    new_features_exprs.extend(rolling_exprs)

    # --- EMA (to_pandas() が不要になり高速化) ---
    ema_exprs = []
    for alpha in [0.1, 0.3, 0.5]:
        if "velocity_x" in df.columns:
            ema_exprs.append(
                pl.col("velocity_x")
                .ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True)
                .over(group_cols)
                .alias(f"velocity_x_ema_{alpha}")
            )
        if "velocity_y" in df.columns:
            ema_exprs.append(
                pl.col("velocity_y")
                .ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True)
                .over(group_cols)
                .alias(f"velocity_y_ema_{alpha}")
            )
    new_features_exprs.extend(ema_exprs)

    # --- Lags, Rolling, EMA を一括で追加 ---
    df = df.with_columns(lag_exprs + rolling_exprs + ema_exprs)

    # --- Curvature ---
    direction_diff = pl.col("dir").diff().over(group_cols).fill_null(0.0)
    direction_diff_wrapped = ((direction_diff + 180.0) % 360.0) - 180.0
    # s=0 の場合に nan (None) にする
    s_no_zero = pl.when(pl.col("s") == 0).then(None).otherwise(pl.col("s"))

    curvature_expr = (
        (
            (direction_diff_wrapped * (np.pi / 180))
            / (s_no_zero.cast(pl.Float32) * 0.1 + 1e-6)
        )
        .fill_null(0.0)
        .cast(pl.Float32)
    )

    df = df.with_columns(curvature_expr.alias("curvature_signed"))
    df = df.with_columns(pl.col("curvature_signed").abs().alias("curvature_abs"))

    # --- Rolling Curvature ---
    rolling_curve_exprs = []
    # 'curvaature_abs' のタイポを修正
    rolling_cols_to_calc_curve = ["curvature_signed", "curvature_abs"]
    for window in [3, 5, 7]:
        for col in rolling_cols_to_calc_curve:
            if col in df.columns:
                rolling_curve_exprs.append(
                    pl.col(col)
                    .rolling_mean(window, min_periods=1)
                    .over(group_cols)
                    .alias(f"{col}_rolling_mean_{window}")
                )
                rolling_curve_exprs.append(
                    pl.col(col)
                    .rolling_std(window, min_periods=1)
                    .over(group_cols)
                    .alias(f"{col}_rolling_std_{window}")
                )
    new_features_exprs.extend(rolling_curve_exprs)
    df = df.with_columns(rolling_curve_exprs)

    # --- Fill Nulls ---
    # ここまでの処理で追加されたすべての列名を取得
    new_feature_cols = [expr.meta.output_name() for expr in new_features_exprs]
    # 'curvature_signed', 'curvature_abs' もリストに追加
    new_feature_cols.extend(["curvature_signed", "curvature_abs"])

    # set() で重複を除外し、dfに存在する列のみを対象
    cols_to_fill = [col for col in set(new_feature_cols) if col in df.columns]

    if cols_to_fill:
        df = df.with_columns(pl.col(cols_to_fill).fill_null(0))

    return df


def player_interaction_features(df: pl.DataFrame, logger) -> pl.DataFrame:
    """
    フレームごとのループ処理を Polars/Numpy で実行
    Snapshot論文に基づく Collision Risk 特徴量を追加
    """
    # logger.info("Generating player interaction features (including Collision Risk)...")

    processed_play_dfs = []

    group_keys = ["game_id", "play_id", "frame_id"]
    n_groups = df.n_unique(subset=group_keys)
    frame_groups = df.group_by(group_keys)

    # 特徴量カラム名を事前に定義
    feature_cols = [
        # --- 1. ボール落下地点関連 ---
        "rank_dist_to_ball",
        "dist_to_closest_opponent_to_ball",
        "dist_to_closest_teammate_to_ball",
        # --- 2. チーム全体の統計量 ---
        "dist_to_opponent_centroid",
        "dist_to_teammate_centroid",
        "opponent_team_std_x",
        "opponent_team_std_y",
        "teammate_team_std_x",
        "teammate_team_std_y",
        # --- 3. 選手間の相互作用 (敵 - 距離ベース) ---
        "dist_to_closest_opponent",
        "dist_to_2nd_closest_opponent",
        "vel_x_closest_opponent",
        "vel_y_closest_opponent",
        "rel_vel_x_closest_opponent",
        "rel_vel_y_closest_opponent",
        "closest_opponent_cross",
        "opponents_within_3_yards",
        "opponents_within_5_yards",
        # --- 4. 選手間の相互作用 (味方 - 距離ベース) ---
        "dist_to_closest_teammate",
        "vel_x_closest_teammate",
        "vel_y_closest_teammate",
        "rel_vel_x_closest_teammate",
        "rel_vel_y_closest_teammate",
        "closest_teammate_cross",
        "teammates_within_5_yards",
        # --- 5. 【新規】衝突リスク (Collision Risk) ベース ---
        "max_risk_opponent",  # 最もリスクの高い敵のリスクスコア (0~1)
        "dist_to_max_risk_opponent",  # 最もリスクの高い敵までの距離
        "sum_risk_opponents",  # 全敵プレイヤーからのリスク総和
    ]

    for (game_id, play_id, frame_id), frame_df in tqdm(
        frame_groups, total=n_groups, desc="Processing plays (frames)", disable=True
    ):
        frame_features_df = frame_df.select(
            ["game_id", "play_id", "frame_id", "nfl_id"]
        )

        if frame_df.get_column("ball_land_x").is_null().any() or len(frame_df) < 2:
            nan_exprs = [pl.lit(np.nan).alias(col) for col in feature_cols]
            frame_features_df = frame_features_df.with_columns(nan_exprs)
            processed_play_dfs.append(frame_features_df)
            continue

        n_players = len(frame_df)

        # --- データの準備 (Numpy) ---
        all_player_coords = frame_df.select(["x", "y"]).to_numpy().astype(float)
        all_player_vels = (
            frame_df.select(["velocity_x", "velocity_y"]).to_numpy().astype(float)
        )
        ball_land_coords = (
            frame_df.select(["ball_land_x", "ball_land_y"]).head(1).to_numpy()
        )

        # --- 1. ボール落下地点関連 ---
        dist_to_ball_all = distance.cdist(all_player_coords, ball_land_coords)
        frame_df = frame_df.with_columns(
            pl.lit(pl.Series(dist_to_ball_all)).alias("dist_to_ball_landing")
        )

        frame_features_df = frame_features_df.with_columns(
            frame_df.get_column("dist_to_ball_landing")
            .rank(method="min")
            .cast(pl.Float64)
            .alias("rank_dist_to_ball")
        )

        # 最近傍の敵/味方の距離計算ロジック (既存と同じ)
        min_position = int(dist_to_ball_all.argmin())
        closest_side_scalar = frame_df.get_column("player_side")[min_position]

        opponents_df_ball = frame_df.filter(
            pl.col("player_side") != closest_side_scalar
        )
        dist_opp_ball = np.nan
        if not opponents_df_ball.is_empty():
            min_pos_opp = int(
                opponents_df_ball.get_column("dist_to_ball_landing").to_numpy().argmin()
            )
            closest_opponent_to_ball = opponents_df_ball[min_pos_opp, :]
            opp_ball_coords = closest_opponent_to_ball.select(["x", "y"]).to_numpy()
            dist_opp_ball = np.linalg.norm(all_player_coords - opp_ball_coords, axis=1)

        frame_features_df = frame_features_df.with_columns(
            pl.lit(pl.Series(dist_opp_ball)).alias("dist_to_closest_opponent_to_ball")
        )

        teammates_df_ball = frame_df.filter(
            pl.col("player_side") == closest_side_scalar
        )
        dist_team_ball_final = np.nan
        if not teammates_df_ball.is_empty():
            min_pos_team = int(
                teammates_df_ball.get_column("dist_to_ball_landing").to_numpy().argmin()
            )
            closest_teammate_to_ball = teammates_df_ball[min_pos_team, :]
            team_ball_coords = closest_teammate_to_ball.select(["x", "y"]).to_numpy()
            dist_team_ball = np.linalg.norm(
                all_player_coords - team_ball_coords, axis=1
            )
            closest_teammate_id = closest_teammate_to_ball.get_column("nfl_id")[0]
            is_closest_teammate = (
                frame_df.get_column("nfl_id") == closest_teammate_id
            ).to_numpy()
            dist_team_ball_final = np.where(is_closest_teammate, np.nan, dist_team_ball)

        frame_features_df = frame_features_df.with_columns(
            pl.lit(pl.Series(dist_team_ball_final)).alias(
                "dist_to_closest_teammate_to_ball"
            )
        )

        # --- 2. チーム統計量 (既存と同じ) ---
        is_offense = (frame_df.get_column("player_side") == "Offense").to_numpy()
        off_coords = all_player_coords[is_offense]
        def_coords = all_player_coords[~is_offense]

        # ... (Centroid/Std 計算: 既存コードと同じため省略せずに記述が必要ですが、長いのでロジックは維持と仮定) ...
        off_centroid = (
            np.mean(off_coords, axis=0)
            if len(off_coords) > 0
            else np.array([np.nan, np.nan])
        )
        def_centroid = (
            np.mean(def_coords, axis=0)
            if len(def_coords) > 0
            else np.array([np.nan, np.nan])
        )
        off_std = (
            np.std(off_coords, axis=0)
            if len(off_coords) > 0
            else np.array([np.nan, np.nan])
        )
        def_std = (
            np.std(def_coords, axis=0)
            if len(def_coords) > 0
            else np.array([np.nan, np.nan])
        )

        dist_to_off_centroid = np.linalg.norm(all_player_coords - off_centroid, axis=1)
        dist_to_def_centroid = np.linalg.norm(all_player_coords - def_centroid, axis=1)
        s_is_offense = pl.Series(is_offense)

        frame_features_df = frame_features_df.with_columns(
            pl.when(s_is_offense)
            .then(dist_to_def_centroid)
            .otherwise(dist_to_off_centroid)
            .alias("dist_to_opponent_centroid"),
            pl.when(s_is_offense)
            .then(dist_to_off_centroid)
            .otherwise(dist_to_def_centroid)
            .alias("dist_to_teammate_centroid"),
            pl.when(s_is_offense)
            .then(def_std[0])
            .otherwise(off_std[0])
            .alias("opponent_team_std_x"),
            pl.when(s_is_offense)
            .then(def_std[1])
            .otherwise(off_std[1])
            .alias("opponent_team_std_y"),
            pl.when(s_is_offense)
            .then(off_std[0])
            .otherwise(def_std[0])
            .alias("teammate_team_std_x"),
            pl.when(s_is_offense)
            .then(off_std[1])
            .otherwise(def_std[1])
            .alias("teammate_team_std_y"),
        )

        # --- 3 & 4 & 5. 相互作用とCollision Risk ---

        # 距離行列 (Distance Matrix)
        distance_matrix = distance.cdist(all_player_coords, all_player_coords)
        np.fill_diagonal(distance_matrix, np.inf)

        # リスク行列 (Risk Matrix) 【新規】
        risk_matrix = calculate_pairwise_risk(all_player_coords, all_player_vels)

        opponent_mask = is_offense[:, np.newaxis] != is_offense[np.newaxis, :]
        teammate_mask = is_offense[:, np.newaxis] == is_offense[np.newaxis, :]

        # Mask適用
        opponent_distances = np.where(opponent_mask, distance_matrix, np.inf)
        teammate_distances = np.where(teammate_mask, distance_matrix, np.inf)

        opponent_risks = np.where(opponent_mask, risk_matrix, 0.0)  # 敵以外はリスク0

        # --- 距離ベースの特徴量 ---
        dist_to_closest_opponent = np.min(opponent_distances, axis=1)
        closest_opponent_idx = np.argmin(opponent_distances, axis=1)

        sorted_opp_dists = np.sort(opponent_distances, axis=1)
        dist_to_2nd_closest_opponent = (
            sorted_opp_dists[:, 1] if n_players > 1 else np.full(n_players, np.inf)
        )

        vel_closest_opponent = all_player_vels[closest_opponent_idx]
        rel_vel_closest_opponent = all_player_vels - vel_closest_opponent
        closest_opponent_cross = np.sum(all_player_vels * vel_closest_opponent, axis=1)
        opponents_within_3_yards = np.sum(opponent_distances < 3, axis=1)
        opponents_within_5_yards = np.sum(opponent_distances < 5, axis=1)

        # --- リスクベースの特徴量 【新規】 ---
        # 最大リスクの敵のインデックスと値
        max_risk_opponent_val = np.max(opponent_risks, axis=1)
        max_risk_opponent_idx = np.argmax(opponent_risks, axis=1)

        # リスクの総和
        sum_risk_opponents = np.sum(opponent_risks, axis=1)

        # 最大リスクの敵までの距離 (距離的には遠いが危険な敵を捕捉)
        # np.choose や advanced indexing を使用
        dist_to_max_risk_opponent = distance_matrix[
            np.arange(n_players), max_risk_opponent_idx
        ]
        # リスクが0(敵がいない、または全員遠すぎる)の場合は距離も NaN または INF にすべきだが、
        # argmaxは0を返すので、自己参照距離(inf)になる可能性がある。
        # リスクが極端に低い場合は NaN にマスクする処理を入れる
        has_risk = max_risk_opponent_val > 1e-9
        dist_to_max_risk_opponent = np.where(
            has_risk, dist_to_max_risk_opponent, np.nan
        )

        # --- 味方関連 ---
        dist_to_closest_teammate = np.min(teammate_distances, axis=1)
        closest_teammate_idx = np.argmin(teammate_distances, axis=1)
        vel_closest_teammate = all_player_vels[closest_teammate_idx]
        rel_vel_closest_teammate = all_player_vels - vel_closest_teammate
        closest_teammate_cross = np.sum(all_player_vels * vel_closest_teammate, axis=1)
        teammates_within_5_yards = np.sum(teammate_distances < 5, axis=1)

        # --- DFへの追加 ---
        has_opponent = ~np.isinf(dist_to_closest_opponent)
        s_has_opponent = pl.Series(has_opponent)
        has_teammate = ~np.isinf(dist_to_closest_teammate)
        s_has_teammate = pl.Series(has_teammate)

        frame_features_df = frame_features_df.with_columns(
            # 敵関連 (距離)
            pl.when(s_has_opponent)
            .then(dist_to_closest_opponent)
            .otherwise(np.nan)
            .alias("dist_to_closest_opponent"),
            pl.when(s_has_opponent & (n_players > 2))
            .then(dist_to_2nd_closest_opponent)
            .otherwise(np.nan)
            .alias("dist_to_2nd_closest_opponent"),
            pl.when(s_has_opponent)
            .then(vel_closest_opponent[:, 0])
            .otherwise(np.nan)
            .alias("vel_x_closest_opponent"),
            pl.when(s_has_opponent)
            .then(vel_closest_opponent[:, 1])
            .otherwise(np.nan)
            .alias("vel_y_closest_opponent"),
            pl.when(s_has_opponent)
            .then(rel_vel_closest_opponent[:, 0])
            .otherwise(np.nan)
            .alias("rel_vel_x_closest_opponent"),
            pl.when(s_has_opponent)
            .then(rel_vel_closest_opponent[:, 1])
            .otherwise(np.nan)
            .alias("rel_vel_y_closest_opponent"),
            pl.when(s_has_opponent)
            .then(closest_opponent_cross)
            .otherwise(np.nan)
            .alias("closest_opponent_cross"),
            pl.when(s_has_opponent)
            .then(opponents_within_3_yards)
            .otherwise(0)
            .cast(pl.Float64)
            .alias("opponents_within_3_yards"),
            pl.when(s_has_opponent)
            .then(opponents_within_5_yards)
            .otherwise(0)
            .cast(pl.Float64)
            .alias("opponents_within_5_yards"),
            # 敵関連 (リスク) 【新規】
            pl.when(s_has_opponent)
            .then(max_risk_opponent_val)
            .otherwise(0.0)
            .alias("max_risk_opponent"),
            pl.when(s_has_opponent)
            .then(dist_to_max_risk_opponent)
            .otherwise(np.nan)
            .alias("dist_to_max_risk_opponent"),
            pl.when(s_has_opponent)
            .then(sum_risk_opponents)
            .otherwise(0.0)
            .alias("sum_risk_opponents"),
            # 味方関連
            pl.when(s_has_teammate)
            .then(dist_to_closest_teammate)
            .otherwise(np.nan)
            .alias("dist_to_closest_teammate"),
            pl.when(s_has_teammate)
            .then(vel_closest_teammate[:, 0])
            .otherwise(np.nan)
            .alias("vel_x_closest_teammate"),
            pl.when(s_has_teammate)
            .then(vel_closest_teammate[:, 1])
            .otherwise(np.nan)
            .alias("vel_y_closest_teammate"),
            pl.when(s_has_teammate)
            .then(rel_vel_closest_teammate[:, 0])
            .otherwise(np.nan)
            .alias("rel_vel_x_closest_teammate"),
            pl.when(s_has_teammate)
            .then(rel_vel_closest_teammate[:, 1])
            .otherwise(np.nan)
            .alias("rel_vel_y_closest_teammate"),
            pl.when(s_has_teammate)
            .then(closest_teammate_cross)
            .otherwise(np.nan)
            .alias("closest_teammate_cross"),
            pl.when(s_has_teammate)
            .then(teammates_within_5_yards)
            .otherwise(0)
            .cast(pl.Float64)
            .alias("teammates_within_5_yards"),
        )

        processed_play_dfs.append(frame_features_df)
        del frame_df, frame_features_df

    if not processed_play_dfs:
        return df

    new_features_df = pl.concat(processed_play_dfs)
    # del processed_play_dfs
    # gc.collect()

    # 欠損値処理: 新規追加したカラムも含めて処理
    new_features_df = new_features_df.with_columns(
        pl.col(["max_risk_opponent", "sum_risk_opponents"]).fill_null(0.0),
        pl.col("dist_to_max_risk_opponent").fill_null(999.0),
    )

    # 既存のFill Nullロジック (省略せず必要に応じて既存コードと統合)
    fill_large = 999.0
    fill_zero = 0.0
    # --- 6. 欠損値処理と型変換 ---
    if not new_features_df.is_empty():
        fill_large = 999.0
        fill_zero = 0.0

        # Polars の fill_null は列ごとに指定
        new_features_df = new_features_df.with_columns(
            pl.col(
                [
                    "dist_to_closest_opponent_to_ball",
                    "dist_to_closest_teammate_to_ball",
                    "dist_to_closest_opponent",
                    "dist_to_2nd_closest_opponent",
                    "dist_to_closest_teammate",
                    "dist_to_opponent_centroid",
                    "dist_to_teammate_centroid",
                ]
            ).fill_null(fill_large),
            pl.col(
                [
                    "rel_vel_x_closest_opponent",
                    "rel_vel_y_closest_opponent",
                    "opponents_within_3_yards",
                    "opponents_within_5_yards",
                    "teammates_within_5_yards",
                    "opponent_team_std_x",
                    "opponent_team_std_y",
                    "teammate_team_std_x",
                    "teammate_team_std_y",
                    "vel_x_closest_opponent",
                    "vel_y_closest_opponent",
                    "vel_x_closest_teammate",
                    "vel_y_closest_teammate",
                    "rel_vel_x_closest_teammate",
                    "rel_vel_y_closest_teammate",
                ]
            ).fill_null(fill_zero),
            pl.col("rank_dist_to_ball").fill_null(19),
            pl.col(["closest_opponent_cross", "closest_teammate_cross"]).fill_null(-1),
        )

    df = df.join(
        new_features_df, on=["game_id", "play_id", "frame_id", "nfl_id"], how="left"
    )

    # del new_features_df
    # gc.collect()

    return df


def more_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["game_id", "play_id", "nfl_id", "frame_id"])

    group_cols = ["game_id", "play_id", "nfl_id"]

    # --- Deltas ---
    delta_exprs = []
    for col in ["dist_to_closest_opponent", "dist_to_closest_teammate"]:
        if col in df.columns:
            delta_exprs.append(
                pl.col(col).diff().over(group_cols).fill_null(0.0).alias(f"{col}_delta")
            )
    if delta_exprs:
        df = df.with_columns(delta_exprs)

    # --- Alignment ---
    required_columns = {
        "ball_direction_x",
        "ball_direction_y",
        "velocity_x",
        "velocity_y",
    }
    if required_columns.issubset(df.columns):
        df = df.with_columns(
            (
                pl.col("velocity_x") * pl.col("ball_direction_x")
                + pl.col("velocity_y") * pl.col("ball_direction_y")
            ).alias("velocity_alignment"),
            (
                pl.col("velocity_x") * (-pl.col("ball_direction_y"))
                + pl.col("velocity_y") * pl.col("ball_direction_x")
            ).alias("velocity_perpindicular"),
        )

        if {"velocity_x_delta", "velocity_y_delta"}.issubset(df.columns):
            df = df.with_columns(
                (
                    pl.col("velocity_x_delta") * pl.col("ball_direction_x")
                    + pl.col("velocity_y_delta") * pl.col("ball_direction_y")
                ).alias("acceleration_alignment"),
                (
                    pl.col("velocity_x_delta") * (-pl.col("ball_direction_y"))
                    + pl.col("velocity_y_delta") * pl.col("ball_direction_x")
                ).alias("acceleration_perpindicular"),
            )

    # --- Passer Features ---
    passer_positions = (
        df.filter(pl.col("player_role") == "Passer")
        .select(["game_id", "play_id", "frame_id", "x", "y"])
        .rename({"x": "passer_x", "y": "passer_y"})
    )

    # デバッグロジック (Polars版)
    key_cols = ["game_id", "play_id", "frame_id"]

    # Polarsの構文で重複をフィルタリング
    duplicates = passer_positions.filter(pl.count().over(key_cols) > 1)

    if not duplicates.is_empty():
        print(
            f"警告: passer_positions に {len(duplicates)} 件の重複キーが見つかりました。"
        )
        print("重複例:")
        print(duplicates.sort(key_cols).head())
    else:
        print("passer_positions のキーは一意です。")

    # 重複の可能性があるため、マージ前に drop_duplicates を実行（OOM対策）
    passer_positions = passer_positions.unique(subset=key_cols, keep="first")

    df = df.join(passer_positions, on=["game_id", "play_id", "frame_id"], how="left")

    # Polarsの式で残りの特徴量を計算
    dx = pl.col("x") - pl.col("passer_x")
    dy = pl.col("y") - pl.col("passer_y")
    dist = (dx.pow(2) + dy.pow(2)).sqrt() + 1e-6
    ux = dx / dist
    uy = dy / dist
    vx = pl.col("velocity_x")
    vy = pl.col("velocity_y")
    align = vx * ux + vy * uy
    perp = vx * (-uy) + vy * ux

    dir_rad = pl.col("dir").fill_null(0.0) * (np.pi / 180)
    to_passer_angle = pl.arctan2(-dy, -dx)

    # 角度の差分を -pi から +pi の範囲に正規化
    angle_diff = to_passer_angle - dir_rad
    bearing_rad = pl.arctan2(angle_diff.sin(), angle_diff.cos())
    bearing_deg = bearing_rad * (180 / np.pi)

    df = df.with_columns(
        dist.alias("passer_distance"),
        align.alias("vel_to_passer_alignment"),
        perp.alias("vel_to_passer_perp"),
        bearing_deg.alias("bearing_to_passer_signed"),
        bearing_rad.sin().alias("bearing_to_passer_sin"),
        bearing_rad.cos().alias("bearing_to_passer_cos"),
    )

    passer_end = (
        passer_positions.sort(["game_id", "play_id", "frame_id"])
        .group_by(["game_id", "play_id"])
        .tail(1)
        .rename({"passer_x": "passer_x_end", "passer_y": "passer_y_end"})
        .drop("frame_id")
    )

    df = df.join(passer_end, on=["game_id", "play_id"], how="left")

    # del passer_positions, passer_end
    # gc.collect()

    # パス関連の特徴量
    dx_pass = pl.col("ball_land_x") - pl.col("passer_x_end")
    dy_pass = pl.col("ball_land_y") - pl.col("passer_y_end")
    pass_distance = (dx_pass.pow(2) + dy_pass.pow(2)).sqrt()

    time_seconds = (pl.col("num_frames_output") / 10.0).fill_null(0.0)
    # 0除算を避ける
    time_seconds_clipped = (
        pl.when(time_seconds < 1e-6).then(1e-6).otherwise(time_seconds)
    )

    pass_speed = pass_distance / time_seconds_clipped

    norm_pass = pass_distance + 1e-6
    ux_pass = dx_pass / norm_pass
    uy_pass = dy_pass / norm_pass

    speed_norm = (vx.pow(2) + vy.pow(2)).sqrt() + 1e-6
    ux_player = vx / speed_norm
    uy_player = vy / speed_norm

    cos_sim = ux_player * ux_pass + uy_player * uy_pass

    df = df.with_columns(
        dx_pass.alias("pass_distance_x"),
        dy_pass.alias("pass_distance_y"),
        pass_distance.alias("pass_distance"),
        pass_speed.alias("pass_speed"),
        (dx_pass / time_seconds_clipped).alias("pass_speed_x"),
        (dy_pass / time_seconds_clipped).alias("pass_speed_y"),
        cos_sim.alias("cos_sim_to_ball_dir"),
    )

    return df


def Age(df: pl.DataFrame) -> pl.DataFrame:
    # Polarsの型変換と日付操作
    play_date = (
        pl.col("game_id")
        .cast(pl.String)
        .str.slice(0, 8)
        .str.to_datetime(format="%Y%m%d")
    )
    # player_birth_date が "YYYY-MM-DD" 形式と仮定
    player_birth_date = pl.col("player_birth_date").str.to_datetime()

    df = df.with_columns(
        ((play_date - player_birth_date).dt.total_days() / 365.25).alias("age")
    )

    # "age_bucket" のロジック (pl.cut)
    # df = df.with_columns(
    #     pl.cut(
    #         pl.col("age"),
    #         breaks=[0, 23, 26, 30, 100],
    #         labels=["rookie", "young", "prime", "veteran"],
    #         include_breaks=True,
    #     ).alias("age_bucket")
    # )

    return df


def geometric_endpoint(df: pl.DataFrame, logger) -> pl.DataFrame:
    """
    Calculates the geometric endpoint (Polars version, with logging)

    1. Calculates the "defender-receiver relative offset" at the final frame of the play.
    2. Merges that offset onto all frames.
    3. Calculates the endpoint for all frames:
       - Default: current_pos + velocity * time_remaining
       - Rule 1 (Targeted Receiver): ball_land_location
       - Rule 2 (Defensive Coverage): ball_land_location + offset from (1)
    """

    # logger.info("Step 1: Starting calculation of mirroring features (final frame)...")

    # --- Step 1: Calculate mirroring features at the last frame of each play ---

    features = []
    group_keys = ["game_id", "play_id"]

    # Check for required columns beforehand
    required_cols_last = {
        "game_id",
        "play_id",
        "frame_id",
        "nfl_id",
        "x",
        "y",
        "player_side",
        "player_role",
    }

    if not required_cols_last.issubset(df.columns):
        logger.warning(
            f"Warning (Step 1): Missing required columns for final frame analysis."
        )
        logger.warning(f"Missing columns: {required_cols_last - set(df.columns)}")

    n_groups = df.n_unique(subset=group_keys)
    play_groups = df.group_by(group_keys)

    for (game_id, play_id), play_df in tqdm(
        play_groups, total=n_groups, desc="Processing plays (mirroring)", disable=True
    ):

        # Polars: .sort().group_by().tail(1) to get the last frame for each player
        last = play_df.sort("frame_id").group_by("nfl_id").tail(1)

        if len(last) < 2:
            continue

        # Polars -> Numpy (for faster computation)
        positions = last.select(["x", "y"]).to_numpy()
        sides = last.get_column("player_side").to_numpy()
        roles = last.get_column("player_role").to_numpy()
        nfl_ids = last.get_column("nfl_id").to_numpy()

        # Mask for receivers (Targeted or Other Route Runner)
        receiver_mask = np.isin(roles, ["Targeted Receiver", "Other Route Runner"])

        for i, (nid, side, role) in enumerate(zip(nfl_ids, sides, roles)):

            feat = {
                "game_id": game_id,
                "play_id": play_id,
                "nfl_id": nid,
                "mirror_offset_x": np.nan,  # Default
                "mirror_offset_y": np.nan,  # Default
                "mirror_wr_dist": 50.0,  # Default
            }

            # If I am 'Defensive Coverage' and there is at least one receiver in the play
            if role == "Defensive Coverage" and receiver_mask.any():
                rec_positions = positions[receiver_mask]

                # Calculate distance to all receivers
                rec_distances = np.sqrt(
                    ((positions[i] - rec_positions) ** 2).sum(axis=1)
                )

                if len(rec_distances) > 0:
                    closest_rec_idx = rec_distances.argmin()
                    closest_rec_pos = rec_positions[closest_rec_idx]

                    feat["mirror_wr_dist"] = rec_distances[closest_rec_idx]
                    feat["mirror_offset_x"] = positions[i][0] - closest_rec_pos[0]
                    feat["mirror_offset_y"] = positions[i][1] - closest_rec_pos[1]

            features.append(feat)

    # logger.info("Step 1 complete. Step 2: Merging mirroring features...")

    # --- Step 2: Convert feature list to Polars DataFrame & merge ---
    if not features:
        logger.warning(
            "No mirroring features were calculated. Rule 2 will not be applied."
        )
        # Create columns with nan/defaults so Rule 2 check doesn't fail
        df = df.with_columns(
            pl.lit(np.nan, dtype=pl.Float64).alias("mirror_offset_x"),
            pl.lit(np.nan, dtype=pl.Float64).alias("mirror_offset_y"),
            pl.lit(50.0, dtype=pl.Float64).alias("mirror_wr_dist"),
        )
    else:
        mirror_df = pl.from_dicts(features)

        # Join on (game_id, play_id, nfl_id)
        # This assigns the "final frame" mirror info to ALL frames for that player
        df = df.join(mirror_df, on=["game_id", "play_id", "nfl_id"], how="left")

        # Fill defaults for any players not in the final frame
        df = df.with_columns(
            pl.col("mirror_wr_dist").fill_null(50.0)
            # mirror_offset can remain nan
        )

    # logger.info("Step 2 complete. Step 3: Calculating endpoints...")

    # --- Step 3: Calculate time remaining in play ---
    if "num_frames_output" in df.columns:
        t_total_expr = (pl.col("num_frames_output") / 10.0).fill_null(
            3.0
        )  # Default 3.0s if null
    else:
        logger.warning(
            "Warning: 'num_frames_output' not found. Using fixed time_to_endpoint = 3.0."
        )
        t_total_expr = pl.lit(3.0)

    df = df.with_columns(t_total_expr.alias("time_to_endpoint"))

    # --- Step 4: Initialize endpoints with Default Rule (Momentum) ---
    required_cols_momentum = {"x", "velocity_x", "y", "velocity_y", "time_to_endpoint"}
    if not required_cols_momentum.issubset(df.columns):
        logger.warning(
            f"Warning (Step 4): Missing required columns for Momentum calculation."
        )
        logger.warning(f"Missing columns: {required_cols_momentum - set(df.columns)}")
        # Fill missing columns with 0.0 to avoid errors
        missing_cols = required_cols_momentum - set(df.columns)
        df = df.with_columns([pl.lit(0.0).alias(c) for c in missing_cols])

    df = df.with_columns(
        (pl.col("x") + pl.col("velocity_x") * pl.col("time_to_endpoint")).alias(
            "geo_endpoint_x"
        ),
        (pl.col("y") + pl.col("velocity_y") * pl.col("time_to_endpoint")).alias(
            "geo_endpoint_y"
        ),
    )

    # --- Step 5: Apply Rule 1 (Targeted Receiver) ---
    required_cols_rule1 = {"player_role", "ball_land_x", "ball_land_y"}
    if required_cols_rule1.issubset(df.columns):
        receiver_mask = pl.col("player_role") == "Targeted Receiver"

        # Update using pl.when().then().otherwise()
        df = df.with_columns(
            pl.when(receiver_mask)
            .then(pl.col("ball_land_x"))
            .otherwise(pl.col("geo_endpoint_x"))
            .alias("geo_endpoint_x"),
            pl.when(receiver_mask)
            .then(pl.col("ball_land_y"))
            .otherwise(pl.col("geo_endpoint_y"))
            .alias("geo_endpoint_y"),
        )
    else:
        logger.warning(
            "Warning (Step 5): Missing required columns for Rule 1 (Targeted Receiver). Skipping."
        )

    # --- Step 6: Apply Rule 2 (Defensive Coverage) ---
    required_cols_rule2 = {
        "player_role",
        "mirror_offset_x",
        "mirror_wr_dist",
        "ball_land_x",
        "ball_land_y",
    }

    if required_cols_rule2.issubset(df.columns):
        defender_mask = pl.col("player_role") == "Defensive Coverage"

        # 'mirror_offset_x' was calculated (is not null) AND
        # 'mirror_wr_dist' is < 15 yards
        has_mirror = pl.col("mirror_offset_x").is_not_null() & (
            pl.col("mirror_wr_dist") < 15
        )  # fill_null(50.0) was done in Step 2
        coverage_mask = defender_mask & has_mirror

        df = df.with_columns(
            pl.when(coverage_mask)
            .then(pl.col("ball_land_x") + pl.col("mirror_offset_x").fill_null(0))
            .otherwise(pl.col("geo_endpoint_x"))
            .alias("geo_endpoint_x"),
            pl.when(coverage_mask)
            .then(pl.col("ball_land_y") + pl.col("mirror_offset_y").fill_null(0))
            .otherwise(pl.col("geo_endpoint_y"))
            .alias("geo_endpoint_y"),
        )
    else:
        logger.warning(
            "Warning (Step 6): Missing required columns for Rule 2 (Defensive Coverage). Skipping."
        )

    # --- Step 7: Clip to field boundaries ---
    df = df.with_columns(
        pl.col("geo_endpoint_x").clip(FIELD_X_MIN, FIELD_X_MAX),
        pl.col("geo_endpoint_y").clip(FIELD_Y_MIN, FIELD_Y_MAX),
    )

    # logger.info("Step 3 complete. Geometric endpoint calculation finished.")
    return df

# Cell 3
def unify_left_direction(df_in: pl.DataFrame) -> pl.DataFrame:
    """
    Polars版: 'right' のプレーをミラーリングし、'left' 向きに座標変換する。
    df_in のみを受け取り、変換して返す。
    """
    if "play_direction" not in df_in.columns:
        return df_in

    # --- df_in の変換 ---

    # 'right' プレイを示すブール式のマスク
    right_in_mask = pl.col("play_direction") == "right"

    # df_in に適用する変換の式（Expression）をリストにまとめる
    in_exprs = []

    if "x" in df_in.columns:
        in_exprs.append(
            pl.when(right_in_mask)
            .then(FIELD_LENGTH - pl.col("x"))
            .otherwise(pl.col("x"))
            .alias("x")
        )
    if "y" in df_in.columns:
        in_exprs.append(
            pl.when(right_in_mask)
            .then(FIELD_WIDTH - pl.col("y"))
            .otherwise(pl.col("y"))
            .alias("y")
        )

    for col in ("dir", "o"):
        if col in df_in.columns:
            in_exprs.append(
                pl.when(right_in_mask)
                .then((pl.col(col) + 180.0) % 360.0)
                .otherwise(pl.col(col))
                .alias(col)
            )

    if "ball_land_x" in df_in.columns:
        in_exprs.append(
            pl.when(right_in_mask)
            .then(FIELD_LENGTH - pl.col("ball_land_x"))
            .otherwise(pl.col("ball_land_x"))
            .alias("ball_land_x")
        )
    if "ball_land_y" in df_in.columns:
        in_exprs.append(
            pl.when(right_in_mask)
            .then(FIELD_WIDTH - pl.col("ball_land_y"))
            .otherwise(pl.col("ball_land_y"))
            .alias("ball_land_y")
        )

    # .with_columns() を使ってすべての変換を一括で適用
    df_in = df_in.with_columns(in_exprs)

    return df_in


def make_passer_center(df_in: pl.DataFrame) -> pl.DataFrame:
    """
    パサーの最終位置、またはスクリメージラインを基準に座標を中央揃えする。
    df_in のみを受け取り、変換して返す。
    """
    # 1. 参照DFの作成
    passer_end = (
        df_in.filter(pl.col("player_role") == "Passer")
        .sort(["game_id", "play_id", "frame_id"])
        .group_by(["game_id", "play_id"])
        .tail(1)
        .select(["game_id", "play_id", "x", "y"])
        .rename({"x": "passer_x_ref", "y": "passer_y_ref"})
    )

    scrimmage_ref = (
        df_in.group_by(["game_id", "play_id"])
        .first()
        .select(["game_id", "play_id", "absolute_yardline_number"])
        .with_columns(pl.lit(FIELD_WIDTH / 2.0).alias("scrimmage_y_ref"))
        .rename({"absolute_yardline_number": "scrimmage_x_ref"})
    )

    # df_in に参照座標をマージ
    df_in = df_in.join(scrimmage_ref, on=["game_id", "play_id"], how="left")
    df_in = df_in.join(passer_end, on=["game_id", "play_id"], how="left")

    # 参照座標の決定 (パサー優先、いなければスクリメージ)
    ref_x = (
        pl.when(pl.col("passer_x_ref").is_not_null())
        .then(pl.col("passer_x_ref"))
        .otherwise(pl.col("scrimmage_x_ref"))
    )
    ref_y = (
        pl.when(pl.col("passer_y_ref").is_not_null())
        .then(pl.col("passer_y_ref"))
        .otherwise(pl.col("scrimmage_y_ref"))
    )

    # df_in の座標を変換
    in_exprs = []
    if "x" in df_in.columns:
        in_exprs.append((pl.col("x") - ref_x).alias("x"))
    if "y" in df_in.columns:
        in_exprs.append((pl.col("y") - ref_y).alias("y"))

    # ball_land_* は存在する場合のみ変換
    if "ball_land_x" in df_in.columns:
        in_exprs.append((pl.col("ball_land_x") - ref_x).alias("ball_land_x"))
    if "ball_land_y" in df_in.columns:
        in_exprs.append((pl.col("ball_land_y") - ref_y).alias("ball_land_y"))

    df_in = df_in.with_columns(in_exprs)

    # 参照用に使った列を削除 (必要に応じて)
    # df_in = df_in.drop(["passer_x_ref", "passer_y_ref", "scrimmage_x_ref", "scrimmage_y_ref"])

    return df_in


def get_inversion_references(df_in_raw: pl.DataFrame) -> pl.DataFrame:
    """
    予測結果の逆変換に必要な参照データ（参照座標、プレイ方向）を作成する。

    Args:
        df_in_raw (pl.DataFrame):
            予測に使用する *未処理* の入力データ。
            (unify_left_direction, make_passer_center を適用する前のもの)

    Returns:
        pl.DataFrame:
            [game_id, play_id, ref_x, ref_y, play_direction] を
            含むDataFrame。
    """

    # --- 1. passer_center の参照座標 (ref_x, ref_y) を計算 ---
    # (make_passer_center と同じロジック)

    passer_end = (
        df_in_raw.filter(pl.col("player_role") == "Passer")
        .sort(["game_id", "play_id", "frame_id"])
        .group_by(["game_id", "play_id"])
        .tail(1)
        .select(["game_id", "play_id", "x", "y"])
        .rename({"x": "passer_x_ref", "y": "passer_y_ref"})
    )

    scrimmage_ref = (
        df_in_raw.group_by(["game_id", "play_id"])
        .first()
        .select(["game_id", "play_id", "absolute_yardline_number"])
        .with_columns(pl.lit(FIELD_WIDTH / 2.0).alias("scrimmage_y_ref"))
        .rename({"absolute_yardline_number": "scrimmage_x_ref"})
    )

    # 参照座標をマージ
    df_refs = scrimmage_ref.join(passer_end, on=["game_id", "play_id"], how="left")

    # 参照座標の決定 (パサー優先、いなければスクリメージ)
    ref_x = (
        pl.when(pl.col("passer_x_ref").is_not_null())
        .then(pl.col("passer_x_ref"))
        .otherwise(pl.col("scrimmage_x_ref"))
        .alias("ref_x")  # 最終的な参照座標
    )
    ref_y = (
        pl.when(pl.col("passer_y_ref").is_not_null())
        .then(pl.col("passer_y_ref"))
        .otherwise(pl.col("scrimmage_y_ref"))
        .alias("ref_y")  # 最終的な参照座標
    )

    df_refs = df_refs.with_columns([ref_x, ref_y])

    # --- 2. left_direction の参照 (play_direction) を取得 ---

    play_direction_ref = (
        df_in_raw.group_by(["game_id", "play_id"])
        .first()
        .select(["game_id", "play_id", "play_direction"])
    )

    # --- 3. 参照データをマージ ---

    df_refs = df_refs.join(play_direction_ref, on=["game_id", "play_id"], how="left")

    # 必要な列だけを選択
    df_refs = df_refs.select(["game_id", "play_id", "ref_x", "ref_y", "play_direction"])

    return df_refs


def invert_predictions(df_pred: pl.DataFrame, df_refs: pl.DataFrame) -> pl.DataFrame:
    """
    モデルの予測座標を、元のフィールド座標系に逆変換する。

    Args:
        df_pred (pl.DataFrame):
            モデルの予測結果。
            [game_id, play_id, (予測されたx), (予測されたy)] を含む必要がある。
        df_refs (pl.DataFrame):
            get_inversion_references() で作成した参照DataFrame。

    Returns:
        pl.DataFrame: 座標が元のスケールに変換された予測DataFrame。
    """

    # 予測された列（'x', 'y'）を動的に見つける
    # (game_id, play_id 以外の数値列と仮定)
    # もし列名が固定なら ['x', 'y'] などと指定してください
    coord_cols = [
        col
        for col in df_pred.columns
        if col not in ["game_id", "play_id"]
        and df_pred[col].dtype in [pl.Float32, pl.Float64]
    ]

    if not coord_cols:
        print("警告: 逆変換する座標カラムが見つかりません。")
        return df_pred

    # 1. 参照データをマージ
    df_pred_inv = df_pred.join(df_refs, on=["game_id", "play_id"], how="left")

    # --- 2. ステップ1: invert_passer_center (加算) ---
    center_exprs = []

    # 予測された 'x' 座標 (例: 'x', 'ball_land_x' など)
    if "x" in coord_cols:
        center_exprs.append((pl.col("x") + pl.col("ref_x")).alias("x"))

    # 予測された 'y' 座標
    if "y" in coord_cols:
        center_exprs.append((pl.col("y") + pl.col("ref_y")).alias("y"))

    df_pred_inv = df_pred_inv.with_columns(center_exprs)

    # --- 3. ステップ2: invert_left_direction (再ミラーリング) ---
    right_mask = pl.col("play_direction") == "right"

    mirror_exprs = []

    if "x" in coord_cols:
        mirror_exprs.append(
            pl.when(right_mask)
            .then(FIELD_LENGTH - pl.col("x"))  # 変換後の 'x' を使う
            .otherwise(pl.col("x"))
            .alias("x")
        )
    # if "ball_land_x" in coord_cols:
    #     mirror_exprs.append(
    #         pl.when(right_mask)
    #         .then(FIELD_LENGTH - pl.col("ball_land_x"))
    #         .otherwise(pl.col("ball_land_x"))
    #         .alias("ball_land_x")
    #     )

    if "y" in coord_cols:
        mirror_exprs.append(
            pl.when(right_mask)
            .then(FIELD_WIDTH - pl.col("y"))
            .otherwise(pl.col("y"))
            .alias("y")
        )
    # if "ball_land_y" in coord_cols:
    #     mirror_exprs.append(
    #         pl.when(right_mask)
    #         .then(FIELD_WIDTH - pl.col("ball_land_y"))
    #         .otherwise(pl.col("ball_land_y"))
    #         .alias("ball_land_y")
    #     )

    df_pred_inv = df_pred_inv.with_columns(mirror_exprs)

    # 元の予測列 + ID 列のみを返す
    final_cols = df_pred.columns
    return df_pred_inv.select(final_cols)

# Cell 4
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from typing import Optional, Tuple
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class ModernTCNBlock(nn.Module):
    """
    Dilated Conv -> LayerNorm -> PReLU -> Dropout + Residual

    注意: このTCNは [Batch, Channels, Length] のうち、
    Length = embed_dim (L) として処理する
    Channels = T (seq_len) または H (horizon) として処理する
    (STモデルの元々の設計に従う)
    """

    def __init__(
        self, in_channels, out_channels, kernel_size, dilation, dropout, embed_dim
    ):
        super().__init__()

        # dilation に応じて padding を 'same' に設定
        padding = (kernel_size - 1) // 2 * dilation

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )

        # LayerNorm は Length (embed_dim) 次元に適用
        self.norm = nn.LayerNorm(embed_dim)

        self.activation = nn.PReLU()
        self.dropout = nn.Dropout(dropout)

        # 入力と出力のチャネル数 (T -> H) が異なる場合、
        # 1x1 Convで残差接続の次元を合わせる
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.shortcut = None

    def forward(self, x):
        # x: [B, C_in, L] (L = embed_dim)

        # 残差接続
        residual = x
        if self.shortcut:
            residual = self.shortcut(x)

        out = self.conv(x)  # [B, C_out, L]
        out = self.norm(out)  # [B, C_out, L] (L次元を正規化)
        out = self.activation(out)
        out = self.dropout(out)

        # 残差接続
        return out + residual


class GatedConvBlock(nn.Module):
    """
    Conv1d版のSwiGLUのような構造。
    入力 -> Conv(Gate) -> Sigmoid \
                                   * -> Output
    入力 -> Conv(Feat) -----------/
    """

    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2

        # ゲート用と特徴量用の2倍の出力チャネルを持つConv
        self.conv = nn.Conv1d(
            in_channels, out_channels * 2, kernel_size, padding=padding
        )
        self.norm = nn.GroupNorm(1, out_channels * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        gate, feat = x.chunk(2, dim=1)  # チャネル方向で分割

        return self.dropout(feat * torch.sigmoid(gate))
class InverseDistanceBias(nn.Module):
    """
    Calculates a learnable additive bias based on the inverse of pairwise distances.
    ... (docstring) ...
    """

    def __init__(self, initial_scale: float = 1.0, epsilon: float = 1e-6):
        super().__init__()
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))
        self.register_buffer("epsilon", torch.tensor(epsilon))

    def forward(self, xy_coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xy_coords (torch.Tensor): Shape [B, N, 2]
        Returns:
            torch.Tensor: Shape [B, N, N]
        """
        dist_matrix = torch.cdist(xy_coords, xy_coords, p=2.0)

        # 1. ゼロとみなす（epsilon 未満）箇所を特定
        is_zero = dist_matrix < self.epsilon

        # 2. ゼロ除算を防ぐため、is_zero=True の箇所を一時的に 1.0 に置き換える
        safe_dist_matrix = torch.where(
            is_zero,
            torch.tensor(1.0, device=dist_matrix.device, dtype=dist_matrix.dtype),
            dist_matrix,
        )

        # 3. inf が発生しない safe_dist_matrix で逆数を計算
        inverse_dist = 1.0 / safe_dist_matrix

        # 4. is_zero=True の箇所は 0.0 を、
        #    False の箇所は計算結果(inverse_dist)を使用
        final_inverse_dist = torch.where(
            is_zero,
            torch.tensor(0.0, device=dist_matrix.device, dtype=dist_matrix.dtype),
            inverse_dist,
        )

        bias = self.bias_scale * final_inverse_dist
        return bias


class VisionBias(nn.Module):
    def __init__(
        self,
        initial_scale: float = 1.0,
        max_distance: float = 10.0,
        fov_degrees: float = 60.0,
    ):
        super().__init__()
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))
        self.register_buffer("max_distance_sq", torch.tensor(max_distance**2))
        self.register_buffer("fov", torch.tensor(fov_degrees))

    def forward(self, xy_coords: torch.Tensor, os: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xy_coords (torch.Tensor): Shape [B, N, 2]
            os (torch.Tensor): Shape [B, N]
        Returns:
            torch.Tensor: Shape [B, N, N]
        """

        B, N, _ = xy_coords.shape
        device = xy_coords.device

        rel_vectors = xy_coords.unsqueeze(1) - xy_coords.unsqueeze(
            2
        )  # [B N N 2] i行j列は　(x_j - x_i, y_j - y_i)
        dist_sq_matrix = torch.sum(rel_vectors**2, dim=-1)

        dist_mask = dist_sq_matrix <= self.max_distance_sq

        rel_y = rel_vectors[..., 1]
        rel_x = rel_vectors[..., 0]

        radians = torch.atan2(rel_x, rel_y)

        degrees = torch.rad2deg(radians)  # iからみたjのdegree [B N N]

        degrees_normalized = degrees % 360.0

        agent_orientations = os.unsqueeze(2)  # [B N 1]

        angle_diff = degrees_normalized - agent_orientations

        wrapped_diff = (angle_diff + 180) % 360 - 180

        angle_mask = torch.abs(wrapped_diff) <= self.fov

        identity_mask = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(
            0
        )  # Shape: [1, N, N]

        mask = dist_mask & angle_mask & identity_mask

        bias_matrix = torch.zeros((B, N, N), device=device, dtype=self.bias_scale.dtype)
        bias_matrix[mask] = self.bias_scale

        return bias_matrix
class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.ffn = SwiGLU_FFN(
            in_dim=dim, hidden_dim=hidden_dim, out_dim=dim, dropout=dropout
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return x + self.ffn(self.norm(x))


class ResidualMLPHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_res_blocks, dropout=0.0):
        super().__init__()
        self.max_dropout = dropout

        self.input_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())

        self.residual_blocks = nn.Sequential(
            *[
                # 内部の固定Dropoutは 0.0 にして、物理挙動を邪魔しないようにする
                # (外側の Time-Dependent Dropout で正則化をかけるため)
                ResidualBlock(hidden_dim, hidden_dim * 2, dropout=0.0)
                for _ in range(n_res_blocks)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: [Batch, Agent, Horizon(H), Dim(D)]
        # 想定: 最後の2次元が H, D

        # --- Time-Dependent Dropout (Linear Gradient) ---
        if self.training and self.max_dropout > 0:
            H = x.shape[-2]  # Horizon次元のサイズを取得

            # 0.0 から max_dropout まで直線的に増加する確率を作成
            # shape: [H]
            dropout_probs = torch.linspace(
                0.0, self.max_dropout, steps=H, device=x.device
            )

            # ブロードキャスト用に形状を調整: [H, 1]
            # これにより [..., H, D] の入力に対して、D次元方向には同じ確率、
            # H次元方向には異なる確率が適用されます。
            dropout_probs = dropout_probs.view(-1, 1)

            # 保持確率 (Keep Probability)
            keep_prob = 1.0 - dropout_probs

            # マスク作成 (Bernoulli分布)
            # expand_as(x) で [Batch, Agent, H, D] 全体に拡張してサンプリング
            mask = torch.bernoulli(keep_prob.expand_as(x))

            # Inverted Dropout (スケーリングして期待値を維持)
            # keep_prob が 0 になりうる場合(dropout=1.0)のゼロ除算回避のため clamp 推奨ですが、
            # 通常 dropout < 1.0 なのでこのままでも動きます。
            x = x * mask / keep_prob

        # --- MLP Layers ---
        x = self.input_layer(x)
        x = self.residual_blocks(x)
        x = self.output_norm(x)
        x = self.output_layer(x)
        return x


class ResidualBlock_B(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return x + self.ffn(self.norm(x))


class ResidualMLPHead_B(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_res_blocks, dropout=0.0):
        super().__init__()
        self.max_dropout = dropout

        self.input_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())

        self.residual_blocks = nn.Sequential(
            *[
                # 内部の固定Dropoutは 0.0 にして、物理挙動を邪魔しないようにする
                # (外側の Time-Dependent Dropout で正則化をかけるため)
                ResidualBlock_B(hidden_dim, hidden_dim * 2, dropout=0.0)
                for _ in range(n_res_blocks)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: [Batch, Agent, Horizon(H), Dim(D)]
        # 想定: 最後の2次元が H, D

        # --- Time-Dependent Dropout (Linear Gradient) ---
        if self.training and self.max_dropout > 0:
            H = x.shape[-2]  # Horizon次元のサイズを取得

            # 0.0 から max_dropout まで直線的に増加する確率を作成
            # shape: [H]
            dropout_probs = torch.linspace(
                0.0, self.max_dropout, steps=H, device=x.device
            )

            # ブロードキャスト用に形状を調整: [H, 1]
            # これにより [..., H, D] の入力に対して、D次元方向には同じ確率、
            # H次元方向には異なる確率が適用されます。
            dropout_probs = dropout_probs.view(-1, 1)

            # 保持確率 (Keep Probability)
            keep_prob = 1.0 - dropout_probs

            # マスク作成 (Bernoulli分布)
            # expand_as(x) で [Batch, Agent, H, D] 全体に拡張してサンプリング
            mask = torch.bernoulli(keep_prob.expand_as(x))

            # Inverted Dropout (スケーリングして期待値を維持)
            # keep_prob が 0 になりうる場合(dropout=1.0)のゼロ除算回避のため clamp 推奨ですが、
            # 通常 dropout < 1.0 なのでこのままでも動きます。
            x = x * mask / keep_prob

        # --- MLP Layers ---
        x = self.input_layer(x)
        x = self.residual_blocks(x)
        x = self.output_norm(x)
        x = self.output_layer(x)
        return x


class LearnableDistanceBias(nn.Module):
    def __init__(
        self,
        initial_scale: float = 1.0,
        initial_power: float = 1.0,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))
        # 減衰率 alpha (正の値に保つため log_space で持つか、softplus を通す)
        self.log_power = nn.Parameter(torch.tensor(np.log(initial_power)))
        self.register_buffer("epsilon", torch.tensor(epsilon))

    def forward(self, xy_coords: torch.Tensor) -> torch.Tensor:
        """
        Bias = scale * (1 / (dist + epsilon)^power)
        """
        # [B, N, N]
        dist_matrix = torch.cdist(xy_coords, xy_coords, p=2.0)

        # Power を正の値に変換
        power = torch.exp(self.log_power)

        # ゼロ除算対策: max(dist, epsilon) ではなく (dist + epsilon) の方が微分が安定しやすい
        # 単純な逆数ではなく、べき乗計算を行う
        decay = torch.pow(dist_matrix + self.epsilon, -power)

        N = xy_coords.shape[1]
        eye_mask = torch.eye(N, device=xy_coords.device, dtype=torch.bool)
        decay = decay.masked_fill(eye_mask, 0.0)

        return self.bias_scale * decay


class LearnableVisionBias(nn.Module):
    def __init__(
        self,
        initial_scale: float = 1.0,
        initial_max_dist: float = 10.0,
        initial_fov_deg: float = 60.0,
        sharpness: float = 5.0,  # 距離カットオフの鋭さ (固定ハイパーパラメータ)
    ):
        super().__init__()
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))

        # 学習パラメータ
        self.max_dist = nn.Parameter(torch.tensor(initial_max_dist))
        # FOVそのものではなく、ガウス分布の「広がり(sigma)」として扱う
        # 角度が fov_deg のときに値が 0.5 くらいになるように変換するなどの調整も可能だが、
        # ここでは直感的に「角度の許容範囲」として学習させる
        self.fov_deg = nn.Parameter(torch.tensor(initial_fov_deg))

        self.sharpness = sharpness

    def forward(self, xy_coords: torch.Tensor, os: torch.Tensor) -> torch.Tensor:
        B, N, _ = xy_coords.shape
        device = xy_coords.device

        # --- 1. 相対位置ベクトルの計算 ---
        # [B, N, N, 2]
        rel_vectors = xy_coords.unsqueeze(1) - xy_coords.unsqueeze(2)

        # 距離 [B, N, N]
        dists = torch.norm(rel_vectors, dim=-1)

        # --- 2. 距離によるソフトマスク (Soft Distance Mask) ---
        # Sigmoidを使って、max_dist を境に 1 -> 0 に遷移させる
        # dist << max_dist のとき sigmoid(正の大) -> 1
        # dist >> max_dist のとき sigmoid(負の大) -> 0
        dist_score = torch.sigmoid(self.sharpness * (self.max_dist - dists))

        # --- 3. 角度によるソフトマスク (Soft Angle Mask / Gaussian) ---
        rel_x = rel_vectors[..., 0]
        rel_y = rel_vectors[..., 1]

        # ターゲットへの角度 (degree)
        target_angles = torch.rad2deg(torch.atan2(rel_x, rel_y)) % 360.0

        # エージェントの向き [B, N, 1]
        agent_orientations = os.unsqueeze(2)

        # 角度差 (-180 ~ 180)
        angle_diff = (target_angles - agent_orientations + 180) % 360 - 180

        # ガウス関数による重み付け: exp( - (x^2) / (2 * sigma^2) )
        # ここでは fov_deg を sigma のように扱う (fovが広がると許容範囲が広がる)
        # fov_deg が 0 になると除算エラーになるので abs + eps
        sigma = torch.abs(self.fov_deg) + 1e-4
        angle_score = torch.exp(-(angle_diff**2) / (2 * sigma**2))

        # --- 4. 結合 ---
        # 距離スコア * 角度スコア * スケール
        # 対角成分(自分自身)はマスク
        eye_mask = torch.eye(N, device=device, dtype=torch.bool)

        bias = self.bias_scale * dist_score * angle_score
        bias = bias.masked_fill(eye_mask, 0.0)

        return bias


class OffenseBias(nn.Module):
    """
    エージェントが「オフェンスのチームメイト」であるかに基づいて、
    学習可能な加算的バイアスを計算します。
    """

    def __init__(self, initial_scale: float = 1.0, offense_id: int = 1):
        """
        Args:
            initial_bias (float): 学習可能なバイアスパラメータの初期値。
            offense_id (int): オフェンス（攻撃）を表すID。
        """
        super().__init__()
        self.offense_bias = nn.Parameter(torch.tensor(initial_scale))
        self.register_buffer("offense_id", torch.tensor(offense_id))

    def forward(self, side_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            side_ids (torch.Tensor):
                エージェントのサイドID (0, 1, 2)。
                形状は [B_spatial, N] である必要があります。

        Returns:
            torch.Tensor:
                アテンションバイアスマトリックス。形状 [B_spatial, N, N]
        """
        B_spatial, N = side_ids.shape
        device = side_ids.device

        # 1. オフェンスかどうかのマスクを作成
        # [B_spatial, N, 1]
        is_offense_i = side_ids.unsqueeze(2) == self.offense_id
        # [B_spatial, 1, N]
        is_offense_j = side_ids.unsqueeze(1) == self.offense_id

        # [B_spatial, N, N]
        # (i, j) ペアが両方ともオフェンスの場合 True
        both_offense_mask = is_offense_i & is_offense_j

        # 2. 自分自身へのアテンションマスク
        # [1, N, N]
        identity_mask = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

        # 3. 最終的なバイアス適用マスクの決定
        # 条件： (a) 両方オフェンスである & (b) 自分自身ではない
        final_mask = both_offense_mask & ~identity_mask

        # バイアスマトリックスを初期化
        bias_matrix = torch.zeros(
            (B_spatial, N, N), device=device, dtype=self.offense_bias.dtype
        )

        # マスクが True の箇所に学習可能なバイアス値を適用
        bias_matrix[final_mask] = self.offense_bias

        return bias_matrix


class DefenseBias(nn.Module):
    """
    エージェントが「ディフェンスのチームメイト」であるかに基づいて、
    学習可能な加算的バイアスを計算します。
    """

    def __init__(self, initial_scale: float = 1.0, defense_id: int = 0):
        """
        Args:
            initial_bias (float): 学習可能なバイアスパラメータの初期値。
            defense_id (int): ディフェンス（守備）を表すID。
        """
        super().__init__()
        self.defense_bias = nn.Parameter(torch.tensor(initial_scale))
        self.register_buffer("defense_id", torch.tensor(defense_id))

    def forward(self, side_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            side_ids (torch.Tensor):
                エージェントのサイドID (0, 1, 2)。
                形状は [B_spatial, N] である必要があります。

        Returns:
            torch.Tensor:
                アテンションバイアスマトリックス。形状 [B_spatial, N, N]
        """
        B_spatial, N = side_ids.shape
        device = side_ids.device

        # 1. ディフェンスかどうかのマスクを作成
        # [B_spatial, N, 1]
        is_defense_i = side_ids.unsqueeze(2) == self.defense_id
        # [B_spatial, 1, N]
        is_defense_j = side_ids.unsqueeze(1) == self.defense_id

        # [B_spatial, N, N]
        # (i, j) ペアが両方ともディフェンスの場合 True
        both_defense_mask = is_defense_i & is_defense_j

        # 2. 自分自身へのアテンションマスク
        # [1, N, N]
        identity_mask = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

        # 3. 最終的なバイアス適用マスクの決定
        # 条件： (a) 両方ディフェンスである & (b) 自分自身ではない
        final_mask = both_defense_mask & ~identity_mask

        # バイアスマトリックスを初期化
        bias_matrix = torch.zeros(
            (B_spatial, N, N), device=device, dtype=self.defense_bias.dtype
        )

        # マスクが True の箇所に学習可能なバイアス値を適用
        bias_matrix[final_mask] = self.defense_bias

        return bias_matrix


class OpponentBias(nn.Module):
    """
    敵チームのプレイヤー間（オフェンス vs ディフェンス）に作用するバイアス。
    マッチアップやブロック、タックルの関係性を学習しやすくします。
    """

    def __init__(self, initial_scale: float = 0.0):
        super().__init__()
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, side_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            side_ids: [B, N] (0=Defense, 1=Offense, etc.)
        Returns:
            Bias Matrix: [B, N, N]
        """
        B, N = side_ids.shape
        device = side_ids.device

        # [B, N, 1] vs [B, 1, N] でブロードキャスト比較
        # チームIDが異なる（!=）場所が True になる
        is_opponent_mask = side_ids.unsqueeze(2) != side_ids.unsqueeze(1)

        # 自分自身は False (念のため)
        identity_mask = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        final_mask = is_opponent_mask & ~identity_mask

        bias_matrix = torch.zeros((B, N, N), device=device, dtype=self.bias_scale.dtype)
        # 敵対関係にあるエッジにのみバイアスを加算
        bias_matrix[final_mask] = self.bias_scale

        return bias_matrix


class CollisionRiskBias(nn.Module):
    """
    相対位置と相対速度から「衝突リスク（未来の交差可能性）」を計算し、
    Attention Biasとして加算するモジュール。
    提示された物理モデルをベースに、sigmaパラメータを学習可能にしています。
    https://arxiv.org/abs/2409.01971 これをさんこうして
    """

    def __init__(
        self,
        initial_scale: float = 1.0,
        init_sigma_ttca: float = 1.8,
        init_sigma_dca: float = 0.3,
        init_sigma_bearing: float = 2.0,
    ):
        super().__init__()

        # 最終的なBiasの強さを調整する係数
        self.bias_scale = nn.Parameter(torch.tensor(initial_scale))

        # 学習可能なSigmaパラメータ（対数をとって保存し、forwardでexpして正の値を保証するのが一般的）
        # ここでは簡易的に元の値を保持し、forwardでabsやsoftplusを通しても良いですが、
        # 学習の安定性のために log 空間でパラメータを持つスタイルにします。
        self.log_sigma_ttca = nn.Parameter(torch.log(torch.tensor(init_sigma_ttca)))
        self.log_sigma_dca = nn.Parameter(torch.log(torch.tensor(init_sigma_dca)))
        self.log_sigma_bearing = nn.Parameter(
            torch.log(torch.tensor(init_sigma_bearing))
        )

    def forward(self, coords: torch.Tensor, vels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: [B, N, 2] (x, y)
            vels:   [B, N, 2] (vx, vy)
        Returns:
            bias:   [B, N, N] Attention Bias
        """
        # パラメータを正の値に戻す
        sigma_ttca = torch.exp(self.log_sigma_ttca)
        sigma_dca = torch.exp(self.log_sigma_dca)
        sigma_bearing = torch.exp(self.log_sigma_bearing)

        # -------------------------------------------------------
        # ここから提示されたロジックのベクトル化実装
        # -------------------------------------------------------

        # 相対位置と相対速度: r_ij = p_j - p_i
        # [B, N, N, 2]
        p_rel = coords.unsqueeze(2) - coords.unsqueeze(1)
        v_rel = vels.unsqueeze(2) - vels.unsqueeze(1)

        # 内積とノルムの二乗
        dot_p_v = torch.sum(p_rel * v_rel, dim=-1)
        v_rel_sq = torch.sum(v_rel**2, dim=-1).clamp(min=1e-6)
        p_rel_sq = torch.sum(p_rel**2, dim=-1).clamp(min=1e-6)

        # 1. Time-to-Closest-Approach (ttca)
        # 最接近するまでの時間。負の値（過去）は0（直近）として扱うか無視するか。
        # ここでは衝突コースに乗っている場合、dot_p_v は負になるため、-をつける
        ttca = -dot_p_v / v_rel_sq
        ttca = torch.clamp(ttca, min=0.0)  # 過去はゼロ（現在すでに危険）または無視

        # 2. Distance-to-Closest-Approach (dca)
        # 最接近時の距離（未来の位置予測）
        p_future = p_rel + v_rel * ttca.unsqueeze(-1)
        dca = torch.norm(p_future, dim=-1)

        # 3. Bearing Angle Derivative (alpha_dot)
        # 視線角の変化率。これが0に近いほど「衝突コース（Constant Bearing）」
        cross_prod = p_rel[..., 0] * v_rel[..., 1] - p_rel[..., 1] * v_rel[..., 0]
        bearing_deriv = cross_prod / p_rel_sq

        # Risk Calculation (Gaussian Kernel)
        # 各項は正規化されているため、単位が揃って扱いやすくなる
        term_ttca = (ttca / sigma_ttca) ** 2
        term_dca = (dca / sigma_dca) ** 2
        term_bearing = (bearing_deriv / sigma_bearing) ** 2

        # 0.0(安全) ~ 1.0(危険) の値
        risk = torch.exp(-0.5 * (term_ttca + term_dca + term_bearing))

        # 自分自身へのBiasは0にする（あるいはマスクする）
        B, N, _ = coords.shape
        device = coords.device
        identity_mask = torch.eye(N, device=device).bool().unsqueeze(0)
        risk = risk.masked_fill(identity_mask, 0.0)

        # -------------------------------------------------------
        # Attention Bias として返す
        # riskが高いほど大きなBiasがかかるようにスケーリング
        # -------------------------------------------------------
        return self.bias_scale * risk


class SwiGLU_FFN(nn.Module):
    """
    SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network
    Structure:
        x -> GateProj -> SiLU \
                               * -> Hidden -> Drop -> OutProj -> Output
        x -> FeatProj --------/
    """

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1
    ):
        super().__init__()
        # Gate projection (Swish path)
        self.linear_gate = nn.Linear(in_dim, hidden_dim)
        # Feature projection (Linear path)
        self.linear_feat = nn.Linear(in_dim, hidden_dim)
        # Output projection
        self.linear_out = nn.Linear(hidden_dim, out_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Gate path: x * sigmoid(x) corresponds to F.silu(x)
        # output_1 = self.linear_gate(x)
        # swish = output_1 * torch.sigmoid(output_1)
        # 最適化のため F.silu を使用 (数学的に同等です)
        gate = F.silu(self.linear_gate(x))

        # Feature path
        feat = self.linear_feat(x)

        # Element-wise multiplication (Gating)
        hidden = gate * feat

        # Output projection with dropout
        return self.dropout(self.linear_out(hidden))


class SwiGLU_FFN_B(nn.Module):
    """
    あなたのSwiGLUロジックを使いつつ、
    次元の拡大(in->hidden)と縮小(hidden->out)を行うFFNモジュール
    """

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1
    ):
        super().__init__()

        # SiLU(x * sigmoid(x)) のための射影
        self.linear_1 = nn.Linear(in_dim, hidden_dim)

        # ゲートされる側の値のための射影
        self.linear_2 = nn.Linear(in_dim, hidden_dim)

        # 最終的な出力への射影
        self.linear_out = nn.Linear(hidden_dim, out_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # あなたのSwiGLUのロジック
        output_1 = self.linear_1(x)
        swish = output_1 * torch.sigmoid(output_1)  # F.silu(output_1)

        output_2 = self.linear_2(x)

        # ゲートを適用
        hidden = swish * output_2

        # ドロップアウトを適用し、次元を縮小
        return self.dropout(self.linear_out(hidden))


class TransformerBlock(nn.Module):
    """A standard Transformer Encoder Block (Pre-Norm) for SPATIAL attention"""

    def __init__(self, embed_dim: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        # self.ff = nn.Sequential(
        #     nn.Linear(embed_dim, ff_dim),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(ff_dim, embed_dim),
        # )

        self.ff = SwiGLU_FFN(
            in_dim=embed_dim, hidden_dim=ff_dim, out_dim=embed_dim, dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x shape: [Batch, SeqLen, Dim]
        x_norm = self.norm1(x)
        attn_output, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=bias,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            average_attn_weights=False,
        )
        if torch.isnan(attn_output).any():
            attn_output = torch.nan_to_num(attn_output, nan=0.0)
        x = x + self.dropout(attn_output)  # Add & Norm (Residual)

        x_norm2 = self.norm2(x)
        ff_output = self.ff(x_norm2)
        if torch.isnan(ff_output).any():
            ff_output = torch.nan_to_num(ff_output, nan=0.0)
        x = x + self.dropout(ff_output)  # Add & Norm (Residual)
        return x


class TransformerBlock_B(nn.Module):
    """A standard Transformer Encoder Block (Pre-Norm) for SPATIAL attention"""

    def __init__(self, embed_dim: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        # self.ff = nn.Sequential(
        #     nn.Linear(embed_dim, ff_dim),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(ff_dim, embed_dim),
        # )

        self.ff = SwiGLU_FFN_B(
            in_dim=embed_dim, hidden_dim=ff_dim, out_dim=embed_dim, dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x shape: [Batch, SeqLen, Dim]
        x_norm = self.norm1(x)
        attn_output, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=bias,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            average_attn_weights=False,
        )
        x = x + self.dropout(attn_output)  # Add & Norm (Residual)

        x_norm2 = self.norm2(x)
        ff_output = self.ff(x_norm2)
        x = x + self.dropout(ff_output)  # Add & Norm (Residual)
        return x


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def _update_cache(self, seq_len: int, device: torch.device):
        # 【修正】キャッシュが存在しても、デバイスが異なる場合は再生成する
        if (
            self.seq_len_cached != seq_len
            or self.cos_cached is None
            or self.cos_cached.device != device
        ):
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
            # inv_freqも念のためdeviceへ移動して計算
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos()[None, None, :, :]
            self.sin_cached = emb.sin()[None, None, :, :]

    def _apply_rotary_emb(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        cos = cos[..., ::2]
        sin = sin[..., ::2]
        x_rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return x_rotated.flatten(-2)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        self._update_cache(seq_len, q.device)

        cos = self.cos_cached[..., :seq_len, :]
        sin = self.sin_cached[..., :seq_len, :]

        q_rot = self._apply_rotary_emb(q, cos, sin)
        k_rot = self._apply_rotary_emb(k, cos, sin)
        return q_rot, k_rot


class FieldPositionEmbedding(nn.Module):
    def __init__(self, embed_dim, field_len=120, field_width=54):
        super().__init__()
        self.field_len = field_len
        self.field_width = field_width

        self.x_emb = nn.Embedding(field_len + 1, embed_dim)
        self.y_emb = nn.Embedding(field_width + 1, embed_dim)

        # --- 初期化の改善 ---
        # 学習初期にメインの特徴量を邪魔しないよう、小さな分散で初期化
        nn.init.trunc_normal_(self.x_emb.weight, std=0.02)
        nn.init.trunc_normal_(self.y_emb.weight, std=0.02)

    def forward(self, x_coords, y_coords):
        # x_coords: [B, N, T] (float)

        # --- 離散化の改善 ---
        # 単純なキャスト(切り捨て)ではなく、四捨五入(round)して最も近いグリッドに割り当てる
        x_idx = torch.clamp(torch.round(x_coords), 0, self.field_len).long()

        # widthは 53.3 yard なので、53を超えないようにclampの最大値を調整
        y_max = self.field_width - 1  # 0~53
        y_idx = torch.clamp(torch.round(y_coords), 0, y_max).long()

        return self.x_emb(x_idx) + self.y_emb(y_idx)


class ECALayer(nn.Module):
    """
    ECA-Net (Efficient Channel Attention)
    k_size (

    Args:
        channels (int):
        gamma (int):
        b (int):
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super(ECALayer, self).__init__()

        t = (math.log2(channels) + b) / gamma
        k = int(t)  #
        k_size = k if k % 2 else k + 1

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False  #
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, T] (

        # Global Average Pooling ([B, C, 1])
        # [B, C, 1] -> [B, 1, C]
        y = self.avg_pool(x).transpose(-1, -2)

        # 1D Conv ([B, 1, C])
        # [B, 1, C] -> [B, C, 1]
        y = self.conv(y).transpose(-1, -2)

        # Sigmoid
        y = self.sigmoid(y)

        # [B, C, T] * [B, C, 1] (
        return x * y.expand_as(x)


class TemporalConvBlock(nn.Module):
    """
    Transformer Encoder Block for TEMPORAL attention,
    using 1D Convolution as the FeedForward network.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        ff_dim: int,
        dropout: float,
        kernel_size: int = 3,  # 畳み込みカーネルサイズ
        RoPE: bool = False,
        ECA: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.RoPE = RoPE
        self.ECA = ECA
        self.norm1 = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        if self.RoPE:
            self.rotary_embed = RotaryEmbedding(self.head_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        ff_layers = []
        ff_layers.append(
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=ff_dim,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) // 2,
            )
        )
        ff_layers.append(nn.GELU())
        if self.ECA:
            ff_layers.append(ECALayer(ff_dim))

        ff_layers.append(nn.Dropout(dropout))
        ff_layers.append(
            nn.Conv1d(in_channels=ff_dim, out_channels=embed_dim, kernel_size=1)
        )
        self.conv_ff = nn.Sequential(*ff_layers)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x shape: [Batch, SeqLen, Dim]
        B, T, D = x.shape

        x_norm = self.norm1(x)
        #  [B, T, D] -> [B, T, D]
        q = self.q_proj(x_norm)
        k = self.k_proj(x_norm)
        v = self.v_proj(x_norm)

        # [B, T, D] -> [B, T, H, D_h] -> [B, H, T, D_h]
        q = q.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.RoPE:
            q, k = self.rotary_embed(q, k)

        if key_padding_mask is not None:
            attn_mask = key_padding_mask.view(B, 1, 1, T)
        else:
            attn_mask = None

        # attn_output 形状: [B, H, T, D_h]
        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )

        #  [B, H, T, D_h] -> [B, T, H, D_h] -> [B, T, D]
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(B, T, D)

        attn_output = self.out_proj(attn_output)

        x = x + self.dropout(attn_output)

        # 2. Convolutional FeedForward
        x_norm2 = self.norm2(x)  # Shape: [B, T, D]

        #  [B, D, T]
        x_permuted = x_norm2.permute(0, 2, 1)

        ff_output = self.conv_ff(x_permuted)  # Shape: [B, D, T]

        # [B, T, D]
        ff_output_permuted = ff_output.permute(0, 2, 1)

        x = x + self.dropout(ff_output_permuted)
        return x


class ST2(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        dropout: float = 0.1,
        temporal_ff_kernel_size: int = 3,
        player_kernel_size: int = 3,
        n_txpcnn: int = 5,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        self.n_txpcnn = n_txpcnn

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy
        self.field_embedding = FieldPositionEmbedding(embed_dim)

        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)
        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 2

        for layer_idx in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                # --- Distance Bias ---
                if self.use_dist_bias:
                    scale = self._get_squared_scale()
                    dist_list.append(LearnableDistanceBias(initial_scale=scale))
                else:
                    dist_list.append(None)  # type: ignore

                # --- Vision Bias ---
                if self.use_vision_bias:
                    scale = self._get_squared_scale()

                    init_dist = random.uniform(5.0, 50.0)

                    init_fov = random.uniform(30.0, 120.0)

                    vision_list.append(
                        LearnableVisionBias(
                            initial_scale=scale,
                            initial_max_dist=init_dist,
                            initial_fov_deg=init_fov,
                            sharpness=5.0,  # これは固定でOK（勾配の鋭さなので）
                        )
                    )
                else:
                    vision_list.append(None)  # type: ignore

                # --- Offense Bias ---
                if self.use_offense_bias:
                    scale = self._get_squared_scale()
                    offense_list.append(OffenseBias(offense_id=1, initial_scale=scale))
                else:
                    offense_list.append(None)  # type: ignore

                # --- Defense Bias ---
                if self.use_defense_bias:
                    scale = self._get_squared_scale()
                    defense_list.append(DefenseBias(defense_id=0, initial_scale=scale))
                else:
                    defense_list.append(None)  # type: ignore

                # --- Opponent Bias ---
                scale = self._get_squared_scale()
                opponent_list.append(OpponentBias(initial_scale=scale))

                scale = self._get_squared_scale()
                col_bias_mod = CollisionRiskBias(initial_scale=scale)
                with torch.no_grad():
                    if layer_idx == 0:
                        # Layer 0: Long-term / Broad (大局的)
                        init_ttca = 3.5  # 秒
                        init_dca = 2.0  # ヤード
                        init_bearing = np.pi / 2  # 90度くらい (広角)
                    else:
                        # Layer 1: Short-term / Focused (局所的)
                        init_ttca = 1.0  # 秒
                        init_dca = 0.75  # ヤード
                        init_bearing = np.pi / 4  # 45度くらい (狭角)

                    col_bias_mod.log_sigma_ttca.fill_(np.log(init_ttca))
                    col_bias_mod.log_sigma_dca.fill_(np.log(init_dca))
                    col_bias_mod.log_sigma_bearing.fill_(np.log(init_bearing))

                collision_list.append(col_bias_mod)

            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans2 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.tpcnns = nn.ModuleList()
        self.tpcnns.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        self.head = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )
        self.tpcnns_conf = nn.ModuleList()
        self.tpcnns_conf.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns_conf.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus_conf.append(nn.PReLU())

        self.head_conf = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        self.ball_distance_head = nn.Linear(seq_len * self.embed_dim, 1)

        self.coverage_head1 = TransformerBlock(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r

    def _calculate_bias_mask(
        self,
        layer_idx: int,  # どの層（0, 1, 2）のバイアスか
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,  # B * T
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = [
                bias_head(xy_coords_reshaped) for bias_head in distance_biases_list
            ]
            final_bias_mask = torch.stack(all_dist_biases, dim=1)  # [BT, H, N, N]

        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = [
                bias_head(xy_coords_reshaped, orientations_reshaped)
                for bias_head in vision_biases_list
            ]
            vision_bias_mask = torch.stack(all_vision_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = [
                bias_head(side_ids_reshaped) for bias_head in offense_biases_list
            ]
            offense_bias_mask = torch.stack(all_offense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = [
                bias_head(side_ids_reshaped) for bias_head in defense_biases_list
            ]
            defense_bias_mask = torch.stack(all_defense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        all_oponent_biases = [
            bias_head(side_ids_reshaped)
            for bias_head in self.opponent_biases_layers[layer_idx]
        ]
        opponents_bias_mask = torch.stack(all_oponent_biases, dim=1)  # [BT, H, N, N]
        final_bias_mask = (
            final_bias_mask + opponents_bias_mask
            if final_bias_mask is not None
            else opponents_bias_mask
        )

        all_collision_biases = [
            bias_head(xy_coords_reshaped, vels)
            for bias_head in self.collision_biases_layers[layer_idx]
        ]
        collision_bias_mask = torch.stack(all_collision_biases, dim=1)
        final_bias_mask = (
            final_bias_mask + collision_bias_mask
            if final_bias_mask is not None
            else collision_bias_mask
        )

        if final_bias_mask is not None:
            # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, T, F_num]
        pos_ids: torch.Tensor,  # [B, N, T]
        role_ids: torch.Tensor,  # [B, N, T]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, T] (True=padded)
        is_off: torch.Tensor,
        rank_ball: torch.Tensor,
        orientations: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:

        B, N, T, F_num = x_num.shape
        BT = B * T
        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]
        field_feat = self.field_embedding(raw_x, raw_y)

        # 1. Embedding
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        # 2. Project & Norm/Dropout
        x = self.combined_embed(x_combined)  # [B, N, T, D_embed]

        x = x + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # --- 3層分のバイアスを個別に計算 ---
        final_bias_mask1 = self._calculate_bias_mask(
            0,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask2 = self._calculate_bias_mask(
            1,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )

        x_temporal = x.reshape(B * N, T, self.embed_dim)
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans(
            x_spatial,
            bias=final_bias_mask1,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans2(
            x_spatial,
            bias=final_bias_mask2,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        target_features = x[:, :, 0, :].reshape(B, T * self.embed_dim)

        ball_dist = self.ball_distance_head(target_features)

        x_coverage = x.reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_coverage = self.coverage_head1(
            x_coverage,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )
        x_coverage = x_coverage.view(B, T, N, self.embed_dim).reshape(
            B, T, N * self.embed_dim
        )
        coverage_pred = self.coverage_head2(x_coverage)

        x_conf = x.clone()
        for k in range(self.n_txpcnn):
            x_res_conf = x_conf.clone() if k > 0 else 0
            x_conf = self.prelus_conf[k](self.tpcnns_conf[k](x_conf))
            if k > 0:
                x_conf = x_conf + x_res_conf
        x_conf = x_conf.permute(0, 2, 1, 3)
        x_conf = self.head_conf(x_conf)
        x_conf = x_conf[:, 0, :, :]

        for k in range(self.n_txpcnn):
            x_res = x.clone() if k > 0 else 0
            x = self.prelus[k](self.tpcnns[k](x))
            if k > 0:
                x = x + x_res
        x = x.permute(0, 2, 1, 3)
        x = self.head(x)
        x = x[:, 0, :, :]

        return torch.cumsum(x, dim=1), x_conf, ball_dist, coverage_pred, None

class STSTST(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        dropout: float = 0.1,
        temporal_ff_kernel_size: int = 3,
        n_txpcnn: int = 5,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        self.n_txpcnn = n_txpcnn

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy

        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)
        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 3  # STSTSTのSの数

        for layer_idx in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                # --- Distance Bias ---
                if self.use_dist_bias:
                    scale = self._get_squared_scale()
                    dist_list.append(LearnableDistanceBias(initial_scale=scale))
                else:
                    dist_list.append(None)  # type: ignore

                # --- Vision Bias ---
                if self.use_vision_bias:
                    scale = self._get_squared_scale()

                    init_dist = random.uniform(5.0, 20.0)

                    init_fov = random.uniform(30.0, 90.0)

                    vision_list.append(
                        LearnableVisionBias(
                            initial_scale=scale,
                            initial_max_dist=init_dist,
                            initial_fov_deg=init_fov,
                            sharpness=5.0,  # これは固定でOK（勾配の鋭さなので）
                        )
                    )
                else:
                    vision_list.append(None)  # type: ignore

                # --- Offense Bias ---
                if self.use_offense_bias:
                    scale = self._get_squared_scale()
                    offense_list.append(OffenseBias(offense_id=1, initial_scale=scale))
                else:
                    offense_list.append(None)  # type: ignore

                # --- Defense Bias ---
                if self.use_defense_bias:
                    scale = self._get_squared_scale()
                    defense_list.append(DefenseBias(defense_id=0, initial_scale=scale))
                else:
                    defense_list.append(None)  # type: ignore

                # --- Opponent Bias ---
                scale = self._get_squared_scale()
                opponent_list.append(OpponentBias(initial_scale=scale))

                scale = self._get_squared_scale()
                col_bias_mod = CollisionRiskBias(initial_scale=scale)
                with torch.no_grad():
                    if layer_idx == 0:
                        # Layer 0: Long-term / Broad (大局的)
                        init_ttca = 3.5  # 秒
                        init_dca = 2.0  # ヤード
                        init_bearing = np.pi / 2  # 90度くらい (広角)
                    else:
                        # Layer 1: Short-term / Focused (局所的)
                        init_ttca = 1.0  # 秒
                        init_dca = 0.75  # ヤード
                        init_bearing = np.pi / 4  # 45度くらい (狭角)

                    col_bias_mod.log_sigma_ttca.fill_(np.log(init_ttca))
                    col_bias_mod.log_sigma_dca.fill_(np.log(init_dca))
                    col_bias_mod.log_sigma_bearing.fill_(np.log(init_bearing))

                collision_list.append(col_bias_mod)

            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        # --- ST Block 1 ---
        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        # --- ST Block 2 ---
        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans2 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        # --- ST Block 3 (NEW) ---
        self.t_trans3 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans3 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )
        # --- End of ST Blocks ---

        # self.tpcnns = nn.ModuleList()
        # self.tpcnns.append(
        #     nn.Conv1d(
        #         seq_len, horizon, temporal_ff_kernel_size,
        #         padding=(temporal_ff_kernel_size - 1) // 2,
        #     )
        # )
        # for j in range(1, self.n_txpcnn):
        #     self.tpcnns.append(
        #         nn.Conv1d(
        #             horizon, horizon, temporal_ff_kernel_size,
        #             padding=(temporal_ff_kernel_size - 1) // 2,
        #         )
        #     )

        # self.prelus = nn.ModuleList()
        # for j in range(self.n_txpcnn):
        #     self.prelus.append(nn.PReLU())

        self.tcn_input_proj_traj = nn.Linear(self.embed_dim * 2, self.embed_dim)
        self.tcn_input_proj_conf = nn.Linear(self.embed_dim * 2, self.embed_dim)

        self.tcn_head_traj = nn.ModuleList()
        self.tcn_head_conf = nn.ModuleList()

        tcn_in_dim = self.seq_len
        tcn_out_dim = self.horizon
        dilation_factor = 2  # 拡張畳み込みのレート (1, 2, 4, 8, ...)

        # 1層目: T (seq_len) -> H (horizon)
        self.tcn_head_traj.append(
            ModernTCNBlock(
                tcn_in_dim,
                tcn_out_dim,
                kernel_size=temporal_ff_kernel_size,
                dilation=1,
                dropout=dropout,
                embed_dim=self.embed_dim,
            )
        )
        self.tcn_head_conf.append(
            ModernTCNBlock(
                tcn_in_dim,
                tcn_out_dim,
                kernel_size=temporal_ff_kernel_size,
                dilation=1,
                dropout=dropout,
                embed_dim=self.embed_dim,
            )
        )

        # 2層目以降: H -> H (Dilated)
        for i in range(1, self.n_txpcnn):
            dilation = dilation_factor ** (i - 1)  # 1, 2, 4, ...
            self.tcn_head_traj.append(
                ModernTCNBlock(
                    tcn_out_dim,
                    tcn_out_dim,
                    kernel_size=temporal_ff_kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                    embed_dim=self.embed_dim,
                )
            )
            self.tcn_head_conf.append(
                ModernTCNBlock(
                    tcn_out_dim,
                    tcn_out_dim,
                    kernel_size=temporal_ff_kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                    embed_dim=self.embed_dim,
                )
            )

        self.gta_head_traj = nn.Sequential(
            nn.Linear(embed_dim * self.horizon, embed_dim), nn.ReLU()
        )
        self.gta_head_conf = nn.Sequential(
            nn.Linear(embed_dim * self.horizon, embed_dim),
            nn.ReLU(),
        )

        # 最終的なMLPヘッド (変更なし)
        self.head = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )
        self.head_conf = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        self.ball_distance_head = nn.Linear(seq_len * self.embed_dim, 1)

        self.coverage_head1 = TransformerBlock(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r * r

    def _calculate_bias_mask(
        self,
        layer_idx: int,  # どの層（0, 1, 2）のバイアスか
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,  # B * T
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = [
                bias_head(xy_coords_reshaped) for bias_head in distance_biases_list
            ]
            final_bias_mask = torch.stack(all_dist_biases, dim=1)  # [BT, H, N, N]

        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = [
                bias_head(xy_coords_reshaped, orientations_reshaped)
                for bias_head in vision_biases_list
            ]
            vision_bias_mask = torch.stack(all_vision_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = [
                bias_head(side_ids_reshaped) for bias_head in offense_biases_list
            ]
            offense_bias_mask = torch.stack(all_offense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = [
                bias_head(side_ids_reshaped) for bias_head in defense_biases_list
            ]
            defense_bias_mask = torch.stack(all_defense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        all_oponent_biases = [
            bias_head(side_ids_reshaped)
            for bias_head in self.opponent_biases_layers[layer_idx]
        ]
        opponents_bias_mask = torch.stack(all_oponent_biases, dim=1)  # [BT, H, N, N]
        final_bias_mask = (
            final_bias_mask + opponents_bias_mask
            if final_bias_mask is not None
            else opponents_bias_mask
        )

        all_collision_biases = [
            bias_head(xy_coords_reshaped, vels)
            for bias_head in self.collision_biases_layers[layer_idx]
        ]
        collision_bias_mask = torch.stack(all_collision_biases, dim=1)
        final_bias_mask = (
            final_bias_mask + collision_bias_mask
            if final_bias_mask is not None
            else collision_bias_mask
        )

        if final_bias_mask is not None:
            # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, T, F_num]
        pos_ids: torch.Tensor,  # [B, N, T]
        role_ids: torch.Tensor,  # [B, N, T]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, T] (True=padded)
        is_off: torch.Tensor,
        rank_ball: torch.Tensor,
        orientations: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:

        B, N, T, F_num = x_num.shape
        BT = B * T

        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]

        # 1. Embedding
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        # 2. Project & Norm/Dropout
        x = self.combined_embed(x_combined)  # [B, N, T, D_embed]
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # --- 3層分のバイアスを個別に計算 ---
        final_bias_mask1 = self._calculate_bias_mask(
            0,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask2 = self._calculate_bias_mask(
            1,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask3 = self._calculate_bias_mask(
            2,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )

        # --- ST Block 1 ---
        # Temporal
        x_temporal = x.reshape(B * N, T, self.embed_dim)
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        # Spatial
        x_spatial = x.permute(0, 2, 1, 3).reshape(BT, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_spatial = self.s_trans(
            x_spatial,
            bias=final_bias_mask1,  # 1層目のバイアス
            key_padding_mask=mask_spatial_reshaped,
        )
        x = x_spatial.view(B, T, N, self.embed_dim)

        # --- ST Block 2 ---
        # Temporal
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        # Spatial
        x_spatial = x.permute(0, 2, 1, 3).reshape(BT, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_spatial = self.s_trans2(
            x_spatial,
            bias=final_bias_mask2,  # 2層目のバイアス
            key_padding_mask=mask_spatial_reshaped,
        )
        x = x_spatial.view(B, T, N, self.embed_dim)

        # --- ST Block 3 (NEW) ---
        # Temporal
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans3(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        # Spatial
        x_spatial = x.permute(0, 2, 1, 3).reshape(BT, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_spatial = self.s_trans3(
            x_spatial,
            bias=final_bias_mask3,  # 3層目のバイアス
            key_padding_mask=mask_spatial_reshaped,
        )
        x = x_spatial.view(B, T, N, self.embed_dim)
        # --- End of ST Blocks ---

        # --- Output Heads ---
        target_features = x[:, :, 0, :].reshape(B, T * self.embed_dim)
        ball_dist = self.ball_distance_head(target_features)

        x_coverage = x.reshape(BT, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_coverage = self.coverage_head1(
            x_coverage,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )
        x_coverage = x_coverage.view(B, T, N, self.embed_dim).reshape(
            B, T, N * self.embed_dim
        )
        coverage_pred = self.coverage_head2(x_coverage)

        # x: [B, T, N, D]

        # 1. ターゲットの特徴量を取得
        x_target = x[:, :, 0, :]  # Shape: [B, T, D]

        # 2. 他エージェントの平均コンテキストを取得
        if N > 1:
            # [B, T, N-1, D] -> [B, T, D]
            x_context_spatial = x[:, :, 1:, :].mean(dim=2)
        else:
            # エージェントが1人(ターゲットのみ)の場合、コンテキストはゼロ
            x_context_spatial = torch.zeros_like(x_target)

        # 3. ターゲットとコンテキストを融合
        tcn_input_concatenated = torch.cat([x_target, x_context_spatial], dim=-1)

        # TCNヘッドは [B, C, L] を期待 (C=T, L=D)
        # tcn_input: [B, T, D] をそのまま使用

        tcn_input_traj = self.tcn_input_proj_traj(tcn_input_concatenated)
        tcn_input_conf = self.tcn_input_proj_conf(tcn_input_concatenated)

        # --- Confidence Head ---
        # (B*N ではなく B のみ処理)
        x_conf = tcn_input_conf
        for block in self.tcn_head_conf:
            x_conf = block(x_conf)

        # x_conf の形状: [B, H, D]

        gta_conf = x_conf.reshape(B, self.horizon * self.embed_dim)
        gta_conf = self.gta_head_conf(gta_conf)

        x_conf = x_conf + gta_conf.unsqueeze(1)

        # 最終的なMLPヘッドを適用
        # head_conf の入力は [B, H, D]
        x_conf = self.head_conf(x_conf)  # Shape: [B, H, 2]

        # --- Trajectory Head ---
        x_traj = tcn_input_traj
        for block in self.tcn_head_traj:
            x_traj = block(x_traj)

        # x_traj の形状: [B, H, D]

        gta = x_traj.reshape(B, self.horizon * self.embed_dim)
        gta = self.gta_head_traj(gta)

        x_traj = x_traj + gta.unsqueeze(1)

        # 最終的なMLPヘッドを適用
        x_traj = self.head(x_traj)  # Shape: [B, H, 2]

        return torch.cumsum(x_traj, dim=1), x_conf, ball_dist, coverage_pred, None
        
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x_seq_len: int):
        return self.pe[:x_seq_len, :]


class ST_BERT(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,  # Not strictly used if using Sinusoidal, but kept for compatibility
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        n_txpcnn: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        temporal_ff_kernel_size: int = 3,
        dropout: float = 0.1,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.n_txpcnn = n_txpcnn

        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy

        self.field_embedding = FieldPositionEmbedding(embed_dim)

        # 1. Embeddings
        # Improved: Use Sinusoidal for temporal position
        self.time_encoder = SinusoidalPositionalEncoding(
            embed_dim, max_len=seq_len + horizon
        )

        self.pos_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)

        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        # 2. BERT-style Embeddings & Queries
        self.temporal_type_embedding = nn.Embedding(2, embed_dim)

        # [MASK] Token Base
        self.mask_embedding = nn.Parameter(torch.randn(embed_dim))

        # Improved: Future Temporal Embedding for Queries (Target knows "how far" it is predicting)
        self.future_step_embedding = nn.Embedding(horizon, embed_dim)

        identity_input_dim = (
            role_embed_dim + pos_embed_dim + side_embed_dim + rank_embed_dim
        )
        self.query_identity_proj = nn.Linear(identity_input_dim, embed_dim)

        # 初期化
        nn.init.normal_(self.query_identity_proj.weight, std=0.02)
        nn.init.zeros_(self.query_identity_proj.bias)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 3

        for layer_idx in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                # --- Distance Bias ---
                if self.use_dist_bias:
                    scale = self._get_squared_scale()
                    dist_list.append(LearnableDistanceBias(initial_scale=scale))
                else:
                    dist_list.append(None)  # type: ignore

                # --- Vision Bias ---
                if self.use_vision_bias:
                    scale = self._get_squared_scale()

                    init_dist = random.uniform(5.0, 50.0)

                    init_fov = random.uniform(30.0, 120.0)

                    vision_list.append(
                        LearnableVisionBias(
                            initial_scale=scale,
                            initial_max_dist=init_dist,
                            initial_fov_deg=init_fov,
                            sharpness=5.0,  # これは固定でOK（勾配の鋭さなので）
                        )
                    )
                else:
                    vision_list.append(None)  # type: ignore

                # --- Offense Bias ---
                if self.use_offense_bias:
                    scale = self._get_squared_scale()
                    offense_list.append(OffenseBias(offense_id=1, initial_scale=scale))
                else:
                    offense_list.append(None)  # type: ignore

                # --- Defense Bias ---
                if self.use_defense_bias:
                    scale = self._get_squared_scale()
                    defense_list.append(DefenseBias(defense_id=0, initial_scale=scale))
                else:
                    defense_list.append(None)  # type: ignore

                # --- Opponent Bias ---

                scale = self._get_squared_scale()
                opponent_list.append(OpponentBias(initial_scale=scale))

                scale = self._get_squared_scale()
                col_bias_mod = CollisionRiskBias(initial_scale=scale)
                with torch.no_grad():
                    if layer_idx == 0:
                        # Layer 0: Long-term / Broad (大局的)
                        init_ttca = 3.5  # 秒
                        init_dca = 2.0  # ヤード
                        init_bearing = np.pi / 2  # 90度くらい (広角)
                    if layer_idx == 1:
                        init_ttca = 2.0  # 秒
                        init_dca = 1.5  # ヤード
                        init_bearing = np.pi / 3
                    if layer_idx == 2:
                        # Layer 1: Short-term / Focused (局所的)
                        init_ttca = 1.0  # 秒
                        init_dca = 0.75  # ヤード
                        init_bearing = np.pi / 4  # 45度くらい (狭角)

                    col_bias_mod.log_sigma_ttca.fill_(np.log(init_ttca))
                    col_bias_mod.log_sigma_dca.fill_(np.log(init_dca))
                    col_bias_mod.log_sigma_bearing.fill_(np.log(init_bearing))

                collision_list.append(col_bias_mod)

            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        # 4. Backbone
        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=True,
        )
        self.s_trans = TransformerBlock_B(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=True,
        )
        self.s_trans2 = TransformerBlock_B(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )

        self.t_trans3 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=True,
        )
        self.s_trans3 = TransformerBlock_B(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )

        # 5. Heads
        # Trajectory Head
        self.tpcnns = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.tpcnns.append(
                nn.Conv1d(
                    horizon,
                    horizon,
                    temporal_ff_kernel_size,
                    padding=(temporal_ff_kernel_size - 1) // 2,
                )
            )

        self.prelus = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        self.head = ResidualMLPHead_B(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        # Confidence Head
        self.tpcnns_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.tpcnns_conf.append(
                nn.Conv1d(
                    horizon,
                    horizon,
                    temporal_ff_kernel_size,
                    padding=(temporal_ff_kernel_size - 1) // 2,
                )
            )

        self.prelus_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus_conf.append(nn.PReLU())

        self.conf_head = ResidualMLPHead_B(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        # 6. Auxiliary Heads
        self.ball_distance_head = nn.Linear(self.seq_len * self.embed_dim, 1)
        self.coverage_head1 = TransformerBlock_B(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, L, F_num]
        pos_ids: torch.Tensor,  # [B, N, L] (Not used for embed, relying on Sinusoidal)
        role_ids: torch.Tensor,  # [B, N, L]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, L] (True=padded)
        is_off: torch.Tensor,  # [B, N, L]
        rank_ball: torch.Tensor,  # [B, N, L]
        orientations: torch.Tensor,  # [B, N, L]
    ) -> torch.Tensor:

        B, N, L, F_num = x_num.shape
        assert L == self.seq_len + self.horizon

        BT = B * L
        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]
        field_feat = self.field_embedding(raw_x, raw_y)

        # 1. Feature Embedding
        # Generate Sinusoidal Positional Embeddings [L, D]
        # Use device from x_num
        time_embed = self.time_encoder(L).to(x_num.device)  # [L, D_time]
        # Expand to [B, N, L, D]
        time_embed = time_embed.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)

        pos_embed = self.pos_embedding(pos_ids)  # [B, N, L, D_pos]
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)

        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        x = self.combined_embed(x_combined)  # [B, N, L, D_embed]
        x = x + time_embed + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # --- 3層分のバイアスを個別に計算 ---
        final_bias_mask1 = self._calculate_bias_mask(
            0,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask2 = self._calculate_bias_mask(
            1,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask3 = self._calculate_bias_mask(
            2,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )

        # 2. BERT-style Masking & Query Generation

        # 2a. Temporal Type Embedding
        hist_ids = torch.zeros(self.seq_len, dtype=torch.long, device=x.device)
        fut_ids = torch.ones(self.horizon, dtype=torch.long, device=x.device)
        temporal_type_ids = torch.cat([hist_ids, fut_ids], dim=0)  # [L]
        temporal_embeds = self.temporal_type_embedding(temporal_type_ids)
        x = x + temporal_embeds.view(1, 1, L, self.embed_dim)

        idx_current = self.seq_len - 1
        q_role_ids = role_ids[:, :, idx_current]
        q_pos_ids = pos_ids[:, :, idx_current]
        q_side_ids = is_off[:, :, idx_current]
        q_rank_ids = rank_ball[:, :, idx_current]

        q_role_emb = self.role_embedding(q_role_ids)  # [B, N, D_role]
        q_pos_emb = self.pos_embedding(q_pos_ids)  # [B, N, D_pos]
        q_side_emb = self.side_embedding(q_side_ids)  # [B, N, D_side]
        q_rank_emb = self.rank_embedding(q_rank_ids)  # [B, N, D_rank]

        identity_feats = torch.cat(
            [q_role_emb, q_pos_emb, q_side_emb, q_rank_emb], dim=-1
        )
        query_bias = self.query_identity_proj(identity_feats)

        # Base Mask: [1, 1, D] (学習可能なパラメータ)
        base_mask = self.mask_embedding.view(1, 1, self.embed_dim)

        # マスクにアイデンティティを加算: [B, N, D]
        # これにより、[MASK]トークンが「私はオフェンスのWRです」という情報を持つ
        player_specific_mask = base_mask + query_bias

        # 時間方向(Horizon)に拡張: [B, N, H, D]
        # unsqueeze(2) で H の次元を作成
        queries_expanded = player_specific_mask.unsqueeze(2).expand(
            -1, -1, self.horizon, -1
        )

        # Future Step Embedding (t+1, ..., t+H) を加算
        future_steps = torch.arange(self.horizon, device=x.device)  # [H]
        future_step_embeds = self.future_step_embedding(future_steps)  # [H, D]

        # [1, 1, H, D] にして加算
        final_queries = queries_expanded + future_step_embeds.view(
            1, 1, self.horizon, self.embed_dim
        )

        x[:, :, self.seq_len :, :] = final_queries

        # 3. Backbone Processing

        # --- Block 1 ---
        # Time (Temporal Conv)
        x_temporal = x.reshape(B * N, L, self.embed_dim)
        mask_temporal = temporal_input_mask.reshape(B * N, L)
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal)
        x = x_temporal.view(B, N, L, self.embed_dim)

        # Space (Transformer)
        x_spatial = x.permute(0, 2, 1, 3).reshape(B * L, N, self.embed_dim)
        mask_spatial = spatial_mask.repeat_interleave(L, dim=0)

        x_spatial = self.s_trans(
            x_spatial,
            bias=None,
            key_padding_mask=mask_spatial,
        )
        x = x_spatial.view(B, L, N, self.embed_dim)

        # --- Block 2 ---
        x = x.permute(0, 2, 1, 3)  # [B, N, L, D]
        x_temporal = x.reshape(B * N, L, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal)
        x = x_temporal.view(B, N, L, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * L, N, self.embed_dim)
        x_spatial = self.s_trans2(
            x_spatial,
            bias=None,
            key_padding_mask=mask_spatial,
        )
        x = x_spatial.view(B, L, N, self.embed_dim)

        x = x.permute(0, 2, 1, 3)  # [B, N, L, D]
        x_temporal = x.reshape(B * N, L, self.embed_dim)
        x_temporal = self.t_trans3(x_temporal, key_padding_mask=mask_temporal)
        x = x_temporal.view(B, N, L, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * L, N, self.embed_dim)
        x_spatial = self.s_trans3(
            x_spatial,
            bias=None,
            key_padding_mask=mask_spatial,
        )
        x = x_spatial.view(B, L, N, self.embed_dim)

        x = x.permute(0, 2, 1, 3)

        # 4. Auxiliary Heads
        # Only use history (seq_len) for auxiliary tasks
        target_features_hist = x[:, 0, : self.seq_len, :].reshape(
            B, self.seq_len * self.embed_dim
        )
        ball_dist = self.ball_distance_head(target_features_hist)

        # Coverage Head
        x_past = x[:, :, : self.seq_len, :].permute(0, 2, 1, 3)  # [B, T, N, D]
        x_cov = x_past.reshape(B * self.seq_len, N, self.embed_dim)
        mask_cov = spatial_mask.repeat_interleave(self.seq_len, dim=0)
        x_cov = self.coverage_head1(x_cov, bias=None, key_padding_mask=mask_cov)
        x_cov = x_cov.reshape(B, self.seq_len, N * self.embed_dim)
        coverage_pred = self.coverage_head2(x_cov)

        # 5. Main Prediction Heads (Future Only)
        x_target_future = x[:, 0, self.seq_len :, :]  # [B, H, D]
        x_target_future_conf = x[:, 0, self.seq_len :, :]  # [B, H, D]

        # Trajectory
        for k in range(self.n_txpcnn):
            x_res = x_target_future.clone()
            x_target_future = self.prelus[k](self.tpcnns[k](x_target_future))
            if k > 0:
                x_target_future = x_target_future + x_res
        deltas = self.head(x_target_future)  # [B, H, 2]

        # Confidence
        for k in range(self.n_txpcnn):
            x_res_conf = x_target_future_conf.clone()
            x_target_future_conf = self.prelus[k](self.tpcnns[k](x_target_future_conf))
            if k > 0:
                x_target_future_conf = x_target_future_conf + x_res_conf
        conf = self.conf_head(x_target_future_conf)

        return torch.cumsum(deltas, dim=1), conf, ball_dist, coverage_pred, None

    def _calculate_bias_mask(
        self,
        layer_idx: int,  # どの層（0, 1, 2）のバイアスか
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,  # B * T
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = [
                bias_head(xy_coords_reshaped) for bias_head in distance_biases_list
            ]
            final_bias_mask = torch.stack(all_dist_biases, dim=1)  # [BT, H, N, N]

        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = [
                bias_head(xy_coords_reshaped, orientations_reshaped)
                for bias_head in vision_biases_list
            ]
            vision_bias_mask = torch.stack(all_vision_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = [
                bias_head(side_ids_reshaped) for bias_head in offense_biases_list
            ]
            offense_bias_mask = torch.stack(all_offense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = [
                bias_head(side_ids_reshaped) for bias_head in defense_biases_list
            ]
            defense_bias_mask = torch.stack(all_defense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        all_oponent_biases = [
            bias_head(side_ids_reshaped)
            for bias_head in self.opponent_biases_layers[layer_idx]
        ]
        opponents_bias_mask = torch.stack(all_oponent_biases, dim=1)  # [BT, H, N, N]
        final_bias_mask = (
            final_bias_mask + opponents_bias_mask
            if final_bias_mask is not None
            else opponents_bias_mask
        )

        all_collision_biases = [
            bias_head(xy_coords_reshaped, vels)
            for bias_head in self.collision_biases_layers[layer_idx]
        ]
        collision_bias_mask = torch.stack(all_collision_biases, dim=1)
        final_bias_mask = (
            final_bias_mask + collision_bias_mask
            if final_bias_mask is not None
            else collision_bias_mask
        )

        if final_bias_mask is not None:
            # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask



class ST3(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        dropout: float = 0.1,
        temporal_ff_kernel_size: int = 3,
        player_kernel_size: int = 3,
        n_txpcnn: int = 5,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        self.n_txpcnn = n_txpcnn

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy
        self.field_embedding = FieldPositionEmbedding(embed_dim)

        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)
        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 2

        for _ in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                # --- Distance Bias ---
                if self.use_dist_bias and h in [0]:
                    dist_list.append(InverseDistanceBias(initial_scale=1.0))
                else:
                    dist_list.append(None)  # type: ignore

                # --- Vision Bias ---
                if self.use_vision_bias and h in [1]:
                    scale = self._get_squared_scale()
                    vision_list.append(VisionBias(initial_scale=1.0))
                else:
                    vision_list.append(None)  # type: ignore

                # --- Offense Bias ---
                if self.use_offense_bias and h in [2]:
                    scale = self._get_squared_scale()
                    offense_list.append(OffenseBias(offense_id=1, initial_scale=1.0))
                else:
                    offense_list.append(None)  # type: ignore

                # --- Defense Bias ---
                if self.use_defense_bias and h in [3]:
                    scale = self._get_squared_scale()
                    defense_list.append(DefenseBias(defense_id=0, initial_scale=1.0))
                else:
                    defense_list.append(None)  # type: ignore

                # --- Opponent Bias ---
                if h in [4]:
                    scale = self._get_squared_scale()
                    opponent_list.append(OpponentBias(initial_scale=1.0))

                if h in [5]:
                    scale = self._get_squared_scale()
                    collision_list.append(CollisionRiskBias(initial_scale=1.0))

            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans2 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.tpcnns = nn.ModuleList()
        self.tpcnns.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        self.head = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )
        self.tpcnns_conf = nn.ModuleList()
        self.tpcnns_conf.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns_conf.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus_conf.append(nn.PReLU())

        self.head_conf = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        self.ball_distance_head = nn.Linear(seq_len * self.embed_dim, 1)

        self.coverage_head1 = TransformerBlock(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r

    def _calculate_bias_mask(
        self,
        layer_idx: int,
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド (修正版)"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        # Noneの代わりに使用するゼロテンソルを事前に作成 (デバイスと型を合わせる)
        # Shape: [BT, N, N]
        zeros = torch.zeros(
            (BT, N, N), device=xy_coords_reshaped.device, dtype=xy_coords_reshaped.dtype
        )

        # --- Distance Bias ---
        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = []
            for bias_head in distance_biases_list:
                if bias_head is not None:
                    all_dist_biases.append(bias_head(xy_coords_reshaped))
                else:
                    all_dist_biases.append(zeros)

            # [BT, H, N, N]
            dist_mask = torch.stack(all_dist_biases, dim=1)
            final_bias_mask = dist_mask

        # --- Vision Bias ---
        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = []
            for bias_head in vision_biases_list:
                if bias_head is not None:
                    all_vision_biases.append(
                        bias_head(xy_coords_reshaped, orientations_reshaped)
                    )
                else:
                    all_vision_biases.append(zeros)

            vision_bias_mask = torch.stack(all_vision_biases, dim=1)

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        # --- Offense Bias ---
        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = []
            for bias_head in offense_biases_list:
                if bias_head is not None:
                    all_offense_biases.append(bias_head(side_ids_reshaped))
                else:
                    all_offense_biases.append(zeros)

            offense_bias_mask = torch.stack(all_offense_biases, dim=1)

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        # --- Defense Bias ---
        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = []
            for bias_head in defense_biases_list:
                if bias_head is not None:
                    all_defense_biases.append(bias_head(side_ids_reshaped))
                else:
                    all_defense_biases.append(zeros)

            defense_bias_mask = torch.stack(all_defense_biases, dim=1)

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        # --- Opponent Bias ---
        # Opponent Bias も同様に None チェックを入れる (初期化で None が入る可能性がある場合)
        # もし OpponentBias が必ず存在し None がないなら元のままで良いが、念のため安全策をとる
        opponent_biases_list = self.opponent_biases_layers[layer_idx]
        if opponent_biases_list is not None:
            all_opponent_biases = []
            for bias_head in opponent_biases_list:
                if bias_head is not None:
                    all_opponent_biases.append(bias_head(side_ids_reshaped))
                else:
                    all_opponent_biases.append(zeros)

            opponents_bias_mask = torch.stack(all_opponent_biases, dim=1)

            if final_bias_mask is None:
                final_bias_mask = opponents_bias_mask
            else:
                final_bias_mask = final_bias_mask + opponents_bias_mask

        # --- Collision Bias ---
        collision_biases_list = self.collision_biases_layers[layer_idx]
        if collision_biases_list is not None:
            all_collision_biases = []
            for bias_head in collision_biases_list:
                if bias_head is not None:
                    all_collision_biases.append(bias_head(xy_coords_reshaped, vels))
                else:
                    all_collision_biases.append(zeros)

            collision_bias_mask = torch.stack(all_collision_biases, dim=1)

            if final_bias_mask is None:
                final_bias_mask = collision_bias_mask
            else:
                final_bias_mask = final_bias_mask + collision_bias_mask

        # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
        if final_bias_mask is not None:
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, T, F_num]
        pos_ids: torch.Tensor,  # [B, N, T]
        role_ids: torch.Tensor,  # [B, N, T]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, T] (True=padded)
        is_off: torch.Tensor,
        rank_ball: torch.Tensor,
        orientations: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:

        B, N, T, F_num = x_num.shape
        BT = B * T
        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]
        field_feat = self.field_embedding(raw_x, raw_y)

        # 1. Embedding
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        # 2. Project & Norm/Dropout
        x = self.combined_embed(x_combined)  # [B, N, T, D_embed]

        x = x + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # --- 3層分のバイアスを個別に計算 ---
        final_bias_mask1 = self._calculate_bias_mask(
            0,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask2 = self._calculate_bias_mask(
            1,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )

        x_temporal = x.reshape(B * N, T, self.embed_dim)
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans(
            x_spatial,
            bias=final_bias_mask1,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans2(
            x_spatial,
            bias=final_bias_mask2,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        target_features = x[:, :, 0, :].reshape(B, T * self.embed_dim)

        ball_dist = self.ball_distance_head(target_features)

        x_coverage = x.reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_coverage = self.coverage_head1(
            x_coverage,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )
        x_coverage = x_coverage.view(B, T, N, self.embed_dim).reshape(
            B, T, N * self.embed_dim
        )
        coverage_pred = self.coverage_head2(x_coverage)

        x_conf = x.clone()
        for k in range(self.n_txpcnn):
            x_res_conf = x_conf.clone() if k > 0 else 0
            x_conf = self.prelus_conf[k](self.tpcnns_conf[k](x_conf))
            if k > 0:
                x_conf = x_conf + x_res_conf
        x_conf = x_conf.permute(0, 2, 1, 3)
        x_conf = self.head_conf(x_conf)
        x_conf = x_conf[:, 0, :, :]

        for k in range(self.n_txpcnn):
            x_res = x.clone() if k > 0 else 0
            x = self.prelus[k](self.tpcnns[k](x))
            if k > 0:
                x = x + x_res
        x = x.permute(0, 2, 1, 3)
        x = self.head(x)
        x = x[:, 0, :, :]

        return torch.cumsum(x, dim=1), x_conf, ball_dist, coverage_pred, None

class ST5(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        dropout: float = 0.1,
        temporal_ff_kernel_size: int = 3,
        player_kernel_size: int = 3,
        n_txpcnn: int = 5,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        self.n_txpcnn = n_txpcnn

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy
        self.field_embedding = FieldPositionEmbedding(embed_dim)

        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)
        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 2

        for layer_idx in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                dist_list.append(None)

                vision_list.append(None)

                offense_list.append(None)

                defense_list.append(None)

                opponent_list.append(None)
                collision_list.append(None)

            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans2 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.tpcnns = nn.ModuleList()
        self.tpcnns.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        self.head = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )
        self.tpcnns_conf = nn.ModuleList()
        self.tpcnns_conf.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns_conf.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus_conf.append(nn.PReLU())

        self.head_conf = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        self.ball_distance_head = nn.Linear(seq_len * self.embed_dim, 1)

        self.coverage_head1 = TransformerBlock(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r

    def _calculate_bias_mask(
        self,
        layer_idx: int,  # どの層（0, 1, 2）のバイアスか
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,  # B * T
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = [
                bias_head(xy_coords_reshaped) for bias_head in distance_biases_list
            ]
            final_bias_mask = torch.stack(all_dist_biases, dim=1)  # [BT, H, N, N]

        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = [
                bias_head(xy_coords_reshaped, orientations_reshaped)
                for bias_head in vision_biases_list
            ]
            vision_bias_mask = torch.stack(all_vision_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = [
                bias_head(side_ids_reshaped) for bias_head in offense_biases_list
            ]
            offense_bias_mask = torch.stack(all_offense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = [
                bias_head(side_ids_reshaped) for bias_head in defense_biases_list
            ]
            defense_bias_mask = torch.stack(all_defense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        all_oponent_biases = [
            bias_head(side_ids_reshaped)
            for bias_head in self.opponent_biases_layers[layer_idx]
        ]
        opponents_bias_mask = torch.stack(all_oponent_biases, dim=1)  # [BT, H, N, N]
        final_bias_mask = (
            final_bias_mask + opponents_bias_mask
            if final_bias_mask is not None
            else opponents_bias_mask
        )

        all_collision_biases = [
            bias_head(xy_coords_reshaped, vels)
            for bias_head in self.collision_biases_layers[layer_idx]
        ]
        collision_bias_mask = torch.stack(all_collision_biases, dim=1)
        final_bias_mask = (
            final_bias_mask + collision_bias_mask
            if final_bias_mask is not None
            else collision_bias_mask
        )

        if final_bias_mask is not None:
            # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, T, F_num]
        pos_ids: torch.Tensor,  # [B, N, T]
        role_ids: torch.Tensor,  # [B, N, T]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, T] (True=padded)
        is_off: torch.Tensor,
        rank_ball: torch.Tensor,
        orientations: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:

        B, N, T, F_num = x_num.shape
        BT = B * T
        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]
        field_feat = self.field_embedding(raw_x, raw_y)

        # 1. Embedding
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        # 2. Project & Norm/Dropout
        x = self.combined_embed(x_combined)  # [B, N, T, D_embed]

        x = x + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # # --- 3層分のバイアスを個別に計算 ---
        # final_bias_mask1 = self._calculate_bias_mask(
        #     0,
        #     xy_coords_reshaped,
        #     vels_reshaped,
        #     orientations_reshaped,
        #     side_ids_reshaped,
        #     BT,
        #     N,
        # )
        # final_bias_mask2 = self._calculate_bias_mask(
        #     1,
        #     xy_coords_reshaped,
        #     vels_reshaped,
        #     orientations_reshaped,
        #     side_ids_reshaped,
        #     BT,
        #     N,
        # )

        x_temporal = x.reshape(B * N, T, self.embed_dim)
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans(
            x_spatial,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans2(
            x_spatial,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        target_features = x[:, :, 0, :].reshape(B, T * self.embed_dim)

        ball_dist = self.ball_distance_head(target_features)

        x_coverage = x.reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_coverage = self.coverage_head1(
            x_coverage,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )
        x_coverage = x_coverage.view(B, T, N, self.embed_dim).reshape(
            B, T, N * self.embed_dim
        )
        coverage_pred = self.coverage_head2(x_coverage)

        x_conf = x.clone()
        for k in range(self.n_txpcnn):
            x_res_conf = x_conf.clone() if k > 0 else 0
            x_conf = self.prelus_conf[k](self.tpcnns_conf[k](x_conf))
            if k > 0:
                x_conf = x_conf + x_res_conf
        x_conf = x_conf.permute(0, 2, 1, 3)
        x_conf = self.head_conf(x_conf)
        x_conf = x_conf[:, 0, :, :]

        for k in range(self.n_txpcnn):
            x_res = x.clone() if k > 0 else 0
            x = self.prelus[k](self.tpcnns[k](x))
            if k > 0:
                x = x + x_res
        x = x.permute(0, 2, 1, 3)
        x = self.head(x)
        x = x[:, 0, :, :]

        return torch.cumsum(x, dim=1), x_conf, ball_dist, coverage_pred, None
        
class ST6(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int,
        horizon: int,
        n_heads: int,
        mlp_hidden_dim: int,
        n_res_blocks: int,
        dropout: float = 0.1,
        temporal_ff_kernel_size: int = 3,
        player_kernel_size: int = 3,
        n_txpcnn: int = 5,
        use_rope: bool = False,
        use_dist_bias: bool = False,
        use_vision_bias: bool = False,
        use_offense_bias: bool = False,
        use_defense_bias: bool = False,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.max_n_players = max_n_players
        self.seq_len = seq_len
        self.horizon = horizon
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.use_rope = use_rope
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias

        self.n_txpcnn = n_txpcnn

        if normalization_mean is not None and normalization_std is not None:
            # [F_num] の形状でバッファとして登録 (学習はしないがGPUに転送される)
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            # デフォルトは恒等変換 (変換なし)
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x = idx_x
        self.idx_y = idx_y
        self.idx_vx = idx_vx
        self.idx_vy = idx_vy
        self.field_embedding = FieldPositionEmbedding(embed_dim)

        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)
        combined_input_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_input_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(0.0)

        self.distance_biases_layers = nn.ModuleList()
        self.vision_biases_layers = nn.ModuleList()
        self.offense_biases_layers = nn.ModuleList()
        self.defense_biases_layers = nn.ModuleList()
        self.opponent_biases_layers = nn.ModuleList()
        self.collision_biases_layers = nn.ModuleList()

        n_spatial_layers = 2

        for layer_idx in range(n_spatial_layers):

            # 各レイヤーごとに、ヘッド分のモジュールを格納するリストを用意
            dist_list = nn.ModuleList()
            vision_list = nn.ModuleList()
            offense_list = nn.ModuleList()
            defense_list = nn.ModuleList()
            opponent_list = nn.ModuleList()
            collision_list = nn.ModuleList()

            # 3. ヘッドごとのループ (Inner Loop)
            for h in range(self.n_heads):

                # --- Distance Bias ---
                if self.use_dist_bias:
                    scale = self._get_squared_scale()
                    dist_list.append(InverseDistanceBias(initial_scale=scale))
                else:
                    dist_list.append(None)  # type: ignore

                # --- Vision Bias ---
                if self.use_vision_bias:
                    scale = self._get_squared_scale()

                    init_dist = random.uniform(5.0, 30.0)
                    
                    init_fov = random.uniform(30.0, 90.0)

                    vision_list.append(
                        VisionBias(
                            initial_scale=scale,
                            max_distance=init_dist,
                            fov_degrees=init_fov,
                        )
                    )
                else:
                    vision_list.append(None)  # type: ignore

                # --- Offense Bias ---
                if self.use_offense_bias:
                    scale = self._get_squared_scale()
                    offense_list.append(OffenseBias(offense_id=1, initial_scale=scale))
                else:
                    offense_list.append(None)  # type: ignore

                # --- Defense Bias ---
                if self.use_defense_bias:
                    scale = self._get_squared_scale()
                    defense_list.append(DefenseBias(defense_id=0, initial_scale=scale))
                else:
                    defense_list.append(None)  # type: ignore

                # --- Opponent Bias ---
                scale = self._get_squared_scale()
                opponent_list.append(OpponentBias(initial_scale=scale))

                scale = self._get_squared_scale()
                col_bias_mod = CollisionRiskBias(initial_scale=scale)
                with torch.no_grad():
                    if layer_idx == 0:
                        # Layer 0: Long-term / Broad (大局的)
                        init_ttca = 3.5  # 秒
                        init_dca = 2.0  # ヤード
                        init_bearing = np.pi / 2  # 90度くらい (広角)
                    else:
                        # Layer 1: Short-term / Focused (局所的)
                        init_ttca = 1.0  # 秒
                        init_dca = 0.75  # ヤード
                        init_bearing = np.pi / 4  # 45度くらい (狭角)

                    col_bias_mod.log_sigma_ttca.fill_(np.log(init_ttca))
                    col_bias_mod.log_sigma_dca.fill_(np.log(init_dca))
                    col_bias_mod.log_sigma_bearing.fill_(np.log(init_bearing))

                collision_list.append(col_bias_mod)


            self.distance_biases_layers.append(dist_list)
            self.vision_biases_layers.append(vision_list)
            self.offense_biases_layers.append(offense_list)
            self.defense_biases_layers.append(defense_list)
            self.opponent_biases_layers.append(opponent_list)
            self.collision_biases_layers.append(collision_list)

        self.t_trans = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.t_trans2 = TemporalConvBlock(
            embed_dim,
            n_heads,
            embed_dim * 4,
            dropout,
            kernel_size=temporal_ff_kernel_size,
            RoPE=use_rope,
            ECA=False,
        )
        self.s_trans2 = TransformerBlock(
            embed_dim=embed_dim,
            n_heads=n_heads,
            ff_dim=embed_dim * 4,
            dropout=dropout,
        )

        self.tpcnns = nn.ModuleList()
        self.tpcnns.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        self.head = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )
        self.tpcnns_conf = nn.ModuleList()
        self.tpcnns_conf.append(
            nn.Conv2d(
                in_channels=seq_len,
                out_channels=horizon,
                kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                padding=(
                    (player_kernel_size - 1) // 2,
                    (temporal_ff_kernel_size - 1) // 2,
                ),
            )
        )
        for j in range(1, self.n_txpcnn):
            self.tpcnns_conf.append(
                nn.Conv2d(
                    in_channels=horizon,
                    out_channels=horizon,
                    kernel_size=(player_kernel_size, temporal_ff_kernel_size),
                    padding=(
                        (player_kernel_size - 1) // 2,
                        (temporal_ff_kernel_size - 1) // 2,
                    ),
                )
            )

        self.prelus_conf = nn.ModuleList()
        for j in range(self.n_txpcnn):
            self.prelus_conf.append(nn.PReLU())

        self.head_conf = ResidualMLPHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=2,
            n_res_blocks=n_res_blocks,
            dropout=dropout,
        )

        self.ball_distance_head = nn.Linear(seq_len * self.embed_dim, 1)

        self.coverage_head1 = TransformerBlock(
            embed_dim, n_heads=n_heads, ff_dim=embed_dim * 4, dropout=dropout
        )
        self.coverage_head2 = nn.Linear(max_n_players * embed_dim, 11)

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r

    def _calculate_bias_mask(
        self,
        layer_idx: int,  # どの層（0, 1, 2）のバイアスか
        xy_coords_reshaped: torch.Tensor,
        vels: torch.Tensor,
        orientations_reshaped: torch.Tensor,
        side_ids_reshaped: torch.Tensor,
        BT: int,  # B * T
        N: int,
    ) -> Optional[torch.Tensor]:
        """指定された層のバイアスマスクを計算するヘルパーメソッド"""

        final_bias_mask = None

        distance_biases_list = self.distance_biases_layers[layer_idx]
        vision_biases_list = self.vision_biases_layers[layer_idx]
        offense_biases_list = self.offense_biases_layers[layer_idx]
        defense_biases_list = self.defense_biases_layers[layer_idx]

        if self.use_dist_bias and distance_biases_list is not None:
            all_dist_biases = [
                bias_head(xy_coords_reshaped) for bias_head in distance_biases_list
            ]
            final_bias_mask = torch.stack(all_dist_biases, dim=1)  # [BT, H, N, N]

        if self.use_vision_bias and vision_biases_list is not None:
            all_vision_biases = [
                bias_head(xy_coords_reshaped, orientations_reshaped)
                for bias_head in vision_biases_list
            ]
            vision_bias_mask = torch.stack(all_vision_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = vision_bias_mask
            else:
                final_bias_mask = final_bias_mask + vision_bias_mask

        if self.use_offense_bias and offense_biases_list is not None:
            all_offense_biases = [
                bias_head(side_ids_reshaped) for bias_head in offense_biases_list
            ]
            offense_bias_mask = torch.stack(all_offense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = offense_bias_mask
            else:
                final_bias_mask = final_bias_mask + offense_bias_mask

        if self.use_defense_bias and defense_biases_list is not None:
            all_defense_biases = [
                bias_head(side_ids_reshaped) for bias_head in defense_biases_list
            ]
            defense_bias_mask = torch.stack(all_defense_biases, dim=1)  # [BT, H, N, N]

            if final_bias_mask is None:
                final_bias_mask = defense_bias_mask
            else:
                final_bias_mask = final_bias_mask + defense_bias_mask

        all_oponent_biases = [
            bias_head(side_ids_reshaped)
            for bias_head in self.opponent_biases_layers[layer_idx]
        ]
        opponents_bias_mask = torch.stack(all_oponent_biases, dim=1)  # [BT, H, N, N]
        final_bias_mask = (
            final_bias_mask + opponents_bias_mask
            if final_bias_mask is not None
            else opponents_bias_mask
        )

        all_collision_biases = [
            bias_head(xy_coords_reshaped, vels)
            for bias_head in self.collision_biases_layers[layer_idx]
        ]
        collision_bias_mask = torch.stack(all_collision_biases, dim=1)
        final_bias_mask = (
            final_bias_mask + collision_bias_mask
            if final_bias_mask is not None
            else collision_bias_mask
        )

        if final_bias_mask is not None:
            # Reshape for multi-head attention bias: [BT, H, N, N] -> [BT*H, N, N]
            final_bias_mask = final_bias_mask.reshape(BT * self.n_heads, N, N)

        return final_bias_mask

    def forward(
        self,
        x_num: torch.Tensor,  # [B, N, T, F_num]
        pos_ids: torch.Tensor,  # [B, N, T]
        role_ids: torch.Tensor,  # [B, N, T]
        spatial_mask: torch.Tensor,  # [B, N] (True=padded)
        temporal_input_mask: torch.Tensor,  # [B, N, T] (True=padded)
        is_off: torch.Tensor,
        rank_ball: torch.Tensor,
        orientations: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:

        B, N, T, F_num = x_num.shape
        BT = B * T
        x_raw = x_num * self.norm_std + self.norm_mean
        raw_x = x_raw[..., self.idx_x]
        raw_y = x_raw[..., self.idx_y]
        raw_vx = x_raw[..., self.idx_vx]
        raw_vy = x_raw[..., self.idx_vy]
        field_feat = self.field_embedding(raw_x, raw_y)

        # 1. Embedding
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )

        # 2. Project & Norm/Dropout
        x = self.combined_embed(x_combined)  # [B, N, T, D_embed]

        x = x + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)

        xy_coords = torch.stack([raw_x, raw_y], dim=-1)  # [B, N, T, 2]
        vels = torch.stack([raw_vx, raw_vy], dim=-1)  # [B, N, T, 2]
        xy_coords_reshaped = xy_coords.permute(0, 2, 1, 3).reshape(BT, N, 2)
        vels_reshaped = vels.permute(0, 2, 1, 3).reshape(BT, N, 2)
        orientations_reshaped = orientations.permute(0, 2, 1).reshape(BT, N)
        side_ids_permuted = is_off.permute(0, 2, 1)  # -> [B, T, N]
        side_ids_reshaped = side_ids_permuted.reshape(BT, N)  # -> [BT, N]

        # --- 3層分のバイアスを個別に計算 ---
        final_bias_mask1 = self._calculate_bias_mask(
            0,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )
        final_bias_mask2 = self._calculate_bias_mask(
            1,
            xy_coords_reshaped,
            vels_reshaped,
            orientations_reshaped,
            side_ids_reshaped,
            BT,
            N,
        )

        x_temporal = x.reshape(B * N, T, self.embed_dim)
        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = self.t_trans(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans(
            x_spatial,
            bias=final_bias_mask1,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        mask_temporal_reshaped = temporal_input_mask.reshape(B * N, T).clone()
        x_temporal = x.permute(0, 2, 1, 3).reshape(B * N, T, self.embed_dim)
        x_temporal = self.t_trans2(x_temporal, key_padding_mask=mask_temporal_reshaped)
        x = x_temporal.view(B, N, T, self.embed_dim)

        x_spatial = x.permute(0, 2, 1, 3).reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()

        x_spatial = self.s_trans2(
            x_spatial,
            bias=final_bias_mask2,
            key_padding_mask=mask_spatial_reshaped,
        )

        x = x_spatial.view(B, T, N, self.embed_dim)

        target_features = x[:, :, 0, :].reshape(B, T * self.embed_dim)

        ball_dist = self.ball_distance_head(target_features)

        x_coverage = x.reshape(B * T, N, self.embed_dim)
        mask_spatial_reshaped = spatial_mask.repeat_interleave(T, dim=0).clone()
        x_coverage = self.coverage_head1(
            x_coverage,
            bias=None,
            key_padding_mask=mask_spatial_reshaped,
        )
        x_coverage = x_coverage.view(B, T, N, self.embed_dim).reshape(
            B, T, N * self.embed_dim
        )
        coverage_pred = self.coverage_head2(x_coverage)

        x_conf = x.clone()
        for k in range(self.n_txpcnn):
            x_res_conf = x_conf.clone() if k > 0 else 0
            x_conf = self.prelus_conf[k](self.tpcnns_conf[k](x_conf))
            if k > 0:
                x_conf = x_conf + x_res_conf
        x_conf = x_conf.permute(0, 2, 1, 3)
        x_conf = self.head_conf(x_conf)
        x_conf = x_conf[:, 0, :, :]

        for k in range(self.n_txpcnn):
            x_res = x.clone() if k > 0 else 0
            x = self.prelus[k](self.tpcnns[k](x))
            if k > 0:
                x = x + x_res
        x = x.permute(0, 2, 1, 3)
        x = self.head(x)
        x = x[:, 0, :, :]

        return torch.cumsum(x, dim=1), x_conf, ball_dist, coverage_pred, None



class TemporalChannelConv1d(nn.Module):
    def __init__(self, seq_len, embed_dim, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=seq_len,
            out_channels=seq_len,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
        )
        self.act = nn.PReLU()
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: [B, N, T, D]
        B, N, T, D = x.shape

        # [B*N, T, D] -> Conv1d(over D)
        x_in = x.reshape(B * N, T, D)

        # Residual用に保存
        res = x_in

        x_out = self.conv(x_in)  # [BN, T, D]
        x_out = self.act(x_out)
        x_out = self.dropout(x_out)

        if mask is not None:
            # mask: [B, N, T, 1] -> [BN, T, 1]
            mask_flat = mask.reshape(B * N, T, 1)
            x_out = x_out * mask_flat

        x_out = x_out + res
        x_out = self.norm(x_out)

        # 念のため最後も消す
        if mask is not None:
            x_out = x_out * mask_flat

        x_out = x_out.view(B, N, T, D)

        return x_out


class SafeTransformerBlock(nn.Module):
    """
    A standard Transformer Encoder Block (Pre-Norm) for SPATIAL attention
    with NaN safety checks.
    """

    def __init__(self, embed_dim: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        # User provided SwiGLU usage
        self.ff = SwiGLU_FFN(
            in_dim=embed_dim, hidden_dim=ff_dim, out_dim=embed_dim, dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x shape: [Batch, SeqLen, Dim]

        # 1. Pre-Norm
        x_norm = self.norm1(x)

        # [Safety] 入力時点でNaNがあれば除去 (念のため)
        if torch.isnan(x_norm).any():
            x_norm = torch.nan_to_num(x_norm, nan=0.0)

        # [Safety] BiasにNaNがあれば除去
        if bias is not None and torch.isnan(bias).any():
            bias = torch.nan_to_num(bias, nan=0.0)

        # 2. Attention
        attn_output, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=bias,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            average_attn_weights=False,
        )

        # [Safety] ★重要★
        # 全てマスクされた行のSoftmax結果がNaNになるのを防ぐ
        if torch.isnan(attn_output).any():
            attn_output = torch.nan_to_num(attn_output, nan=0.0)

        x = x + self.dropout(attn_output)  # Add & Norm (Residual)

        # 3. FFN
        x_norm2 = self.norm2(x)
        ff_output = self.ff(x_norm2)

        # [Safety] FFNの出力チェック
        if torch.isnan(ff_output).any():
            ff_output = torch.nan_to_num(ff_output, nan=0.0)

        x = x + self.dropout(ff_output)  # Add & Norm (Residual)

        return x


class HighResBlock(nn.Module):
    """
    For T=16, 32
    Structure: S_Trans -> TXPCNN -> S_Trans -> TXPCNN (Interleaved)
    """

    def __init__(self, seq_len, embed_dim, n_heads, dropout=0.1):
        super().__init__()
        # Block 1
        self.s_trans1 = SafeTransformerBlock(embed_dim, n_heads, embed_dim * 4, dropout)
        self.txpcnn1 = TemporalChannelConv1d(
            seq_len, embed_dim, kernel_size=3, dropout=dropout
        )

        # Block 2
        self.s_trans2 = SafeTransformerBlock(embed_dim, n_heads, embed_dim * 4, dropout)
        self.txpcnn2 = TemporalChannelConv1d(
            seq_len, embed_dim, kernel_size=3, dropout=dropout
        )

    def forward(self, x, spatial_bias, spatial_mask, temporal_mask_float):
        # x: [B, N, T, D]
        B, N, T, D = x.shape
        BT = B * T

        # マスクの準備 (Spatial用)
        # spatial_mask: [B, N] -> [B*T, N]
        sp_mask_ex = spatial_mask.repeat_interleave(T, dim=0)

        # --- Round 1 ---

        # 1. Spatial Trans 1
        x_sp = x.permute(0, 2, 1, 3).reshape(BT, N, D)
        x_sp = self.s_trans1(x_sp, bias=spatial_bias, key_padding_mask=sp_mask_ex)
        x = x_sp.view(B, T, N, D).permute(0, 2, 1, 3)  # -> [B, N, T, D]
        x = x * temporal_mask_float  # Clean

        # 2. TXPCNN 1
        x = self.txpcnn1(x, mask=temporal_mask_float)

        # --- Round 2 ---

        # 3. Spatial Trans 2
        x_sp = x.permute(0, 2, 1, 3).reshape(BT, N, D)
        x_sp = self.s_trans2(x_sp, bias=spatial_bias, key_padding_mask=sp_mask_ex)
        x = x_sp.view(B, T, N, D).permute(0, 2, 1, 3)  # -> [B, N, T, D]
        x = x * temporal_mask_float  # Clean

        # 4. TXPCNN 2
        x = self.txpcnn2(x, mask=temporal_mask_float)

        return x


class LowResBlock(nn.Module):
    """
    For T=4, 8
    Structure: S -> T -> S -> T (Transformer Layers)
    """

    def __init__(self, embed_dim, n_heads, dropout=0.1):
        super().__init__()
        # Block 1
        self.s_trans1 = SafeTransformerBlock(embed_dim, n_heads, embed_dim * 4, dropout)
        self.t_trans1 = TransformerBlock(
            embed_dim, n_heads, embed_dim * 4, dropout
        )  # Temporal Trans

        # Block 2
        self.s_trans2 = SafeTransformerBlock(embed_dim, n_heads, embed_dim * 4, dropout)
        self.t_trans2 = TransformerBlock(embed_dim, n_heads, embed_dim * 4, dropout)

    def forward(
        self, x, spatial_bias, spatial_mask, temporal_mask_float, temporal_key_mask
    ):
        # x: [B, N, T, D]
        B, N, T, D = x.shape
        BT = B * T
        BN = B * N

        # --- Round 1 ---
        # Spatial
        x_sp = x.permute(0, 2, 1, 3).reshape(BT, N, D)
        sp_mask_ex = spatial_mask.repeat_interleave(T, dim=0)
        x_sp = self.s_trans1(x_sp, bias=spatial_bias, key_padding_mask=sp_mask_ex)
        x = x_sp.view(B, T, N, D).permute(0, 2, 1, 3)
        x = x * temporal_mask_float

        # Temporal
        x_tm = x.reshape(BN, T, D)
        # temporal_key_mask: [B, N, T] -> [B*N, T]
        tm_mask_ex = temporal_key_mask.reshape(BN, T)
        x_tm = self.t_trans1(x_tm, bias=None, key_padding_mask=tm_mask_ex)
        x = x_tm.view(B, N, T, D)
        x = x * temporal_mask_float

        # --- Round 2 ---
        # Spatial
        x_sp = x.permute(0, 2, 1, 3).reshape(BT, N, D)
        x_sp = self.s_trans2(x_sp, bias=spatial_bias, key_padding_mask=sp_mask_ex)
        x = x_sp.view(B, T, N, D).permute(0, 2, 1, 3)
        x = x * temporal_mask_float

        # Temporal
        x_tm = x.reshape(BN, T, D)
        x_tm = self.t_trans2(x_tm, bias=None, key_padding_mask=tm_mask_ex)
        x = x_tm.view(B, N, T, D)
        x = x * temporal_mask_float

        return x


class ResidualTXPCNN(nn.Module):
    """
    TXPCNN Head with Residual Connections
    Layer 1: Conv2d(seq_len -> horizon)
    Layer 2-4: Conv2d(horizon -> horizon) + Residual
    """

    def __init__(
        self, in_channels, out_channels, n_layers=4, kernel_size=(3, 3), padding=(1, 1)
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.prelus = nn.ModuleList()

        # Layer 1: Change channel dimension (No Residual)
        self.layers.append(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        )
        self.prelus.append(nn.PReLU())

        # Layer 2 to N: Keep dimension (With Residual)
        for _ in range(n_layers - 1):
            self.layers.append(
                nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
            )
            self.prelus.append(nn.PReLU())

    def forward(self, x):

        # Layer 1
        x = self.layers[0](x)
        x = self.prelus[0](x)

        # Layer 2+
        for i in range(1, len(self.layers)):
            res = x
            x = self.layers[i](x)
            x = self.prelus[i](x)

            x = x + res

        return x


# ==========================================
# Main UNet Model
# ==========================================


class ST_Unet(nn.Module):
    def __init__(
        self,
        n_numerical_features: int,
        n_positions: int,
        n_roles: int,
        n_sides: int,
        n_ranks: int,
        pos_embed_dim: int,
        role_embed_dim: int,
        side_embed_dim: int,
        rank_embed_dim: int,
        embed_dim: int,
        max_n_players: int,
        seq_len: int = 32,
        horizon: int = 12,
        n_heads: int = 4,
        mlp_hidden_dim: int = 256,
        n_res_blocks: int = 2,
        dropout: float = 0.1,
        # Options
        use_dist_bias: bool = True,
        use_vision_bias: bool = True,
        use_offense_bias: bool = True,
        use_defense_bias: bool = True,
        normalization_mean: Optional[np.ndarray] = None,
        normalization_std: Optional[np.ndarray] = None,
        idx_x: int = 0,
        idx_y: int = 1,
        idx_vx: int = 2,
        idx_vy: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads

        # --- Normalization & Embedding (省略なし) ---
        if normalization_mean is not None:
            self.register_buffer(
                "norm_mean", torch.tensor(normalization_mean, dtype=torch.float32)
            )
            self.register_buffer(
                "norm_std", torch.tensor(normalization_std, dtype=torch.float32)
            )
        else:
            self.register_buffer("norm_mean", torch.zeros(n_numerical_features))
            self.register_buffer("norm_std", torch.ones(n_numerical_features))
        self.idx_x, self.idx_y, self.idx_vx, self.idx_vy = idx_x, idx_y, idx_vx, idx_vy

        self.field_embedding = FieldPositionEmbedding(embed_dim)
        self.position_embedding = nn.Embedding(n_positions, pos_embed_dim)
        self.role_embedding = nn.Embedding(n_roles, role_embed_dim)
        self.side_embedding = nn.Embedding(n_sides, side_embed_dim)
        self.rank_embedding = nn.Embedding(n_ranks, rank_embed_dim)

        combined_dim = (
            n_numerical_features
            + pos_embed_dim
            + role_embed_dim
            + side_embed_dim
            + rank_embed_dim
        )
        self.combined_embed = nn.Linear(combined_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(dropout)

        # Bias Generators
        self.use_dist_bias = use_dist_bias
        self.use_vision_bias = use_vision_bias
        self.use_offense_bias = use_offense_bias
        self.use_defense_bias = use_defense_bias
        self.bias_generators = nn.ModuleList()
        for _ in range(n_heads):
            scale1 = self._get_squared_scale()
            scale2 = self._get_squared_scale()
            scale3 = self._get_squared_scale()
            scale4 = self._get_squared_scale()
            scale5 = self._get_squared_scale()
            scale6 = self._get_squared_scale()
            self.bias_generators.append(
                nn.ModuleDict(
                    {
                        "dist": (
                            LearnableDistanceBias(initial_scale=scale1)
                            if use_dist_bias
                            else None
                        ),
                        "vision": (
                            LearnableVisionBias(initial_scale=scale2)
                            if use_vision_bias
                            else None
                        ),
                        "offense": (
                            OffenseBias(offense_id=1, initial_scale=scale3)
                            if use_offense_bias
                            else None
                        ),
                        "defense": (
                            DefenseBias(defense_id=0, initial_scale=scale4)
                            if use_defense_bias
                            else None
                        ),
                        "opponent": OpponentBias(initial_scale=scale5),
                        "collision": CollisionRiskBias(initial_scale=scale6),
                    }
                )
            )

        # ==================== U-Net Structure ====================
        # L1: T=32
        self.enc1_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )
        self.down1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        # L2: T=16
        self.enc2_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )
        self.down2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        # L3: T=8
        self.enc3_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )
        self.down3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        # Bot: T=4
        self.bot_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )

        # Up L3: T=4 -> 8
        self.up3 = nn.ConvTranspose1d(
            embed_dim, embed_dim, kernel_size=4, stride=2, padding=1
        )
        self.fusion3 = nn.Linear(embed_dim * 2, embed_dim)
        self.dec3_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )

        # Up L2: T=8 -> 16
        self.up2 = nn.ConvTranspose1d(
            embed_dim, embed_dim, kernel_size=4, stride=2, padding=1
        )
        self.fusion2 = nn.Linear(embed_dim * 2, embed_dim)
        self.dec2_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )

        # Up L1: T=16 -> 32
        self.up1 = nn.ConvTranspose1d(
            embed_dim, embed_dim, kernel_size=4, stride=2, padding=1
        )
        self.fusion1 = nn.Linear(embed_dim * 2, embed_dim)
        self.dec1_block = LowResBlock(
            embed_dim=embed_dim, n_heads=n_heads, dropout=dropout
        )

        # ==================== OUTPUT HEADS ====================

        # 1. Trajectory Head (Residual TXPCNN + MLP)
        self.traj_txpcnn = ResidualTXPCNN(
            in_channels=32,
            out_channels=horizon,
            n_layers=4,
            kernel_size=(3, 3),
            padding=(1, 1),
        )
        self.traj_mlp = ResidualMLPHead(
            embed_dim, mlp_hidden_dim, 2, n_res_blocks, dropout
        )

        # 2. Confidence Head (Residual TXPCNN + MLP)
        self.conf_txpcnn = ResidualTXPCNN(
            in_channels=32,
            out_channels=horizon,
            n_layers=4,
            kernel_size=(3, 3),
            padding=(1, 1),
        )
        self.conf_mlp = ResidualMLPHead(
            embed_dim, mlp_hidden_dim, 2, n_res_blocks, dropout
        )

    def _calculate_bias_mask(self, xy, vels, ori, side, BT, N):
        final_mask = None
        for h, generators in enumerate(self.bias_generators):
            mask_h = None
            if self.use_dist_bias and generators["dist"]:
                m = generators["dist"](xy)
                mask_h = m if mask_h is None else mask_h + m
            if self.use_vision_bias and generators["vision"]:
                m = generators["vision"](xy, ori)
                mask_h = m if mask_h is None else mask_h + m
            if self.use_offense_bias and generators["offense"]:
                m = generators["offense"](side)
                mask_h = m if mask_h is None else mask_h + m
            if self.use_defense_bias and generators["defense"]:
                m = generators["defense"](side)
                mask_h = m if mask_h is None else mask_h + m
            if generators["opponent"]:
                m = generators["opponent"](side)
                mask_h = m if mask_h is None else mask_h + m
            if generators["collision"]:
                m = generators["collision"](xy, vels)
                mask_h = m if mask_h is None else mask_h + m

            if final_mask is None:
                final_mask = mask_h.unsqueeze(1)
            else:
                final_mask = torch.cat([final_mask, mask_h.unsqueeze(1)], dim=1)

        if final_mask is not None:
            final_mask = final_mask.reshape(BT * self.n_heads, N, N)
        return final_mask

    def _temporal_conv(self, layer, x):
        # [B, N, T, D] -> [BN, D, T] -> Conv1d -> [B, N, T', D]
        B, N, T, D = x.shape
        x_in = x.reshape(B * N, T, D).permute(0, 2, 1)
        x_out = layer(x_in)
        x_out = x_out.permute(0, 2, 1).view(B, N, -1, D)
        return x_out

    def _get_squared_scale(self):
        """
        0.0 ~ 1.0 の一様乱数を二乗して返す。
        分布は 0 付近に偏り、平均は約 0.33 になる。
        「基本は弱く、たまに強い」状態を作る。
        """
        r = random.random()  # 0.0 ~ 1.0
        return r * r * r

    def forward(
        self,
        x_num,
        pos_ids,
        role_ids,
        spatial_mask,
        temporal_input_mask,
        is_off,
        rank_ball,
        orientations,
    ):
        # --- デバッグ用ヘルパー関数 ---
        def _check(tensor, name):
            if torch.isnan(tensor).any():
                print(f"🚨 [NaN FOUND] at {name} | Max: {tensor.max().item()} | Min: {tensor.min().item()}")
                return True
            if torch.isinf(tensor).any():
                print(f"⚠️ [Inf FOUND] at {name} | Max: {tensor.max().item()} | Min: {tensor.min().item()}")
                return True
            return False
        # ---------------------------

        B, N, T_orig, F_num = x_num.shape
        # Input T must be 32

        # 1. Embeddings & Mask Prep
        x_raw = x_num * self.norm_std + self.norm_mean
        _check(x_raw, "Input Normalization") # 入力時点でNaNがないかチェック

        raw_x, raw_y = x_raw[..., self.idx_x], x_raw[..., self.idx_y]
        raw_vx, raw_vy = x_raw[..., self.idx_vx], x_raw[..., self.idx_vy]

        field_feat = self.field_embedding(raw_x, raw_y)
        pos_embed = self.position_embedding(pos_ids)
        role_embed = self.role_embedding(role_ids)
        side_embed = self.side_embedding(is_off)
        rank_embed = self.rank_embedding(rank_ball)
        x_combined = torch.cat(
            [x_num, pos_embed, role_embed, side_embed, rank_embed], dim=-1
        )
        x = self.combined_embed(x_combined) + field_feat
        x = self.input_norm(x)
        x = self.input_dropout(x)
        
        if _check(x, "After Embeddings"): return torch.zeros(B, 32, 2, device=x.device), torch.zeros(B, 32, 2, device=x.device), None, None, None

        mask_float = (~temporal_input_mask).float().unsqueeze(-1)  # [B, N, 32, 1]
        x = x * mask_float  # Init Clean

        # Prepare Full inputs for bias slicing
        xy_full = torch.stack([raw_x, raw_y], dim=-1)
        vels_full = torch.stack([raw_vx, raw_vy], dim=-1)
        ori_full, side_full = orientations, is_off

        # ==================== ENCODER ====================

        # --- L1 (T=32) ---
        BT = B * 32
        bias1 = self._calculate_bias_mask(
            xy_full.permute(0, 2, 1, 3).reshape(BT, N, 2),
            vels_full.permute(0, 2, 1, 3).reshape(BT, N, 2),
            ori_full.permute(0, 2, 1).reshape(BT, N),
            side_full.permute(0, 2, 1).reshape(BT, N),
            BT,
            N,
        )
        key_mask_32 = mask_float.squeeze(-1) == 0.0
        x1 = self.enc1_block(x, bias1, spatial_mask, mask_float, key_mask_32)
        _check(x1, "Encoder Block 1 Output")

        x = self._temporal_conv(self.down1, x1)
        _check(x, "Encoder 1 Downsample")

        mask_16 = nn.functional.max_pool2d(
            mask_float.permute(0, 3, 1, 2), kernel_size=(1, 2), stride=(1, 2)
        ).permute(0, 2, 3, 1)
        x = x * mask_16

        # --- L2 (T=16) ---
        BT = B * 16
        bias2 = self._calculate_bias_mask(
            xy_full[:, :, ::2, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            vels_full[:, :, ::2, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            ori_full[:, :, ::2].permute(0, 2, 1).reshape(BT, N),
            side_full[:, :, ::2].permute(0, 2, 1).reshape(BT, N),
            BT,
            N,
        )
        key_mask_16 = mask_16.squeeze(-1) == 0.0
        x2 = self.enc2_block(
            x, bias2, spatial_mask, mask_16, key_mask_16
        )
        _check(x2, "Encoder Block 2 Output")

        x = self._temporal_conv(self.down2, x2)
        _check(x, "Encoder 2 Downsample")

        mask_8 = nn.functional.max_pool2d(
            mask_16.permute(0, 3, 1, 2), kernel_size=(1, 2), stride=(1, 2)
        ).permute(0, 2, 3, 1)
        x = x * mask_8

        # --- L3 (T=8) ---
        BT = B * 8
        bias3 = self._calculate_bias_mask(
            xy_full[:, :, ::4, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            vels_full[:, :, ::4, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            ori_full[:, :, ::4].permute(0, 2, 1).reshape(BT, N),
            side_full[:, :, ::4].permute(0, 2, 1).reshape(BT, N),
            BT,
            N,
        )
        key_mask_8 = mask_8.squeeze(-1) == 0.0
        x3 = self.enc3_block(x, bias3, spatial_mask, mask_8, key_mask_8)
        _check(x3, "Encoder Block 3 Output")

        x = self._temporal_conv(self.down3, x3)
        mask_4 = nn.functional.max_pool2d(
            mask_8.permute(0, 3, 1, 2), kernel_size=(1, 2), stride=(1, 2)
        ).permute(0, 2, 3, 1)
        x = x * mask_4

        # ==================== BOTTLENECK (T=4) ====================
        BT = B * 4
        bias4 = self._calculate_bias_mask(
            xy_full[:, :, ::8, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            vels_full[:, :, ::8, :].permute(0, 2, 1, 3).reshape(BT, N, 2),
            ori_full[:, :, ::8].permute(0, 2, 1).reshape(BT, N),
            side_full[:, :, ::8].permute(0, 2, 1).reshape(BT, N),
            BT,
            N,
        )
        key_mask_4 = mask_4.squeeze(-1) == 0.0
        x = self.bot_block(x, bias4, spatial_mask, mask_4, key_mask_4)
        _check(x, "Bottleneck Output")

        # ==================== DECODER ====================

        # Up 4->8
        x = self._temporal_conv(self.up3, x) # ConvTranspose1d
        if _check(x, "Decoder Up 3 (After TransposeConv)"): 
             # ここでNaNが出たら、先ほど提案した _temporal_conv 内の clamp 修正が必要です
             pass
        
        x = x * mask_8
        x = torch.cat([x, x3], dim=-1)
        x = self.fusion3(x)
        x = self.dec3_block(x, bias3, spatial_mask, mask_8, key_mask_8)
        _check(x, "Decoder Block 3 Output")

        # Up 8->16
        x = self._temporal_conv(self.up2, x) # ConvTranspose1d
        _check(x, "Decoder Up 2 (After TransposeConv)")

        x = x * mask_16
        x = torch.cat([x, x2], dim=-1)
        x = self.fusion2(x)
        x = self.dec2_block(x, bias2, spatial_mask, mask_16, key_mask_16)
        _check(x, "Decoder Block 2 Output")

        # Up 16->32
        x = self._temporal_conv(self.up1, x) # ConvTranspose1d
        _check(x, "Decoder Up 1 (After TransposeConv)")

        x = x * mask_float
        x = torch.cat([x, x1], dim=-1)
        x = self.fusion1(x)
        x = self.dec1_block(x, bias1, spatial_mask, mask_float, key_mask_32)
        _check(x, "Decoder Block 1 Output (Final Feature)")

        # ==================== HEADS ====================

        # Input for heads: [B, N, T, D] -> [B, T(Channel), N, D]
        x_heads_in = x.permute(0, 2, 1, 3)

        # 1. Trajectory Prediction
        # [B, 32, N, D] -> TXPCNN -> [B, Horizon, N, D]
        x_traj = self.traj_txpcnn(x_heads_in)
        _check(x_traj, "Traj TXPCNN Output")

        # -> [B, N, Horizon, D] -> MLP -> [B, N, Horizon, 2]
        x_traj = x_traj.permute(0, 2, 1, 3)
        x_traj = x_traj[:, 0, :, :]
        x_traj = self.traj_mlp(x_traj)
        _check(x_traj, "Traj MLP Output")

        # 2. Confidence Prediction
        # [B, 32, N, D] -> TXPCNN -> [B, Horizon, N, D]
        x_conf = self.conf_txpcnn(x_heads_in)
        # -> [B, N, Horizon, D] -> MLP -> [B, N, Horizon, 2]
        x_conf = x_conf.permute(0, 2, 1, 3)
        x_conf = x_conf[:, 0, :, :]
        x_conf = self.conf_mlp(x_conf)
        _check(x_conf, "Conf MLP Output")

        return torch.cumsum(x_traj, dim=1), x_conf, None, None, None

# Cell 5
class Inference_both_dataset(Dataset):
    """
    推論用データセット (Hybrid)。
    1つのサンプルから、以下の2種類の入力を同時に返します。
    1. ST-BERT用 (L = T + H): 未来のプレースホルダーを含む全系列
    2. 従来モデル用 (T): 過去の系列のみ
    """

    def __init__(
        self,
        metadata,
        seq,
        orientation,
        ball_land_x,
        ball_land_y,
        num_frames_to_output,
        scaler,
        n_num_feats,
        SEQ_LEN,
        HORIZON,
        MAX_N_PLAYERS,
    ):
        self.metadata = metadata
        self.seq = seq
        self.orientation = orientation
        self.ball_land_x = ball_land_x
        self.ball_land_y = ball_land_y
        self.num_frames_to_output = num_frames_to_output
        self.scaler = scaler
        self.n_num_feats = n_num_feats
        self.SEQ_LEN = SEQ_LEN
        self.HORIZON = HORIZON
        self.L_TOTAL = SEQ_LEN + HORIZON
        self.MAX_N_PLAYERS = MAX_N_PLAYERS

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        metadata = self.metadata[idx]

        # FIX: Return n_frames_out to use in batch[-1]
        n_frames_out = min(self.num_frames_to_output[idx], self.HORIZON)

        # データのコピー
        seq = self.seq[idx].copy().astype(np.float32)
        orientation = self.orientation[idx].copy().astype(np.float32)
        ball_land_x = self.ball_land_x[idx].copy().astype(np.float32)
        ball_land_y = self.ball_land_y[idx].copy().astype(np.float32)

        ball_land_x_scalar = ball_land_x[0, 0]
        ball_land_y_scalar = ball_land_y[0, 0]

        player_num, seq_len, _ = seq.shape

        # --- 1. Truncation & Basic Padding (History T) ---
        if seq_len > self.SEQ_LEN:
            seq = seq[:, -self.SEQ_LEN :, :]
            orientation = orientation[:, -self.SEQ_LEN :]
            seq_len = self.SEQ_LEN

        if player_num > self.MAX_N_PLAYERS:
            player_0_seq = seq[0:1, :, :]
            player_0_ori = orientation[0:1, :]
            surr_seq = seq[1 : self.MAX_N_PLAYERS, :, :]
            surr_ori = orientation[1 : self.MAX_N_PLAYERS, :]
            seq = np.concatenate([player_0_seq, surr_seq], axis=0)
            orientation = np.concatenate([player_0_ori, surr_ori], axis=0)
            player_num = self.MAX_N_PLAYERS

        pad_players_n = self.MAX_N_PLAYERS - player_num
        pad_seq_n = self.SEQ_LEN - seq_len

        # 過去データ (T) のパディング
        padded_input_hist = np.pad(
            seq.astype(np.float32),
            ((0, pad_players_n), (pad_seq_n, 0), (0, 0)),
            "constant",
            constant_values=-10.0,
        )
        padded_orientation_hist = np.pad(
            orientation.astype(np.float32),
            ((0, pad_players_n), (pad_seq_n, 0)),
            "constant",
            constant_values=0.0,
        )

        # --- 2. Create Future Placeholders (Horizon H) ---
        last_frame_features = padded_input_hist[:, self.SEQ_LEN - 1, :]
        future_features = np.repeat(
            last_frame_features[:, None, :], self.HORIZON, axis=1
        )
        future_features[:, :, : self.n_num_feats] = -10.0

        last_orientation = padded_orientation_hist[:, self.SEQ_LEN - 1 :]
        future_orientation = np.repeat(last_orientation, self.HORIZON, axis=1)

        # --- 3. Construct Full Sequence (L = T + H) ---
        full_input = np.concatenate([padded_input_hist, future_features], axis=1)
        full_orientation = np.concatenate(
            [padded_orientation_hist, future_orientation], axis=1
        )

        # --- 4. Masking Logic ---
        input_temporal_mask = np.ones((self.MAX_N_PLAYERS, self.SEQ_LEN), dtype=bool)
        input_temporal_mask[:player_num, -seq_len:] = False

        spatial_mask = np.all(input_temporal_mask, axis=1)

        future_temporal_mask = np.ones((self.MAX_N_PLAYERS, self.HORIZON), dtype=bool)
        future_temporal_mask[0, :n_frames_out] = False

        full_temporal_mask = np.concatenate(
            [input_temporal_mask, future_temporal_mask], axis=1
        )

        # --- 5. Feature Extraction & Scaling ---
        is_off_L = full_input[:, :, -4].astype(np.int64)
        rank_ball_L = full_input[:, :, -3].astype(np.int64)
        pos_ids_L = full_input[:, :, -2].astype(np.int64)
        role_ids_L = full_input[:, :, -1].astype(np.int64)

        pos_ids_L[pos_ids_L < 0] = 19
        role_ids_L[role_ids_L < 0] = 4
        is_off_L[is_off_L < 0] = 2
        rank_ball_L[rank_ball_L < 0] = 18

        last_xy = full_input[0, self.SEQ_LEN - 1, :2]
        original_target_pos_id = pos_ids_L[0, self.SEQ_LEN - 1].copy()

        numerical_input_padded = full_input[:, :, : self.n_num_feats]
        valid_mask_2d = ~full_temporal_mask
        numerical_input_scaled_L = np.full_like(numerical_input_padded, -10.0)
        valid_data_points = numerical_input_padded[valid_mask_2d]

        if valid_data_points.shape[0] > 0:
            scaled_valid_data_points = self.scaler.transform(valid_data_points)
            numerical_input_scaled_L[valid_mask_2d] = scaled_valid_data_points

        # --- 6. Slice for "T" (History Only) ---
        numerical_input_scaled_T = numerical_input_scaled_L[:, : self.SEQ_LEN, :]
        is_off_T = is_off_L[:, : self.SEQ_LEN]
        rank_ball_T = rank_ball_L[:, : self.SEQ_LEN]
        pos_ids_T = pos_ids_L[:, : self.SEQ_LEN]
        role_ids_T = role_ids_L[:, : self.SEQ_LEN]

        # --- Dummies ---
        dummy_y = torch.zeros(self.HORIZON, 2, dtype=torch.float32)
        dummy_mask = torch.zeros(self.HORIZON, 2, dtype=torch.float32)
        dummy_cov = torch.zeros(self.SEQ_LEN, 11, dtype=torch.float32)

        return (
            metadata,  # 0
            # Group 1: ST-BERT Inputs (L = T+H)
            torch.tensor(numerical_input_scaled_L, dtype=torch.float32),  # 1
            torch.tensor(is_off_L, dtype=torch.long),  # 2
            torch.tensor(rank_ball_L, dtype=torch.long),  # 3
            torch.tensor(pos_ids_L, dtype=torch.long),  # 4
            torch.tensor(role_ids_L, dtype=torch.long),  # 5
            torch.tensor(full_temporal_mask, dtype=torch.bool),  # 6
            torch.tensor(full_orientation, dtype=torch.float32),  # 7
            # Group 2: Standard Inputs (T)
            torch.tensor(numerical_input_scaled_T, dtype=torch.float32),  # 8
            torch.tensor(is_off_T, dtype=torch.long),  # 9
            torch.tensor(rank_ball_T, dtype=torch.long),  # 10
            torch.tensor(pos_ids_T, dtype=torch.long),  # 11
            torch.tensor(role_ids_T, dtype=torch.long),  # 12
            torch.tensor(input_temporal_mask, dtype=torch.bool),  # 13
            torch.tensor(padded_orientation_hist, dtype=torch.float32),  # 14
            # Group 3: Common
            torch.tensor(spatial_mask, dtype=torch.bool),  # 15
            dummy_y,  # 16
            dummy_mask,  # 17
            torch.tensor(last_xy, dtype=torch.float32),  # 18
            torch.tensor(ball_land_x_scalar, dtype=torch.float32),  # 19
            torch.tensor(ball_land_y_scalar, dtype=torch.float32),  # 20
            torch.tensor(original_target_pos_id, dtype=torch.long),  # 21
            torch.tensor(False, dtype=torch.bool),  # subtask_pos         # 22
            dummy_cov,  # 23
            torch.tensor(False, dtype=torch.bool),  # subtask_cov         # 24
            # FIX: Return n_frames_out
            torch.tensor(n_frames_out, dtype=torch.long),  # 25 (Batch[-1])
        )

# Cell 6
class TTT_NFLSequenceDataset(Dataset):
    def __init__(
        self,
        seq,
        orientation,
        ball_land_x,
        ball_land_y,
        scaler,
        n_num_feats,
        SEQ_LEN,
        HORIZON,
        MAX_N_PLAYERS,
        do_perm=True,
    ):
        self.seq = seq
        # y_target, coverageは内部で生成するため引数から削除、またはダミーを受け流す
        self.orientation = orientation
        self.ball_land_x = ball_land_x
        self.ball_land_y = ball_land_y
        self.scaler = scaler
        self.n_num_feats = n_num_feats
        self.SEQ_LEN = SEQ_LEN
        self.HORIZON = HORIZON
        self.MAX_N_PLAYERS = MAX_N_PLAYERS
        self.do_perm = do_perm
        self.MIN_INPUT_LEN = 8

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        # データのコピー
        seq = self.seq[idx].copy().astype(np.float32)
        orientation = self.orientation[idx].copy().astype(np.float32)
        ball_land_x = self.ball_land_x[idx].copy().astype(np.float32)
        ball_land_y = self.ball_land_y[idx].copy().astype(np.float32)

        ball_land_x_scalar = ball_land_x[0, 0]
        ball_land_y_scalar = ball_land_y[0, 0]

        player_num, seq_len, features_dim = seq.shape

        # --- 自己教師ありタスク生成 (Self-Supervised Task) ---
        # 入力シーケンスの未来部分を隠して、それを予測させる
        # predict関数側で seq_len > 32 のデータのみを入れている前提

        # ランダムに予測対象プレイヤーを選ぶ
        random_target_idx = np.random.randint(0, player_num)

        # ランダムに未来のフレーム数（予測させる長さ）を決める
        # 入力が短くなりすぎないように調整
        max_pred_len = min(17, seq_len - self.MIN_INPUT_LEN)
        output_frame_num = np.random.randint(6, max_pred_len + 1)

        # ターゲット（正解）を作成: 末尾 output_frame_num 分
        y_target = seq[random_target_idx, -output_frame_num:, :2]

        # カバレッジの正解も作成（モデルが要求する場合。ここではダミーまたは計算）
        # 簡易的にゼロで埋める（Coverage Lossを使わない場合）
        # もしCoverage Lossを使うなら、このフレーム区間の位置関係から計算が必要だが、
        # 計算コストが高いため今回はマスクしてLoss計算対象外にするのが無難
        coverage = np.zeros((output_frame_num, 11), dtype=np.float32)
        subtask_coverage_mask = False  # カバレッジLossは計算しない

        # 入力シーケンスを短くする（未来を隠す）
        new_target_seq = seq[random_target_idx, :-output_frame_num, :]
        new_target_ori = orientation[random_target_idx, :-output_frame_num]

        other_seqs, other_oris = [], []
        for i in range(player_num):
            if i != random_target_idx:
                # 他のプレイヤーも同じタイミングまでで切る
                other_seqs.append(seq[i, :-output_frame_num, :])
                other_oris.append(orientation[i, :-output_frame_num])

        # 再構築
        seq = np.stack([new_target_seq] + other_seqs, axis=0)
        orientation = np.stack([new_target_ori] + other_oris, axis=0)

        # 長さを更新
        output_len = y_target.shape[0]
        player_num, seq_len, features_dim = seq.shape

        # --- 以下、通常のパディング・処理 ---

        # Truncation
        if seq_len > self.SEQ_LEN:
            seq = seq[:, -self.SEQ_LEN :, :]
            orientation = orientation[:, -self.SEQ_LEN :]
            seq_len = self.SEQ_LEN

        # Padding (Players)
        if player_num > self.MAX_N_PLAYERS:
            # ランダムサンプリング（Trainingと同様のAugmentation）
            player_0_seq = seq[0:1, :, :]
            player_0_ori = orientation[0:1, :]
            surr_seq_raw = seq[1:, :, :]
            surr_ori_raw = orientation[1:, :]

            indices = np.random.choice(
                player_num - 1, self.MAX_N_PLAYERS - 1, replace=False
            )
            surr_seq_truncated = surr_seq_raw[indices, :, :]
            surr_ori_truncated = surr_ori_raw[indices, :]

            seq = np.concatenate([player_0_seq, surr_seq_truncated], axis=0)
            orientation = np.concatenate([player_0_ori, surr_ori_truncated], axis=0)
            player_num = self.MAX_N_PLAYERS

        # Padding (Target / Horizon)
        if output_len > self.HORIZON:
            y_target = y_target[: self.HORIZON, :]
            output_len = self.HORIZON

        padded_y_target = np.pad(
            y_target, ((0, self.HORIZON - output_len), (0, 0)), "constant"
        )
        output_temporal_mask = np.ones((self.HORIZON, 2), dtype=bool)
        output_temporal_mask[:output_len, :] = False

        # Padding (Input Sequence)
        pad_players_n = self.MAX_N_PLAYERS - player_num
        pad_seq_n = self.SEQ_LEN - seq_len

        padded_input = np.pad(
            seq,
            ((0, pad_players_n), (pad_seq_n, 0), (0, 0)),
            "constant",
            constant_values=-10.0,
        )
        padded_orientation = np.pad(
            orientation,
            ((0, pad_players_n), (pad_seq_n, 0)),
            "constant",
            constant_values=0.0,
        )
        # Coverage Padding (ダミー)
        padded_coverage = np.pad(
            coverage,
            (
                (0, self.SEQ_LEN - output_frame_num),
                (0, 0),
            ),  # shape合わせが複雑なので注意。Loss計算しないなら適当で良い
            "constant",
        )

        padded_coverage_dummy = np.zeros((self.SEQ_LEN, 11), dtype=np.float32)

        input_temporal_mask = np.ones((self.MAX_N_PLAYERS, self.SEQ_LEN), dtype=bool)
        input_temporal_mask[:player_num, -seq_len:] = False

        if self.do_perm and player_num > 1:
            player_0_input = padded_input[0:1, :, :]
            player_0_mask = input_temporal_mask[0:1, :]
            player_0_ori = padded_orientation[0:1, :]

            surr_input = padded_input[1:, :, :]
            surr_mask = input_temporal_mask[1:, :]
            surr_ori = padded_orientation[1:, :]

            permuted_indices = np.random.permutation(self.MAX_N_PLAYERS - 1)

            surr_input_permuted = surr_input[permuted_indices, :, :]
            surr_mask_permuted = surr_mask[permuted_indices, :]
            surr_ori_permuted = surr_ori[permuted_indices, :]
            padded_input = np.concatenate([player_0_input, surr_input_permuted], axis=0)
            input_temporal_mask = np.concatenate(
                [player_0_mask, surr_mask_permuted], axis=0
            )
            padded_orientation = np.concatenate(
                [player_0_ori, surr_ori_permuted], axis=0
            )

        spatial_mask = np.all(input_temporal_mask, axis=1)

        # Features indices setup
        is_off = padded_input[:, :, -4].astype(np.int64)
        rank_ball = padded_input[:, :, -3].astype(np.int64)
        pos_ids = padded_input[:, :, -2].astype(np.int64)
        role_ids = padded_input[:, :, -1].astype(np.int64)

        # ID Clipping
        pos_ids[pos_ids < 0] = 19
        role_ids[role_ids < 0] = 4
        is_off[is_off < 0] = 2
        rank_ball[rank_ball < 0] = 18

        original_target_pos_id = pos_ids[0, -1].copy()
        input_pos_ids = pos_ids.copy()
        subtask_pos_mask = False  # TTTではPosIDタスクはやらない

        # Scaling
        last_xy = padded_input[0, -1, :2]
        numerical_input_padded = padded_input[:, :, : self.n_num_feats]
        valid_mask_2d = ~input_temporal_mask
        numerical_input_scaled = np.full_like(numerical_input_padded, -10.0)
        valid_data_points = numerical_input_padded[valid_mask_2d]

        if valid_data_points.shape[0] > 0:
            scaled_valid_data_points = self.scaler.transform(valid_data_points)
            numerical_input_scaled[valid_mask_2d] = scaled_valid_data_points

        return (
            torch.tensor(numerical_input_scaled, dtype=torch.float32),
            torch.tensor(is_off, dtype=torch.long),
            torch.tensor(rank_ball, dtype=torch.long),
            torch.tensor(input_pos_ids, dtype=torch.long),
            torch.tensor(role_ids, dtype=torch.long),
            torch.tensor(spatial_mask, dtype=torch.bool),
            torch.tensor(input_temporal_mask, dtype=torch.bool),
            torch.tensor(padded_y_target, dtype=torch.float32),
            torch.tensor(output_temporal_mask, dtype=torch.float32),
            torch.tensor(last_xy, dtype=torch.float32),
            torch.tensor(padded_orientation, dtype=torch.float32),
            torch.tensor(ball_land_x_scalar, dtype=torch.float32),
            torch.tensor(ball_land_y_scalar, dtype=torch.float32),
            torch.tensor(original_target_pos_id, dtype=torch.long),
            torch.tensor(subtask_pos_mask, dtype=torch.bool),
            torch.tensor(padded_coverage_dummy, dtype=torch.float32),
            torch.tensor(subtask_coverage_mask, dtype=torch.bool),
        )

# Cell 7
def setup_global_logger():
    """
    Kaggle推論環境用のシンプルなグローバルロガーを設定する。
    ファイルには書き込まず、コンソール(stdout)にのみ出力する。
    """
    # ルートロガーを取得
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)  # 出力レベルを INFO に設定

    # ハンドラが既に追加されていないか確認
    if not logger.hasHandlers():
        # コンソール(標準出力)へのハンドラ
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
            # (ファイル名や行番号は、推論ログでは冗長な場合があるので削除)
        )
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.list = list()

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.list.append(val)


class MaskedMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")

    def forward(self, preds, targets, mask):
        valid_mask = 1.0 - mask
        loss = self.mse(preds, targets)
        masked_loss = loss * valid_mask
        return masked_loss.sum() / (valid_mask.sum() + 1e-8)


class LaplaceNLL(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, confs, targets, mask):
        abs_err = torch.abs(preds - targets)
        inv_c = torch.exp(-confs)
        loss_per_point = abs_err * inv_c + confs
        valid_mask = 1.0 - mask
        masked_loss = loss_per_point * valid_mask
        return masked_loss.sum() / (valid_mask.sum() + 1e-8)


class GaussianNLL(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, confs, targets, mask):
        sq_err = torch.pow(preds - targets, 2)

        inv_var = torch.exp(-confs)

        loss_per_point = sq_err * inv_var + confs

        valid_mask = 1.0 - mask
        masked_loss = loss_per_point * valid_mask

        return masked_loss.sum() / (valid_mask.sum() + 1e-8)


class BallDistLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.HuberLoss(reduction="none")

    def forward(
        self, targets, temporal_output_mask, ball_land_x, ball_land_y, ball_dist_pred
    ):
        B, H, _ = targets.shape
        device = targets.device
        valid_mask_1d = (temporal_output_mask[:, :, 0] < 0.5).float()
        valid_counts = torch.sum(valid_mask_1d, dim=1).long()
        last_valid_idx = torch.clamp(valid_counts - 1, min=0)
        batch_idx = torch.arange(B, device=device)
        target_last = targets[batch_idx, last_valid_idx, :]
        ball_land_coords = torch.stack([ball_land_x, ball_land_y], dim=1)

        actual_dist = torch.sqrt(
            torch.sum((target_last - ball_land_coords) ** 2, dim=1)
        )
        ball_dist_pred = ball_dist_pred.squeeze()

        loss_per_item = self.loss_fn(ball_dist_pred, actual_dist)

        has_valid_frames = (valid_counts > 0).float()
        masked_loss = loss_per_item * has_valid_frames
        return masked_loss.sum() / (has_valid_frames.sum() + 1e-8)


pos_id_loss_fn = nn.CrossEntropyLoss()


def calculate_pos_id_loss(
    pos_id_logits,  # [B, C] - モデルの予測ロジット
    original_target_pos_id,  # [B] - 正解ID (torch.long)
    subtask_pos_mask,  # [B] - 実行マスク (torch.bool)
):
    logits_to_use = pos_id_logits[subtask_pos_mask]

    targets_to_use = original_target_pos_id[subtask_pos_mask]

    if logits_to_use.shape[0] > 0:
        pos_loss = pos_id_loss_fn(logits_to_use, targets_to_use)
    else:
        pos_loss = torch.tensor(0.0, device=pos_id_logits.device)

    return pos_loss


class CoverageLoss(nn.Module):
    """
    モデルの出力(logits)とターゲット(確率分布)間のKLダイバージェンスを計算する。
    - 時間ステップのパディング (temporal_mask_player0)
    - カバレッジデータ自体が無効なサンプル (subtask_mask)
    の両方でマスク処理を行う。
    """

    def __init__(self):
        super().__init__()
        # input は log-probabilities, target は probabilities を期待
        self.kld_loss = nn.KLDivLoss(reduction="none", log_target=False)

    def forward(self, logits, targets, temporal_mask_player0, subtask_mask):
        """
        Args:
            logits (torch.Tensor): モデルの予測ロジット [B, SEQ_LEN, 11]
            targets (torch.Tensor): 正解の確率分布 [B, SEQ_LEN, 11]
            temporal_mask_player0 (torch.Tensor): ターゲットプレイヤーの時間マスク [B, SEQ_LEN] (Trueがパディング)
            subtask_mask (torch.Tensor): バッチマスク [B] (Trueが有効なサンプル)
        """

        # 1. ロジットを log-probabilities に変換
        #    KLD(log_softmax(logits) || probabilities)
        log_preds = F.log_softmax(logits, dim=-1)

        # 2. クラス次元(dim=-1)で合計し、各時間ステップのKLDを計算
        raw_loss = self.kld_loss(log_preds, targets).sum(dim=-1)  # Shape: [B, SEQ_LEN]

        # 3. 最終的なマスクを作成
        # 3a. 有効な時間ステップ (パディングでない)
        valid_temporal_mask = ~temporal_mask_player0  # Shape: [B, SEQ_LEN]

        # 3b. カバレッジデータが有効なサンプル
        valid_batch_mask = subtask_mask.unsqueeze(-1)  # Shape: [B, 1]

        # 3c. 両方を満たすステップのみが有効
        final_mask = valid_temporal_mask & valid_batch_mask  # Shape: [B, SEQ_LEN]

        # 4. マスクを適用し、有効なステップの平均損失を計算
        masked_loss = raw_loss * final_mask.float()

        valid_steps_count = final_mask.float().sum() + 1e-8

        return masked_loss.sum() / valid_steps_count


mse_loss_fn = MaskedMSELoss()
ball_dist_loss_fn = BallDistLoss()
coverage_loss_fn = CoverageLoss()
laplace_loss_fn = LaplaceNLL()
gauss_loss_fn = GaussianNLL()


def criterion(
    target_player_preds,  # [B, H, 2] - モデルの軌道予測
    conf_preds,  # [B, H, 2]
    targets,  # [B, H, 2] - 正解軌道
    temporal_output_mask,  # [B, H, 2] - 軌道マスク
    # BallDistLoss 用
    reach_ball_frac,  # スカラー (ハイパーパラメータ)
    ball_land_x,  # [B]
    ball_land_y,  # [B]
    ball_dist_pred,  # [B] - モデルの距離予測
    # PosIDLoss 用
    pos_id_frac,  # スカラー (ハイパーパラメータ)
    original_target_pos_id,  # [B] - 正解PosID
    subtask_pos_mask,  # [B] - 実行したかどうかのマスク
    # CoverageLoss 用
    coverage_frac,  # スカラー (ハイパーパラメータ)
    coverage_logits,  # [B, SEQ_LEN, 11] - モデルのCoverage予測
    padded_coverage,  # [B, SEQ_LEN, 11] - 正解Coverage
    temporal_mask,  # [B, N, L] <--- L_total のマスクが渡される
    subtask_coverage_mask,  # [B] - Coverageタスク実行マスク
    config,
):

    # --- 1. メインの軌道予測Loss ---
    # (インスタンスを使用)
    conf_aware = config.get("conf_aware", "mse")
    if conf_aware == "LaplaceNLL":
        mse_uw = laplace_loss_fn(
            target_player_preds, conf_preds, targets, temporal_output_mask
        )
    elif conf_aware == "GaussianNLL":
        mse_uw = gauss_loss_fn(
            target_player_preds, conf_preds, targets, temporal_output_mask
        )
    else:
        mse_uw = mse_loss_fn(target_player_preds, targets, temporal_output_mask)

    mse = mse_uw

    # --- 2. サブタスク: ボール距離予測Loss ---
    if ball_dist_pred is not None:
        ball_uw = ball_dist_loss_fn(
            targets, temporal_output_mask, ball_land_x, ball_land_y, ball_dist_pred
        )
        ball = ball_uw * reach_ball_frac
    else:
        ball_uw = torch.tensor(0.0, device=mse.device)
        ball = torch.tensor(0.0, device=mse.device)

    # # --- 3. サブタスク: PosID予測Loss ---
    # pos_uw = torch.tensor(0.0, device=mse.device)
    # if subtask_pos_mask.any():
    #     pos_uw = calculate_pos_id_loss(
    #         pos_id_logits, original_target_pos_id, subtask_pos_mask
    #     )
    # pos = pos_uw * pos_id_frac

    T_past = config.get("SEQ_LEN", 32)
    temporal_mask_player0 = temporal_mask[:, 0, :T_past]

    if coverage_logits is not None:
        coverage_uw = coverage_loss_fn(
            coverage_logits,
            padded_coverage,
            temporal_mask_player0,
            subtask_coverage_mask,
        )
        if not torch.isnan(coverage_uw):
            coverage = coverage_frac * coverage_uw
        else:
            coverage_uw = torch.tensor(0.0, device=mse.device)
            coverage = torch.tensor(0.0, device=mse.device)
    else:
        coverage_uw = torch.tensor(0.0, device=mse.device)
        coverage = torch.tensor(0.0, device=mse.device)

    total_loss = mse + ball + coverage
    loss_dict = {"MSE(LNLL)": mse, "ball": ball, "coverage": coverage}
    loss_dict_uw = {
        "MSE(LNLL)": mse_uw,
        "ball": ball_uw,
        "coverage": coverage_uw,
    }

    return total_loss, loss_dict, loss_dict_uw


class ModelEMA:
    def __init__(self, model, decay=0.99):
        self.model = model
        self.decay = decay
        self.shadow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    # new_average = decay * old_average + (1 - decay) * current_param
                    self.shadow[name] = (
                        self.decay * self.shadow[name] + (1.0 - self.decay) * param
                    )

    def apply_shadow(self):
        # 推論用にEMAの重みをモデルに適用（元の重みはバックアップ推奨）
        self.backup = {
            name: param.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.copy_(self.shadow[name])

    def restore(self):
        # 元の重みに戻す
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.copy_(self.backup[name])

# Cell 8
def log_array_stats(logger, name, arr):
    """配列の統計情報を安全にログに出力するヘルパー"""
    try:
        # np.array() を通すことで、リストから配列への変換を確実に行う
        arr_np = np.array(arr)
        print(
            f"DEBUG [array_stats] Name: {name}, Type: {arr_np.dtype}, Shape: {arr_np.shape}"
        )

        # .astype() が失敗する可能性があるため、try-except で囲む
        try:
            # object 型のままでは mean/std は計算できないため、float32 にキャスト試行
            numeric_arr = arr_np.astype(np.float32)

            # nan を無視して計算
            mean_val = np.nanmean(numeric_arr)
            std_val = np.nanstd(numeric_arr)

            print(
                f"DEBUG [array_stats]   -> nanMean: {mean_val:.4f}, nanStd: {std_val:.4f}"
            )

            if not np.isfinite(mean_val) or not np.isfinite(std_val):
                print(
                    f"DEBUG [array_stats]   -> Mean/Std に非有限値 (NaN/Inf) が含まれます。"
                )

        except (TypeError, ValueError) as e:
            # object 配列が '123' のような文字列ではなく、数値だが object 型になっている場合
            # .astype() は成功するが、mean/std が失敗するケース（非常に稀）
            print(
                f"DEBUG [array_stats]   -> {name} の mean/std 計算に失敗 (dtype: {arr_np.dtype}). Error: {e}"
            )

    except Exception as e:
        # np.array(arr) 自体が失敗した場合など
        print(
            f"DEBUG [array_stats]   -> {name} のログ出力中に予期せぬエラー. Error: {e}"
        )


# ログを最初の1プレイのみに制限するためのグローバルフラッグ
DEBUG_LOGGED_PLAY = False

# Cell 9
TTT_BUFFER = {"seq": [], "orientation": [], "ball_land_x": [], "ball_land_y": []}
TARGET_BATCH_SIZE = 128

# 実際にGPUに乗せる「物理的なバッチサイズ」（OOM回避のため小さく保つ）
MICRO_BATCH_SIZE = 32  

# 何回分のMicro Batchを溜めてから更新するか (64 / 16 = 4回)
GRAD_ACCUM_STEPS = max(1, TARGET_BATCH_SIZE // MICRO_BATCH_SIZE)

# TTTを実行するトリガーとなるデータ数（目標バッチサイズ分溜まるまで待つ）
TTT_TRIGGER_SIZE = 128
TTT_LR = 1e-5
TTT_STEPS = 2
TTT_OPTIMIZERS = []  # 各Foldモデル用のOptimizerを保持


def setup_ttt_optimizers(models, lr=1e-4):
    """モデルのリストを受け取り、それぞれのOptimizerを初期化する"""
    optimizers = []
    for model in models:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        optimizers.append(optimizer)
    return optimizers


def run_ttt_update_selective():
    """
    Gradient Accumulationを用いて、メモリを節約しつつ
    大きなバッチサイズ(64相当)での学習安定性を実現する更新関数
    """
    global TTT_BUFFER, LOADED_PIPELINES

    # バッファがトリガーサイズ未満なら更新しない（データが溜まるのを待つ）
    if len(TTT_BUFFER["seq"]) < TTT_TRIGGER_SIZE:
        return

    # print(f"[TTT] Running update with buffer size {len(TTT_BUFFER['seq'])} (Accumulation: {GRAD_ACCUM_STEPS} steps) ...")

    X_all = np.array(TTT_BUFFER["seq"], dtype=object)
    o_all = np.array(TTT_BUFFER["orientation"], dtype=object)
    ball_land_x_all = np.array(TTT_BUFFER["ball_land_x"], dtype=object)
    ball_land_y_all = np.array(TTT_BUFFER["ball_land_y"], dtype=object)

    for pipeline in LOADED_PIPELINES:
        if not pipeline["enable_ttt"]:
            continue

        model = pipeline["model"]
        optimizer = pipeline["optimizer"]
        scaler = pipeline["scaler"]
        cfg = pipeline["config"]

        ema = None 
        if config.get("ema", True):
            inner_model = model.module if isinstance(model, nn.DataParallel) else model
            ema = ModelEMA(inner_model, decay=cfg.get("ema_decay", 0.9))

        model.train()

        # データセット作成
        ttt_dataset = TTT_NFLSequenceDataset(
            seq=X_all,
            orientation=o_all,
            ball_land_x=ball_land_x_all,
            ball_land_y=ball_land_y_all,
            scaler=scaler,
            n_num_feats=pipeline["n_num_feats"],
            SEQ_LEN=cfg.get("SEQ_LEN", 32),
            HORIZON=cfg.get("HORIZON", 150),
            MAX_N_PLAYERS=cfg.get("MAX_N_PLAYERS", 18),
            do_perm=True,
        )

        # DataLoaderは「Micro Batch Size (16)」で回す
        ttt_loader = DataLoader(
            ttt_dataset,
            batch_size=MICRO_BATCH_SIZE, 
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )

        optimizer.zero_grad()  # ループ開始前に勾配初期化

        for step in range(TTT_STEPS):
            for batch_idx, batch in enumerate(ttt_loader):
                (
                    num_feat, is_off, rank_ball, pos_ids, role_ids, spatial_mask, temporal_mask,
                    targets, temporal_output_mask, last_xy, orientations, ball_land_x, ball_land_y,
                    original_target_pos_id, subtask_pos_mask, padded_coverage, subtask_coverage_mask,
                ) = [b.to(DEVICE) for b in batch]

                # Forward
                traj_preds, conf_preds, ball_dist_pred, coverage_logits, embed_info = model(
                    num_feat, pos_ids, role_ids, spatial_mask, temporal_mask,
                    is_off, rank_ball, orientations,
                )

                target_player_preds = traj_preds + last_xy.unsqueeze(1)

                # Loss計算
                total_loss, _, _ = criterion(
                    target_player_preds, conf_preds, targets, temporal_output_mask,
                    0.0, ball_land_x, ball_land_y, ball_dist_pred,
                    0.0, original_target_pos_id, subtask_pos_mask,
                    0.0, coverage_logits, padded_coverage, temporal_mask, subtask_coverage_mask,
                    cfg,
                )

                # 【重要】勾配蓄積のためにLossを割る
                loss = total_loss / GRAD_ACCUM_STEPS
                loss.backward()

                # 指定回数(4回=64サンプル分) 勾配が溜まったら更新
                if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
                    optimizer.step()
                    if ema is not None:
                        ema.update()
                    optimizer.zero_grad()
            
            # エポックの最後に端数があれば更新しておく（任意）
            if len(ttt_loader) % GRAD_ACCUM_STEPS != 0:
                optimizer.step()
                if ema is not None:
                    ema.update()
                optimizer.zero_grad()

        if ema is not None:
            ema.apply_shadow()
        model.eval()

    # バッファクリア
    TTT_BUFFER["seq"] = []
    TTT_BUFFER["orientation"] = []
    TTT_BUFFER["ball_land_x"] = []
    TTT_BUFFER["ball_land_y"] = []
    # print("[TTT] Update completed.")

# Cell 10
FIELD_X_MIN, FIELD_X_MAX = 0.0, 120.0
FIELD_Y_MIN, FIELD_Y_MAX = 0.0, 53.3


def apply_savgol_smoothing(preds, masks, window_length=11, polyorder=3):
    """
    Savitzky-Golayフィルタによるスムージング
    preds: [B, H, 2] (numpy array)
    masks: [B, H] (numpy array, 0.0=Valid, 1.0=Invalid/Masked)
    """
    smoothed_preds = preds.copy()
    N = preds.shape[0]

    if masks.ndim == 3:
        masks = masks[:, :, 0]

    for i in range(N):
        # masks < 0.5 (つまり値が0の箇所) を有効データとしてカウント
        valid_len = int(np.sum(masks[i] < 0.5))

        wl = window_length
        if valid_len <= wl:
            # valid_lenが短い場合は、可能な限り最大の奇数にする
            wl = valid_len if valid_len % 2 == 1 else valid_len - 1

        if wl > polyorder:
            try:
                # x座標
                smoothed_preds[i, :valid_len, 0] = savgol_filter(
                    preds[i, :valid_len, 0], window_length=wl, polyorder=polyorder
                )
                # y座標
                smoothed_preds[i, :valid_len, 1] = savgol_filter(
                    preds[i, :valid_len, 1], window_length=wl, polyorder=polyorder
                )
            except ValueError:
                pass

    return smoothed_preds


def post_process_batch(preds_np, n_frames_np):
    """
    スムージングとクリッピングを一括で行うラッパー関数
    preds_np: [B, H, 2]
    n_frames_np: [B] (各サンプルの有効フレーム数)
    """
    B, H, _ = preds_np.shape

    # 1. apply_savgol_smoothing 用のマスクを作成
    # (0.0 = Valid, 1.0 = Masked)
    masks_for_smoothing = np.ones((B, H), dtype=np.float32)
    for i, length in enumerate(n_frames_np):
        masks_for_smoothing[i, :length] = 0.0

    # 2. スムージング適用
    processed = apply_savgol_smoothing(preds_np, masks_for_smoothing)

    # 3. クリッピング適用
    processed[:, :, 0] = np.clip(processed[:, :, 0], FIELD_X_MIN, FIELD_X_MAX)
    processed[:, :, 1] = np.clip(processed[:, :, 1], FIELD_Y_MIN, FIELD_Y_MAX)

    return processed

# Cell 11
COMMON_FEATURE_SET_KEY = "ALL"

MODEL_CONFIGS = []

def add_5folds(
    name_prefix,      # 例: "ST5"
    input_root,       # 例: "/kaggle/input/st5-latest/pytorch/default"
    base_config,      # 共通のconfig辞書
    weights,          # アンサンブル重み {"x": ..., "y": ...}
    ttt_folds=None,   # TTTを有効にするFoldのリスト (例: [1])。Noneなら全部False
):
    if ttt_folds is None:
        ttt_folds = []

    for fold in range(1, 6):
        model_path = f"{input_root}/st_transformer_fold_{fold}_best.pth"
        scaler_path = f"{input_root}/scaler_fold_{fold}.pkl"
        
        # リストに追加
        MODEL_CONFIGS.append({
            "name": f"{name_prefix}_Fold{fold}",
            "model_path": model_path,
            "scaler_path": scaler_path,
            "enable_ttt": (fold in ttt_folds), # 指定したFoldだけTrueになる
            "ensemble_weight": weights,
            "config": base_config.copy(), # 参照渡しを防ぐためコピー
        })
add_5folds(
    name_prefix="ST5",
    input_root="/kaggle/input/st5-latest/pytorch/default/1/ST5",
    weights={"x":0.1364104, "y": 0.1223582},
    ttt_folds=[1,2,3,4,5],
    base_config={
            "model": "ST2",
            "feature_set_key": "ALL",
            "SEQ_LEN": 32,
            "HORIZON": 60,
            "MAX_N_PLAYERS": 18,
            "device": "cuda",
            "pos_embed_dim": 16,
            "role_embed_dim": 8,
            "side_embed_dim": 2,
            "rank_embed_dim": 6,
            "embed_dim": 256,
            "n_heads": 8,
            "mlp_hidden_dim": 64,
            "n_res_blocks": 4,
            "tcn_kernel_size": 5,
            "n_tpcnns": 5,
            "dropout": 0.2,
            "epochs": 300,
            "batch_size": 64,
            "aug_frac_targ": 0.3,
            "aug_frac_surr": 0.3,
            "learning_rate": 5e-4,
            "patience": 20,
            "use_rope": True,
            "use_dist_bias": True,
            "use_vision_bias": True,
            "use_offense_bias": True,
            "use_defense_bias": True,
            "reach_ball_frac": 0.0,
            "pos_id_frac": 0.0,
            "coverage_frac": 0.0,
            "subtask_decay_end_epoch": 100,
            "conf_aware": "GaussianNLL",
            "weight_decay": 1e-4,
        }
)
add_5folds(
    name_prefix="ST_Unet",
    input_root="/kaggle/input/st-unet/pytorch/default/1/ST_Unet",
    weights={"x":0.1393552 , "y": 0.1243962},
    ttt_folds=[1,2,3,4,5],
    base_config={
        "model": "ST_Unet",
        "feature_set_key" : "ALL",
        "SEQ_LEN": 32,
        "HORIZON" : 60, 
        "MAX_N_PLAYERS":18,
        "device" :"cuda:0",
        "pos_embed_dim":16,
        "role_embed_dim":8,
        "side_embed_dim":2,
        "rank_embed_dim":6,
        "embed_dim":128,
        "n_heads":4,
        "mlp_hidden_dim":128,
        "n_res_blocks":4,
        "tcn_kernel_size":5,
        "n_tpcnns":5,
        "dropout":0.2,
        "epochs" : 300,
        "batch_size" : 64,
        "aug_frac_targ":0.3,
        "aug_frac_surr":0.3,
        "learning_rate":5e-4,
        "patience": 20,
        "use_rope": True,
        "use_dist_bias":True,
        "use_vision_bias": True,
        "use_offense_bias": True,
        "use_defense_bias": True,
        "reach_ball_frac" : 0.0, 
        "pos_id_frac" : 0.0,
        "coverage_frac": 0.0,
        "subtask_decay_end_epoch":100,
        "conf_aware":"GaussianNLL",
        "weight_decay": 1e-4
    }
)
# --- ST6 ---
add_5folds(
    name_prefix="ST6",
    input_root="/kaggle/input/st6/pytorch/default/1/ST6",
    weights={"x":  0.1231724  , "y": 0.1218007},
    ttt_folds=[1,2,3,4,5],
    base_config={
            "model": "ST3",
            "feature_set_key" : "ALL",
            "SEQ_LEN": 32,
            "HORIZON" : 60, 
            "MAX_N_PLAYERS":18,
            "device" :"cuda",
            "pos_embed_dim":16,
            "role_embed_dim":8,
            "side_embed_dim":2,
            "rank_embed_dim":6,
            "embed_dim":256,
            "n_heads":8,
            "mlp_hidden_dim":64,
            "n_res_blocks":4,
            "tcn_kernel_size":5,
            "n_tpcnns":5,
            "dropout":0.2,
            "epochs" : 300,
            "batch_size" : 64,
            "aug_frac_targ":0.3,
            "aug_frac_surr":0.3,
            "learning_rate":5e-4,
            "patience": 20,
            "use_rope": True,
            "use_dist_bias":True,
            "use_vision_bias": True,
            "use_offense_bias": True,
            "use_defense_bias": True,
            "reach_ball_frac" : 0.0, 
            "pos_id_frac" : 0.0,
            "coverage_frac": 0.0,
            "subtask_decay_end_epoch":100,
            "conf_aware":"GaussianNLL",
            "weight_decay": 1e-4
        }
)

add_5folds(
    name_prefix="ST7",
    input_root="/kaggle/input/st7/pytorch/default/1/ST7",
    weights={"x":0.1032625, "y": 0.1365190},
    ttt_folds=[1,2,3,4,5],
    base_config={
        "model": "ST2",
        "feature_set_key" : "ALL",
        "SEQ_LEN": 32,
        "HORIZON" : 60, 
        "MAX_N_PLAYERS":18,
        "device" :"cuda",
        "pos_embed_dim":16,
        "role_embed_dim":8,
        "side_embed_dim":2,
        "rank_embed_dim":6,
        "embed_dim":128,
        "n_heads":8,
        "mlp_hidden_dim":64,
        "n_res_blocks":4,
        "tcn_kernel_size":5,
        "n_tpcnns":5,
        "dropout":0.2,
        "epochs" : 300,
        "batch_size" : 64,
        "aug_frac_targ":0.3,
        "aug_frac_surr":0.3,
        "learning_rate":5e-4,
        "patience": 20,
        "use_rope": True,
        "use_dist_bias":True,
        "use_vision_bias": True,
        "use_offense_bias": True,
        "use_defense_bias": True,
        "reach_ball_frac" : 0.0, 
        "pos_id_frac" : 0.0,
        "coverage_frac": 0.0,
        "subtask_decay_end_epoch":100,
        "conf_aware":"GaussianNLL",
        "weight_decay": 1e-4
    }
)
# add_5folds(
#     name_prefix="ST8",
#     input_root="/kaggle/input/st8/pytorch/default/1/ST8",
#     weights={"x":0.1126058, "y": 0.0215492},
#     ttt_folds=[], 
#     base_config={
#         "model": "ST5",
#         "feature_set_key" : "ALL",
#         "SEQ_LEN": 32,
#         "HORIZON" : 60, 
#         "MAX_N_PLAYERS":18,
#         "device" :"cuda:0",
#         "pos_embed_dim":16,
#         "role_embed_dim":8,
#         "side_embed_dim":2,
#         "rank_embed_dim":6,
#         "embed_dim":256,
#         "n_heads":8,
#         "mlp_hidden_dim":64,
#         "n_res_blocks":4,
#         "tcn_kernel_size":5,
#         "n_tpcnns":5,
#         "dropout":0.2,
#         "epochs" : 300,
#         "batch_size" : 64,
#         "aug_frac_targ":0.3,
#         "aug_frac_surr":0.3,
#         "learning_rate":5e-4,
#         "patience": 20,
#         "use_rope": True,
#         "use_dist_bias":True,
#         "use_vision_bias": True,
#         "use_offense_bias": True,
#         "use_defense_bias": True,
#         "reach_ball_frac" : 0.0, 
#         "pos_id_frac" : 0.0,
#         "coverage_frac": 0.0,
#         "subtask_decay_end_epoch":100,
#         "conf_aware":"GaussianNLL",
#         "weight_decay": 1e-4
#     }
# )
add_5folds(
    name_prefix="ST9",
    input_root="/kaggle/input/st9/pytorch/default/1/ST9",
    weights={"x":0.1263631, "y":0.1250491},
    ttt_folds=[1,2,3,4,5], 
    base_config={
        "model": "ST2",
        "feature_set_key" : "ALL",
        "SEQ_LEN": 32,
        "HORIZON" : 60, 
        "MAX_N_PLAYERS":18,
        "device" :"cuda:1",
        "pos_embed_dim":16,
        "role_embed_dim":8,
        "side_embed_dim":2,
        "rank_embed_dim":6,
        "embed_dim":128,
        "n_heads":4,
        "mlp_hidden_dim":64,
        "n_res_blocks":4,
        "tcn_kernel_size":5,
        "n_tpcnns":5,
        "dropout":0.2,
        "epochs" : 300,
        "batch_size" : 64,
        "aug_frac_targ":0.3,
        "aug_frac_surr":0.3,
        "learning_rate":1e-3,
        "patience": 20,
        "use_rope": True,
        "use_dist_bias":True,
        "use_vision_bias": True,
        "use_offense_bias": True,
        "use_defense_bias": True,
        "reach_ball_frac" : 0.0, 
        "pos_id_frac" : 0.0,
        "coverage_frac": 0.0,
        "subtask_decay_end_epoch":100,
        "conf_aware":"GaussianNLL",
        "weight_decay": 1e-4
    }
)
# --- ST10 ---
add_5folds(
    name_prefix="ST10",
    input_root="/kaggle/input/st10/pytorch/default/1/ST10",
    weights={"x": 0.1246194, "y": 0.1167099},
    ttt_folds=[1,2,3,4,5],
    base_config={
            "model": "ST6",
            "feature_set_key" : "ALL",
            "SEQ_LEN": 32,
            "HORIZON" : 60, 
            "MAX_N_PLAYERS":18,
            "device" :"cuda",
            "pos_embed_dim":16,
            "role_embed_dim":8,
            "side_embed_dim":2,
            "rank_embed_dim":6,
            "embed_dim":256,
            "n_heads":8,
            "mlp_hidden_dim":64,
            "n_res_blocks":4,
            "tcn_kernel_size":5,
            "n_tpcnns":5,
            "dropout":0.2,
            "epochs" : 300,
            "batch_size" : 64,
            "aug_frac_targ":0.3,
            "aug_frac_surr":0.3,
            "learning_rate":5e-4,
            "patience": 20,
            "use_rope": True,
            "use_dist_bias": True,
            "use_vision_bias":  True,
            "use_offense_bias":  True,
            "use_defense_bias":  True,
            "reach_ball_frac" : 0.0, 
            "pos_id_frac" : 0.0,
            "coverage_frac": 0.0,
            "subtask_decay_end_epoch":100,
            "conf_aware":"GaussianNLL",
            "weight_decay": 1e-4
        }
)

add_5folds(
    name_prefix="STSTST",
    input_root="/kaggle/input/ststst/pytorch/default/1/STSTST",
    weights={"x": 0.1303158, "y":0.1370548},
    ttt_folds=[1,2,3,4,5],
    base_config={
        "model": "STSTST",
        "feature_set_key" : "ALL",
        "SEQ_LEN": 32,
        "HORIZON" : 60, 
        "MAX_N_PLAYERS":18,
        "device" :"cuda:0",
        "pos_embed_dim":16,
        "role_embed_dim":8,
        "side_embed_dim":2,
        "rank_embed_dim":6,
        "embed_dim":128,
        "n_heads":4,
        "mlp_hidden_dim":64,
        "n_res_blocks":5,
        "tcn_kernel_size":5,
        "n_txpcnn":7,
        "dropout":0.2,
        "epochs" : 300,
        "batch_size" : 64,
        "aug_frac_targ":0.3,
        "aug_frac_surr":0.3,
        "learning_rate":5e-4,
        "patience": 20,
        "use_rope": True,
        "use_dist_bias": True,
        "use_vision_bias":  True,
        "use_offense_bias":  True,
        "use_defense_bias":  True,
        "reach_ball_frac" : 0.0, 
        "pos_id_frac" : 0.0,
        "coverage_frac": 0.0,
        "subtask_decay_end_epoch":100,
        "conf_aware":"GaussianNLL",
        "weight_decay": 1e-4
    }
)

# --- ST_BERT3 ---
add_5folds(
    name_prefix="ST_BERT3",
    input_root="/kaggle/input/st-bert3/pytorch/default/1/ST_BERT3",
    weights={"x": 0.1163648, "y": 0.1159051},
    ttt_folds=[],
    base_config={
            "model": "ST_BERT",
            "feature_set_key": "ALL",
            "SEQ_LEN": 32,
            "HORIZON": 60,
            "MAX_N_PLAYERS": 18,
            "device": "cuda",
            "pos_embed_dim": 16,
            "role_embed_dim": 8,
            "side_embed_dim": 2,
            "rank_embed_dim": 6,
            "embed_dim": 256,
            "n_heads": 8,
            "mlp_hidden_dim": 64,
            "n_res_blocks": 3,
            "tcn_kernel_size": 5,
            "n_tpcnn": 5,
            "dropout": 0.1,
            "epochs": 300,
            "batch_size": 64,
            "aug_frac_targ": 0.3,
            "aug_frac_surr": 0.3,
            "learning_rate": 1e-3,
            "patience": 15,
            "use_rope": True,
            "use_dist_bias": True,
            "use_vision_bias": True,
            "use_offense_bias": True,
            "use_defense_bias": True,
            "reach_ball_frac": 0.0,
            "pos_id_frac": 0.0,
            "coverage_frac": 0.0,
            "subtask_decay_end_epoch": 100,
            "conf_aware": "GaussianNLL",
            "weight_decay": 1e-4,
        }
)



IDX_X = 14
IDX_Y = 12
IDX_VX = 17
IDX_VY = 18


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOADED_PIPELINES = []  # ロードされたモデル等の情報を格納するリスト

logger = setup_global_logger()

print(f"Loading {len(MODEL_CONFIGS)} models...")

for mc in MODEL_CONFIGS:
    config = mc["config"]

    # 1. Scaler Load
    with open(mc["scaler_path"], "rb") as f:
        scaler = pickle.load(f)

    # 2. Model Init
    model_name = config.get("model", "ST")
    if model_name == "ST2":
        model = ST2(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 2),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            player_kernel_size=config.get("player_kernel_size", 3),
            n_txpcnn=config.get("n_txpcnn", 5),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "ST3":
        model = ST3(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 2),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            player_kernel_size=config.get("player_kernel_size", 3),
            n_txpcnn=config.get("n_txpcnn", 5),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "ST5":
        model = ST5(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 2),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            player_kernel_size=config.get("player_kernel_size", 3),
            n_txpcnn=config.get("n_txpcnn", 5),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "ST6":
        model = ST6(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 2),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            player_kernel_size=config.get("player_kernel_size", 3),
            n_txpcnn=config.get("n_txpcnn", 5),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "STSTST":
        model = STSTST(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 5),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            n_txpcnn=config.get("n_txpcnn", 5),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "ST_Unet":
        model = ST_Unet(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 256),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 2),
            dropout=config.get("dropout", 0.1),
            use_dist_bias=config.get("use_dist_bias", False),
            use_vision_bias=config.get("use_vision_bias", False),
            use_offense_bias=config.get("use_offense_bias", False),
            use_defense_bias=config.get("use_defense_bias", False),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        ).to(DEVICE)
    elif model_name == "ST_BERT":
        model = ST_BERT(
            n_numerical_features=len(FEATURE_SETS[config.get("feature_set_key")]),
            n_positions=len(PLAYER_POSITIONS),
            n_roles=len(PLAYER_ROLE),
            n_sides=3,
            n_ranks=19,
            pos_embed_dim=config.get("pos_embed_dim", 16),
            role_embed_dim=config.get("role_embed_dim", 8),
            side_embed_dim=config.get("side_embed_dim", 2),
            rank_embed_dim=config.get("rank_embed_dim", 6),
            embed_dim=config.get("embed_dim", 128),
            max_n_players=config.get("MAX_N_PLAYERS", 18),
            seq_len=config.get("SEQ_LEN", 32),
            horizon=config.get("HORIZON", 150),
            n_heads=config.get("n_heads", 8),
            n_txpcnn=config.get("n_tpcnn", 5),
            mlp_hidden_dim=config.get("mlp_hidden_dim", 64),
            n_res_blocks=config.get("n_res_blocks", 4),
            temporal_ff_kernel_size=config.get("tcn_kernel_size", 3),
            dropout=config.get("dropout", 0.1),
            use_rope=config.get("use_rope", True),
            use_dist_bias=config.get("use_dist_bias", True),
            use_vision_bias=config.get("use_vision_bias", True),
            use_offense_bias=config.get("use_offense_bias", True),
            use_defense_bias=config.get("use_defense_bias", True),
            normalization_mean=scaler.mean_,
            normalization_std=scaler.scale_,
            idx_x=IDX_X,
            idx_y=IDX_Y,
            idx_vx=IDX_VX,
            idx_vy=IDX_VY,
        )

    # 3. Weights Load
    state_dict = torch.load(mc["model_path"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(state_dict)

    if torch.cuda.device_count() > 1:
        print(f"  [Info] Using {torch.cuda.device_count()} GPUs for {mc['name']}")
    model = nn.DataParallel(model)
    model.to(DEVICE)
    model.eval()

    # 4. Optimizer Setup (Only if TTT is enabled)
    optimizer = None
    if mc["enable_ttt"]:
        # TTT用にパラメータをTrainableにする必要があるか検討
        # 通常は全パラメータあるいは特定層のみ
        model.train()  # TTTのためにtrainモードへ (Dropout等は注意)
        # ※ 推論時は .eval() に戻すが、TTT更新時は .train() にする制御が必要
        optimizer = torch.optim.AdamW(model.parameters(), lr=TTT_LR)
        model.eval()  # 初期状態はeval

    # 5. Store in Pipeline
    LOADED_PIPELINES.append(
        {
            "name": mc["name"],
            "model": model,
            "scaler": scaler,
            "optimizer": optimizer,
            "enable_ttt": mc["enable_ttt"],
            "config": config,
            "n_num_feats": len(
                FEATURE_SETS[config.get("feature_set_key")]
            ),  # 特徴量数を保持
            "weight_x": mc.get("ensemble_weight", {}).get("x", 1.0),
            "weight_y": mc.get("ensemble_weight", {}).get("y", 1.0),
        }
    )
    print(f"Loaded: {mc['name']} (TTT: {mc['enable_ttt']})")

# Cell 12
N_TTA = 5

def predict(
    test: pl.DataFrame, test_input: pl.DataFrame
) -> pl.DataFrame | pd.DataFrame:

    # --- 1. Preprocessing ---
    start_time = time.time()

    df_input = unify_left_direction(test_input)
    df_refs = get_inversion_references(df_input)
    df_input = unrelative_feats(df_input)
    df_input = make_passer_center(df_input)

    df_input = basic_features(df_input)
    df_input = geometric_endpoint(df_input, logger)
    df_input = sequence_features(df_input)
    df_input = player_interaction_features(df_input, logger)
    df_input = more_features(df_input)
    df_input = Age(df_input)

    prep_end_time = time.time()
    print(f"Preprocessing finished. Elapsed: {prep_end_time - start_time:.2f}s")

    cols_to_drop = [
        "player_side",
        "play_direction",
        "player_name",
        "player_birth_date",
        "player_height",
    ]
    actual_cols_to_drop = list(set(df_input.columns) & set(cols_to_drop))
    df_input = df_input.drop(actual_cols_to_drop)

    feature_names_list = [col for col in df_input.columns if col not in ID_COLS]

    categorical_cols = [
        "is_offense",
        "rank_dist_to_ball",
        "player_position",
        "player_role",
    ]
    for col in categorical_cols:
        if col in feature_names_list:
            feature_names_list.remove(col)

    ordered_start = [c for c in ["x", "y"] if c in feature_names_list]
    remaining = [
        c for c in feature_names_list if c not in ordered_start + categorical_cols
    ]

    feature_names_list = ordered_start + remaining + categorical_cols
    N_FEATURES_ALL = len(feature_names_list)

    null_counts_df = df_input.select(remaining).null_count()
    null_counts = null_counts_df.row(0, named=True)
    cols_with_nulls = {col: count for col, count in null_counts.items() if count > 0}

    if not cols_with_nulls:
        print("No nulls found in 'remaining' columns.")
    else:
        print("Nulls found in the following columns (before fill):")
        for col, count in cols_with_nulls.items():
            col_type = df_input.schema[col]
            print(f"  - {col} (Type: {col_type}): {count} nulls")

    schema = {col: df_input[col].dtype for col in remaining}
    bool_cols = [col for col, dtype in schema.items() if dtype == pl.Boolean]
    int_cols = [col for col, dtype in schema.items() if dtype.is_integer()]

    float_cols = [col for col, dtype in schema.items() if dtype.is_float()]

    df_input = df_input.with_columns(
        pl.col(int_cols).fill_null(0),
        pl.col(bool_cols).fill_null(False).cast(pl.Int8),
        pl.col(float_cols).fill_null(0.0),
    )

    # カテゴリカル変数のマッピング
    df_input = df_input.with_columns(
        pl.col("player_position")
        .replace_strict(PLAYER_POSITIONS, default=PLAYER_POSITIONS["UNK"])
        .cast(pl.Int64)
        .alias("player_position"),
        pl.col("player_role")
        .replace_strict(PLAYER_ROLE, default=PLAYER_ROLE["UNK"])
        .cast(pl.Int64)
        .alias("player_role"),
        pl.col("rank_dist_to_ball").sub(1).cast(pl.Int64).alias("rank_dist_to_ball"),
    )

    final_cols = ID_COLS + feature_names_list
    df_input = df_input.select(final_cols)

    numerical_cols = FEATURE_SETS[config["feature_set_key"]]

    # feature_names_list (並び替え済み) に基づいてインデックスを計算
    num_feat_indices = [
        i for i, name in enumerate(feature_names_list) if name in numerical_cols
    ]

    is_off_index = feature_names_list.index("is_offense")
    rank_ball_index = feature_names_list.index("rank_dist_to_ball")
    pos_feat_index = feature_names_list.index("player_position")
    role_feat_index = feature_names_list.index("player_role")

    # --- 5. Prepare Output Counts ---
    output_counts_df = test.group_by(["game_id", "play_id", "nfl_id"]).agg(
        pl.len().alias("n_frames")
    )
    output_counts_map = {
        (row["game_id"], row["play_id"], row["nfl_id"]): row["n_frames"]
        for row in output_counts_df.to_dicts()
    }

    # --- 6. Sequence Generation Loop ---
    list_seq = []
    list_metadata = []
    list_orientations = []
    list_ball_land_xs = []
    list_ball_land_ys = []
    list_num_frames_output = []

    input_frames_dict = {
        k: v
        for k, v in df_input.partition_by(["game_id", "play_id"], as_dict=True).items()
    }

    target_groups = test.select(["game_id", "play_id", "nfl_id"]).unique()

    for game_id, play_id, target_id in target_groups.iter_rows():

        req_frames = output_counts_map.get((game_id, play_id, target_id), 0)
        if req_frames == 0:
            continue

        input_frames = input_frames_dict.get((game_id, play_id))
        if input_frames is None:
            continue

        all_player_ids_in_play = input_frames.get_column("nfl_id").unique().to_list()

        player_seqs = []
        player_oris = []
        player_blx = []
        player_bly = []

        target_player_df = input_frames.filter(pl.col("nfl_id") == target_id).sort(
            "frame_id"
        )
        if target_player_df.is_empty():
            continue

        player_seqs.append(target_player_df[feature_names_list].to_numpy())
        player_oris.append(target_player_df.get_column("o").to_numpy())
        player_blx.append(target_player_df.get_column("ball_land_x").to_numpy())
        player_bly.append(target_player_df.get_column("ball_land_y").to_numpy())

        for pid in all_player_ids_in_play:
            if pid != target_id:
                player_df = input_frames.filter(pl.col("nfl_id") == pid).sort(
                    "frame_id"
                )
                player_seqs.append(player_df[feature_names_list].to_numpy())
                player_oris.append(player_df.get_column("o").to_numpy())
                player_blx.append(player_df.get_column("ball_land_x").to_numpy())
                player_bly.append(player_df.get_column("ball_land_y").to_numpy())

        try:
            seq_data_np = np.stack(player_seqs, axis=0)
            ori_data_np = np.stack(player_oris, axis=0)
            blx_data_np = np.stack(player_blx, axis=0)
            bly_data_np = np.stack(player_bly, axis=0)
        except ValueError:
            continue

        seq_num = seq_data_np[..., num_feat_indices]
        seq_num = np.nan_to_num(seq_num, nan=0.0)

        seq_is_off = seq_data_np[..., is_off_index][..., np.newaxis]
        seq_rank_ball = seq_data_np[..., rank_ball_index][..., np.newaxis]
        seq_pos = seq_data_np[..., pos_feat_index][..., np.newaxis]
        seq_role = seq_data_np[..., role_feat_index][..., np.newaxis]

        new_seq = np.concatenate(
            [seq_num, seq_is_off, seq_rank_ball, seq_pos, seq_role], axis=-1
        )

        list_seq.append(new_seq)
        list_orientations.append(ori_data_np)
        list_ball_land_xs.append(blx_data_np)
        list_ball_land_ys.append(bly_data_np)
        list_num_frames_output.append(req_frames)

        list_metadata.append(
            {
                "game_id": game_id,
                "play_id": play_id,
                "target_nfl_id": int(target_id),
                "n_players": len(all_player_ids_in_play),
                "seq_len": seq_data_np.shape[1],
            }
        )

        # TTT Buffer
        if seq_data_np.shape[1] > 16:
            TTT_BUFFER["seq"].append(new_seq)
            TTT_BUFFER["orientation"].append(ori_data_np)
            TTT_BUFFER["ball_land_x"].append(blx_data_np)
            TTT_BUFFER["ball_land_y"].append(bly_data_np)

    if not list_seq:
        return test.select(["game_id", "play_id", "nfl_id", "frame_id"]).with_columns(
            pl.lit(0.0).alias("x"), pl.lit(0.0).alias("y")
        )

    X_all = np.array(list_seq, dtype=object)
    o_all = np.array(list_orientations, dtype=object)
    ball_land_x_all = np.array(list_ball_land_xs, dtype=object)
    ball_land_y_all = np.array(list_ball_land_ys, dtype=object)
    num_frames_output_all = np.array(list_num_frames_output, dtype=np.int64)

    seq_time = time.time()
    print(f"Sequence creating finished. Elapsed: {seq_time - prep_end_time:.2f}s")

    # --- 7. TTT Update ---
    if len(TTT_BUFFER["seq"]) >= TTT_TRIGGER_SIZE:  # ここを 64 に合わせる
        run_ttt_update_selective()

    ttt_time = time.time()
    print(f"TTT finished. Elapsed: {ttt_time - seq_time:.2f}s")

    # --- 8. Inference Loop (Multi-Model) ---
    all_preds_list = []

    FULL_SEQ_KEYWORDS = ["BERT", "Masked", "FullSeq"]

    for pipeline in LOADED_PIPELINES:
        w_x = pipeline["weight_x"]
        w_y = pipeline["weight_y"]
        model = pipeline["model"]
        scaler = pipeline["scaler"]
        cfg = pipeline["config"]
        model_name = pipeline["name"]

        pred_dataset = Inference_both_dataset(
            metadata=list_metadata,
            seq=X_all,
            orientation=o_all,
            ball_land_x=ball_land_x_all,
            ball_land_y=ball_land_y_all,
            num_frames_to_output=num_frames_output_all,
            scaler=scaler,
            n_num_feats=pipeline["n_num_feats"],
            SEQ_LEN=cfg.get("SEQ_LEN", 32),
            HORIZON=cfg.get("HORIZON", 150),
            MAX_N_PLAYERS=cfg.get("MAX_N_PLAYERS", 18),
        )

        pred_loader = DataLoader(
            pred_dataset,
            batch_size=cfg.get("batch_size", 64),
            shuffle=False,
            num_workers=0,
        )

        if any(k in model_name for k in FULL_SEQ_KEYWORDS):
            input_offset = 1
        else:
            input_offset = 8

        inference_model = model.module if isinstance(model, nn.DataParallel) else model
        with torch.no_grad():
            for batch in tqdm(
                pred_loader, desc=f"Inf: {pipeline['name']}", disable=True
            ):
                metadata_batch = batch[0]

                # Fetch inputs based on calculated offset
                num_feat = batch[input_offset].to(DEVICE)
                is_off = batch[input_offset + 1].to(DEVICE)
                rank_ball = batch[input_offset + 2].to(DEVICE)
                pos_ids = batch[input_offset + 3].to(DEVICE)
                role_ids = batch[input_offset + 4].to(DEVICE)
                temporal_mask = batch[input_offset + 5].to(DEVICE)
                orientations = batch[input_offset + 6].to(DEVICE)

                # Common items (Indices fixed)
                spatial_mask = batch[15].to(DEVICE)
                last_xy = batch[18].to(DEVICE)
                n_frames_out_batch = batch[25].to(DEVICE)

                accum_traj_preds = None

                for tta_i in range(N_TTA):
                    B, N, _, _ = num_feat.shape
                    perm = torch.randperm(N - 1, device=DEVICE) + 1
                    # [0, perm...] というインデックスを作成
                    indices = torch.cat([torch.zeros(1, device=DEVICE, dtype=torch.long), perm])
                    
                    curr_num_feat = num_feat[:, indices,:,:]
                    curr_pos_ids = pos_ids[:, indices,:]
                    curr_role_ids = role_ids[:, indices,:]
                    curr_spatial_mask = spatial_mask[:, indices]
                    curr_temporal_mask = temporal_mask[:, indices,:]
                    curr_is_off = is_off[:, indices,:]
                    curr_rank_ball = rank_ball[:, indices,:]
                    curr_orientations = orientations[:, indices,:]

                    traj_preds, _, _, _, _ = inference_model(
                        curr_num_feat,
                        curr_pos_ids,
                        curr_role_ids,
                        curr_spatial_mask,
                        curr_temporal_mask,
                        curr_is_off,
                        curr_rank_ball,
                        curr_orientations,
                    )
                    if torch.isnan(traj_preds).any() or torch.isinf(traj_preds).any():
                        # 1. 犯人のモデル名をログに出す
                        if DEBUG_LOGGED_PLAY or True: # 必要ならフラグで制御
                            print(f"⚠️ [NaN ALERT] Model: {pipeline['name']} generated NaNs or Infs!")
                            print(f"   - Input has NaN?: {torch.isnan(curr_num_feat).any().item()}")
                            print(f"   - Max Pred Value: {torch.max(traj_preds).item()}")
                        
                        # 2. 強制的に 0.0 に置換して、後段の SavGol フィルタでのクラッシュを防ぐ
                        traj_preds = torch.nan_to_num(traj_preds, nan=0.0, posinf=0.0, neginf=0.0)
                    if accum_traj_preds is None:
                            accum_traj_preds = traj_preds
                    else:
                        accum_traj_preds += traj_preds

                avg_traj_preds = accum_traj_preds / N_TTA

                target_player_preds = avg_traj_preds + last_xy.unsqueeze(1)
                target_player_preds_cpu = target_player_preds.cpu().numpy()
                n_frames_out_cpu = n_frames_out_batch.cpu().numpy()

                batch_size = target_player_preds.shape[0]

                for b_idx in range(batch_size):
                    gid = metadata_batch["game_id"][b_idx].item()
                    pid = metadata_batch["play_id"][b_idx].item()
                    nid = metadata_batch["target_nfl_id"][b_idx].item()

                    sample_horizon = n_frames_out_cpu[b_idx]

                    for t_idx in range(sample_horizon):
                        frame_id = t_idx + 1
                        all_preds_list.append(
                            {
                                "game_id": gid,
                                "play_id": pid,
                                "nfl_id": nid,
                                "frame_id": frame_id,
                                "x": target_player_preds_cpu[b_idx, t_idx, 0],
                                "y": target_player_preds_cpu[b_idx, t_idx, 1],
                                "w_x": w_x,
                                "w_y": w_y,
                            }
                        )
        inf_time = time.time()
        print(f"Inference {model_name} finished. Elapsed: {inf_time - ttt_time:.2f}s")
        ttt_time = inf_time

    # --- 9. Ensemble & Post-processing ---
    if not all_preds_list:
        return test.select(["game_id", "play_id", "nfl_id", "frame_id"]).with_columns(
            pl.lit(0.0).alias("x"), pl.lit(0.0).alias("y")
        )

    # === RidgeCV用の設定値 (学習結果から値をコピーしてください) ===
    # 例: intercept_x = 1.25, intercept_y = -0.5 など
    RIDGE_INTERCEPT_X = 0.0  # ここに int_x の値を入れる
    RIDGE_INTERCEPT_Y = 0.0  # ここに int_y の値を入れる
    # ========================================================

    df_pred_all_folds = pl.DataFrame(all_preds_list)

    # 【変更点】RidgeCVアンサンブル (線形結合 + 切片)
    # ※ w_x, w_y には RidgeCVの係数(coef_) が入っている前提です
    df_pred_ensembled = df_pred_all_folds.group_by(
        ["game_id", "play_id", "nfl_id", "frame_id"]
    ).agg(
        # 変更: 単純な積和 (係数を掛けて足す)。重みの和で割らない。
        (pl.col("x") * pl.col("w_x") / 5.0).sum().alias("x"),
        (pl.col("y") * pl.col("w_y") / 5.0).sum().alias("y"),
    )

    # 【変更点】切片(Intercept)の加算
    df_pred_ensembled = df_pred_ensembled.with_columns(
        (pl.col("x") + RIDGE_INTERCEPT_X).alias("x"),
        (pl.col("y") + RIDGE_INTERCEPT_Y).alias("y"),
    )

    df_pred_inverted = invert_predictions(df_pred_ensembled, df_refs)

    df_pred_inverted = df_pred_inverted.sort(["game_id", "play_id", "nfl_id", "frame_id"])
    
    processed_dfs = []
    
    # 2. 選手ごとの軌道 (Trajectory) に分割して処理
    # 推論時のループ回数は少ないため、Pythonループで処理してもオーバーヘッドは許容範囲内です
    group_keys = ["game_id", "play_id", "nfl_id"]
    for _, df_traj in df_pred_inverted.group_by(group_keys, maintain_order=True):
        
        # 座標データを取得 (Shape: [Sequence_Len, 2])
        coords = df_traj.select(["x", "y"]).to_numpy()
        seq_len = coords.shape[0]
        
        # SavGolフィルタはデータ点数が少ないとエラーになるためチェック
        # (window_length=11 なので、それより極端に少ない場合は除外するか、関数側で対処が必要)
        if seq_len > 3:
            # post_process_batch は [Batch, Horizon, 2] を期待するので次元を拡張
            preds_input = coords.reshape(1, seq_len, 2)
            n_frames_input = np.array([seq_len]) # 全フレーム有効として扱う
            
            # スムージングとクリッピングを実行
            # 戻り値も [1, Sequence_Len, 2] になっています
            processed_np = post_process_batch(preds_input, n_frames_input)
            
            processed_coords = processed_np[0] # -> [Sequence_Len, 2]
            
            # 結果で値を更新
            df_processed = df_traj.with_columns([
                pl.Series("x", processed_coords[:, 0]),
                pl.Series("y", processed_coords[:, 1])
            ])
        else:
            # データが少なすぎる場合はクリッピングのみ適用 (post_process_batchを通さない)
            df_processed = df_traj.with_columns(
                pl.col("x").clip(FIELD_X_MIN, FIELD_X_MAX),
                pl.col("y").clip(FIELD_Y_MIN, FIELD_Y_MAX),
            )
            
        processed_dfs.append(df_processed)
    
    # 分割したデータを再結合
    if processed_dfs:
        df_pred_inverted = pl.concat(processed_dfs)

    # ------------------------------------------------------------------

    submission_cols = [col for col in test.columns if col not in ["x", "y"]]

    final_submission = test.select(submission_cols).join(
        df_pred_inverted, on=["game_id", "play_id", "nfl_id", "frame_id"], how="left"
    )

    group_cols = ["game_id", "play_id", "nfl_id"]
    final_submission = final_submission.with_columns(
        pl.col("x").forward_fill().over(group_cols),
        pl.col("y").forward_fill().over(group_cols),
    )

    final_submission = final_submission.with_columns(
        pl.col("x").fill_null(0.0), pl.col("y").fill_null(0.0)
    )

    end_time = time.time()
    print(f"Prediction finished. Elapsed: {end_time - start_time:.2f}s")

    return final_submission.select(["x", "y"])


inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway(
        ("/kaggle/input/nfl-big-data-bowl-2026-prediction/",)
    )

# Cell 13
# import os
# import logging
# import numpy as np
# import polars as pl
# from sklearn.metrics import mean_squared_error
# from tqdm import tqdm
# import time

# # ---------------------------------------------------------
# # データの読み込み
# # ---------------------------------------------------------
# # パスは環境に合わせて調整してください
# test_input = pl.read_csv("/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv")
# test_output = pl.read_csv("/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w01.csv")

# # ---------------------------------------------------------
# # ログ設定 (シミュレーション中はINFOを表示してTTTの動作を確認する)
# # ---------------------------------------------------------
# logger = logging.getLogger()
# logger.setLevel(logging.INFO)
# # ログがうるさすぎる場合は logging.ERROR に変更してください

# # ---------------------------------------------------------
# # シミュレーション実行 (プレイごとにループ)
# # ---------------------------------------------------------
# print("Starting Play-by-Play Simulation...")

# # 1. ユニークな (game_id, play_id) のリストを作成
# unique_plays = (
#     test_output.select(["game_id", "play_id"]).unique().sort(["game_id", "play_id"])
# )
# n_plays = len(unique_plays)

# all_preds = []
# total_inference_time = 0
# max_time = 0

# # プログレスバーで進捗を表示
# for row in tqdm(unique_plays.iter_rows(named=True), total=n_plays, desc="Simulating"):
#     g_id = row["game_id"]
#     p_id = row["play_id"]

#     # 2. そのプレイだけのデータを切り出す (APIからデータが渡される動作を模倣)
#     # ※ Polarsのfilterは高速ですが、ループ回数が多いとオーバーヘッドになります。
#     # 　 本番APIはPandasで渡してくることが多いですが、ここではPolarsのまま処理します。
#     batch_test = test_output.filter(
#         (pl.col("game_id") == g_id) & (pl.col("play_id") == p_id)
#     )
#     batch_input = test_input.filter(
#         (pl.col("game_id") == g_id) & (pl.col("play_id") == p_id)
#     )

#     # 3. predictを呼び出す
#     start = time.time()

#     # -------------------------------------------------------
#     # ここであなたの predict 関数が呼ばれます
#     # TTTのバッファ蓄積 -> 更新 -> 推論 がこの中で行われます
#     # -------------------------------------------------------
#     batch_pred = predict(batch_test, batch_input)

#     end = time.time()
#     inf_time = end - start 
#     if inf_time > max_time:
#         max_time = inf_time
#         print(f"MAX SPENT TIME: {max_time:4f}s")
#     total_inference_time += end - start

#     # 4. 結果を保存
#     all_preds.append(batch_pred)

# # 5. 全プレイの結果を結合
# final_preds = pl.concat(all_preds)

# print(f"\nSimulation Finished.")
# print(f"Total Processing Time: {total_inference_time:.2f}s")
# print(f"Avg Time per Play    : {total_inference_time / n_plays:.4f}s")
# print(f"MAX SPENT TIME: {max_time:4f}s")

# # ---------------------------------------------------------
# # 評価指標の計算
# # ---------------------------------------------------------

# # 行の順序が変わっている可能性があるため、game_id, play_id, nfl_id, frame_id でソートして整合性を取る
# # (predictの実装によっては順序が維持されますが、安全のため)
# keys = ["game_id", "play_id", "nfl_id", "frame_id"]

# # 正解データと予測データを結合して整列
# # test_outputにある正解座標(x, y)と、予測結果の(x, y)を比較するため、joinを使います
# # final_predsには [game_id, play_id, nfl_id, frame_id, x, y] が返ってきている前提で、
# # ID列がない場合は、test_outputの順序通り結合されていると仮定して検証します。

# # 今回のpredict関数は ID列を持たずに x, y だけを返す仕様（return final_submission.select(["x", "y"])）
# # になっている場合、行数が一致していればそのまま結合できますが、
# # シミュレーションでリストに追加していったため、順序は unique_plays のループ順になっています。
# # したがって、正解データ側も同じ順序で並べ替える必要があります。

# # 簡便のため、ここでは unique_plays のループ順に正解データを再構築します
# ground_truth_list = []
# for row in unique_plays.iter_rows(named=True):
#     g_id = row["game_id"]
#     p_id = row["play_id"]
#     batch_gt = test_output.filter(
#         (pl.col("game_id") == g_id) & (pl.col("play_id") == p_id)
#     )
#     ground_truth_list.append(batch_gt)

# ground_truth_sorted = pl.concat(ground_truth_list)

# # numpy化
# y_true_x = ground_truth_sorted.get_column("x").to_numpy()
# y_true_y = ground_truth_sorted.get_column("y").to_numpy()
# y_pred_x = final_preds.get_column("x").to_numpy()
# y_pred_y = final_preds.get_column("y").to_numpy()

# # RMSE計算
# rmse_x = np.sqrt(mean_squared_error(y_true_x, y_pred_x))
# rmse_y = np.sqrt(mean_squared_error(y_true_y, y_pred_y))
# rmse_combined = np.sqrt(
#     mean_squared_error(
#         np.column_stack((y_true_x, y_true_y)), np.column_stack((y_pred_x, y_pred_y))
#     )
# )

# print("-" * 30)
# print(f"RMSE (X)       : {rmse_x:.4f}")
# print(f"RMSE (Y)       : {rmse_y:.4f}")
# print(f"RMSE (Combined): {rmse_combined:.4f}")
# print("-" * 30)
