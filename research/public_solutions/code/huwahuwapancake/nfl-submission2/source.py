# Cell 0
import os
import sys

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# コンペデータのパス
DATA_DIR = "/kaggle/input/nfl-big-data-bowl-2026-prediction"

# evaluation API のモジュールを import できるようにする（存在する場合）
sys.path.append(DATA_DIR)
try:
    from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
    HAS_EVAL_SERVER = True
except ModuleNotFoundError:
    NFLInferenceServer = None
    HAS_EVAL_SERVER = False
    print(
        "WARNING: kaggle_evaluation が見つかりません。"
        "ローカル（Kaggle 以外）で実行している場合は正常です："
        "推論サーバーと submission.csv の自動生成は動作しません。"
    )

# 再現性のため seed 固定
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("=" * 70)
print("NFL BIG DATA BOWL 2026 - LGBM+MLP v6 (ballistic + neighbor feats, Eval API)")
print("=" * 70)

# ======================== FEATURE LISTS ===========================
FEATURES = [
    # 現在状態のジオメトリ
    "x_last", "y_last",
    "s", "a", "o", "dir",

    # フィールド座標系での速度・加速度成分
    "vx", "vy",
    "ax_comp", "ay_comp",
    "dir_sin", "dir_cos",
    "o_sin", "o_cos",

    # パス直前の最後のステップ（動的特徴）
    "last_step_dx", "last_step_dy",
    "last_step_dist", "last_step_speed",
    "ds_last", "da_last",
    "d_dir_last", "d_o_last",

    # 時間特徴
    "frame_offset", "time_offset",
    "num_frames_output",          # 飛球時間の総フレーム数
    "frac_of_flight",             # そのフレームが飛球時間のどの割合か
    "frames_left",                # 着地まで残りフレーム数
    "time_to_land",               # 着地までの時間（秒）
    "remaining_flight_frac",      # 残り飛球割合

    # ボール着地点との関係
    "dist_to_ball_land",
    "angle_to_ball_land",
    "dist_to_ball_land_per_frame",  # フレームあたりの着地点までの距離
    "cos_dir_to_ball",              # 走行方向がどれだけボール方向を向くか
    "cos_orient_to_ball",           # 体の向きがどれだけボール方向を向くか
    "req_speed_to_ball",
    "speed_minus_req",
    "last_step_speed_minus_req",

    # 弾道的特徴：着地点時のプレイヤー運動の射影
    "proj_x_vel", "proj_y_vel",
    "proj_x_acc", "proj_y_acc",
    "proj_vel_dx_to_ball", "proj_vel_dy_to_ball",
    "proj_acc_dx_to_ball", "proj_acc_dy_to_ball",
    "dist_proj_vel_to_ball", "dist_proj_acc_to_ball",

    # x方向標準化
    "x_std",                      # 右方向に統一した x
    "ball_land_x_std",            # 着地点の標準化 x
    "dx_to_land_std",             # 標準化座標での着地点まで x 差分
    "dy_to_land",                 # 着地点まで y 差分

    # フィールド位置（幅・縦）
    "dist_to_sideline",           # サイドラインまでの最短距離
    "dist_to_center",             # 中央ライン(y)までの距離
    "yardline_100",               # [0,100] にトリミング済みのヤードライン
    "yardline_norm",              # 正規化ヤードライン [0,1]
    "dist_to_endzone",            # エンドゾーンまでの距離

    # ターゲットレシーバー情報
    "dist_to_target_last",
    "dx_to_target_last",
    "dy_to_target_last",
    "angle_to_target",
    "cos_dir_to_target",
    "cos_orient_to_target",
    "is_target",

    # プレイ/選手のコンテキスト
    "absolute_yardline_number",
    "player_height", "player_weight",
    "bmi",

    # 近傍プレイヤー環境
    "min_dist_any",
    "min_dist_teammate",
    "min_dist_opponent",
]

# カテゴリ特徴：飛球フェーズを離散化したものを追加
CAT_FEATS = ["player_role", "player_side", "play_direction", "frame_bin"]

# 「パス直前の最後の観測」から読み取るカラム
BASE_COLS = [
    "game_id", "play_id", "nfl_id",
    "x_last", "y_last",
    "x_prev", "y_prev",
    "s", "a", "o", "dir",
    "s_prev", "a_prev", "o_prev", "dir_prev",
    "player_role", "player_side",
    "num_frames_output",
    "ball_land_x", "ball_land_y",
    "target_last_x", "target_last_y", "target_nfl_id",
    "play_direction",
    "absolute_yardline_number",
    "player_height", "player_weight",
    "player_to_predict",          # train かどうか判別用

    # 近傍特徴
    "min_dist_any",
    "min_dist_teammate",
    "min_dist_opponent",
]

# predict() が使うグローバルモデル
MODEL_DX_LGBM = None
MODEL_DY_LGBM = None
MODEL_DX_MLP = None
MODEL_DY_MLP = None
MLP_SCALER = None
MLP_COLUMNS = None

# ======================== DATA LOADING ===========================
def load_train(data_dir: str):
    """train の input / output を週ごとに読み込みます。"""
    train_dir = os.path.join(data_dir, "train")
    df_in_list = []
    df_out_list = []

    print("\n[1/3] トレーニング input / output を読み込み中...")
    for w in range(1, 19):
        ip = os.path.join(train_dir, f"input_2023_w{w:02d}.csv")
        op = os.path.join(train_dir, f"output_2023_w{w:02d}.csv")
        if os.path.exists(ip) and os.path.exists(op):
            df_i = pd.read_csv(ip)
            df_o = pd.read_csv(op)
            df_in_list.append(df_i)
            df_out_list.append(df_o)
            print(f" Week {w:02d}: input {df_i.shape}, output {df_o.shape}")
        else:
            print(f" Week {w:02d}: ファイルが見つからないためスキップします")

    if not df_in_list or not df_out_list:
        raise FileNotFoundError(
            f"{train_dir} に train CSV ファイルがありません。"
            "Kaggle の Data タブで `nfl-big-data-bowl-2026-prediction` が追加されているか確認してください。"
        )

    df_in = pd.concat(df_in_list, ignore_index=True)
    df_out = pd.concat(df_out_list, ignore_index=True)
    print("Train inputs:", df_in.shape, "train outputs:", df_out.shape)
    return df_in, df_out

# ======================== FEATURE ENGINEERING ====================
def height_to_inches(ht):
    """身長を '6-2' の形式からインチに変換する（例: 6*12 + 2）。"""
    if isinstance(ht, str) and "-" in ht:
        try:
            feet, inches = ht.split("-")
            return int(feet) * 12 + int(inches)
        except Exception:
            return np.nan
    return np.nan


def add_neighbor_features(df_last: pd.DataFrame) -> pd.DataFrame:
    """
    最後の pre-throw フレームにおける周囲特徴量:
    - min_dist_any: 任意の他プレイヤーまでの最短距離
    - min_dist_teammate: 同じサイド（Offense/Defense）のプレイヤーまでの最短距離
    - min_dist_opponent: 相手サイドのプレイヤーまでの最短距離
    """
    df_last = df_last.copy()

    def per_play(group: pd.DataFrame) -> pd.DataFrame:
        coords = group[["x_last", "y_last"]].to_numpy(dtype=float)
        n = coords.shape[0]
        if n <= 1:
            group["min_dist_any"] = 0.0
            group["min_dist_teammate"] = 0.0
            group["min_dist_opponent"] = 0.0
            return group

        # 全ペアの距離行列を計算
        dists = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1))

        # 自分自身との距離は無限大扱いにして除外
        np.fill_diagonal(dists, np.inf)

        min_any = dists.min(axis=1)

        side = group.get("player_side")
        if side is None:
            # player_side がない場合はすべて同一扱い
            group["min_dist_any"] = np.where(np.isfinite(min_any), min_any, 0.0)
            group["min_dist_teammate"] = group["min_dist_any"]
            group["min_dist_opponent"] = group["min_dist_any"]
            return group

        side_vals = side.to_numpy()
        same_mask = side_vals[:, None] == side_vals[None, :]
        opp_mask = ~same_mask

        d_same = np.where(same_mask, dists, np.inf)
        d_opp = np.where(opp_mask, dists, np.inf)

        min_same = d_same.min(axis=1)
        min_opp = d_opp.min(axis=1)

        group["min_dist_any"] = np.where(np.isfinite(min_any), min_any, 0.0)
        group["min_dist_teammate"] = np.where(np.isfinite(min_same), min_same, 0.0)
        group["min_dist_opponent"] = np.where(np.isfinite(min_opp), min_opp, 0.0)
        return group

    df_last = df_last.groupby(["game_id", "play_id"], group_keys=False).apply(per_play)
    return df_last


def prepare_last_obs(df: pd.DataFrame) -> pd.DataFrame:
    """
    (game_id, play_id, nfl_id) ごとに最後の観測行を取得し、
    その直前の状態（x_prev, y_prev, s_prev, a_prev, dir_prev, o_prev）を計算する。
    また、身長のインチ変換と周囲特徴量の追加も行う。
    """
    df_sorted = (
        df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"])
          .reset_index(drop=True)
    )
    group_keys = ["game_id", "play_id", "nfl_id"]

    # 1フレーム前の特徴を計算
    for col in ["x", "y", "s", "a", "o", "dir"]:
        df_sorted[f"{col}_prev"] = df_sorted.groupby(group_keys)[col].shift(1)

    # 最終フレームを取得
    df_last = (
        df_sorted
        .groupby(group_keys, as_index=False)
        .last()
    )
    df_last = df_last.rename(columns={"x": "x_last", "y": "y_last"})

    # 身長をインチに変換
    if "player_height" in df_last.columns:
        df_last["player_height"] = df_last["player_height"].apply(height_to_inches)
    else:
        df_last["player_height"] = np.nan

    # 周囲の特徴量を追加
    df_last = add_neighbor_features(df_last)

    return df_last


def add_target_info(df_last: pd.DataFrame) -> pd.DataFrame:
    """
    各プレイに対して Targeted Receiver の座標を追加し、
    各プレイヤーが「ターゲット選手がどこにいたか」を把握できるようにする。
    """
    mask_target = df_last.get("player_role", "") == "Targeted Receiver"
    targets = df_last.loc[
        mask_target,
        ["game_id", "play_id", "nfl_id", "x_last", "y_last"],
    ].copy()

    targets = targets.rename(
        columns={
            "nfl_id": "target_nfl_id",
            "x_last": "target_last_x",
            "y_last": "target_last_y",
        }
    )

    df_last = df_last.merge(
        targets[["game_id", "play_id", "target_last_x", "target_last_y", "target_nfl_id"]],
        on=["game_id", "play_id"],
        how="left",
    )
    return df_last


def _angle_diff_deg(a_deg, b_deg):
    """角度差（度数法）を [-180, 180] の範囲で返す。"""
    diff = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return diff

def create_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    特徴量を構築する。

    本関数で生成する特徴量は以下の通り：

    - 最後のステップの動き（dx/dy、速度や角度の差分）
    - 時間的特徴（frame_offset / time_offset / frac_of_flight / frames_left / time_to_land）
    - ボール着地点およびターゲットレシーバーへの距離・角度
    - ボール着地点に到達するために必要な速度と、現在速度との差
    - 速度・加速度の成分分解および角度系特徴
    - ボール着地点までの飛球時間を使ったプレイヤー軌道予測（速度＋加速度）
    - プレイ方向に合わせて標準化した座標
    - フィールド上の位置特徴（横幅・奥行き）
    - is_target フラグ、BMI、周囲関連の特徴
    - is_train=True の場合は学習ターゲット（dx, dy）を作成する
    """

    df = df.copy()

    # -------- 基本量と角度の取得 --------
    s = df["s"].fillna(0.0)
    a = df["a"].fillna(0.0)
    dir_deg = df["dir"].fillna(0.0)
    o_deg = df["o"].fillna(0.0)
    dir_rad = np.deg2rad(dir_deg)
    o_rad = np.deg2rad(o_deg)

    # -------- 速度と加速度の成分分解 --------
    df["vx"] = s * np.cos(dir_rad)
    df["vy"] = s * np.sin(dir_rad)
    df["ax_comp"] = a * np.cos(dir_rad)
    df["ay_comp"] = a * np.sin(dir_rad)

    df["dir_sin"] = np.sin(dir_rad)
    df["dir_cos"] = np.cos(dir_rad)
    df["o_sin"] = np.sin(o_rad)
    df["o_cos"] = np.cos(o_rad)

    # -------- パス前の最後のステップの動き --------
    if "x_prev" in df.columns:
        dx_last = (df["x_last"] - df["x_prev"]).fillna(0.0)
        dy_last = (df["y_last"] - df["y_prev"]).fillna(0.0)
        df["last_step_dx"] = dx_last
        df["last_step_dy"] = dy_last
        df["last_step_dist"] = np.sqrt(dx_last ** 2 + dy_last ** 2)
        # データは 10 フレーム / 秒
        df["last_step_speed"] = df["last_step_dist"] * 10.0
    else:
        df["last_step_dx"] = 0.0
        df["last_step_dy"] = 0.0
        df["last_step_dist"] = 0.0
        df["last_step_speed"] = 0.0

    if "s_prev" in df.columns:
        df["ds_last"] = (df["s"] - df["s_prev"]).fillna(0.0)
    else:
        df["ds_last"] = 0.0

    if "a_prev" in df.columns:
        df["da_last"] = (df["a"] - df["a_prev"]).fillna(0.0)
    else:
        df["da_last"] = 0.0

    if "dir_prev" in df.columns:
        df["d_dir_last"] = _angle_diff_deg(df["dir"], df["dir_prev"]).fillna(0.0)
    else:
        df["d_dir_last"] = 0.0

    if "o_prev" in df.columns:
        df["d_o_last"] = _angle_diff_deg(df["o"], df["o_prev"]).fillna(0.0)
    else:
        df["d_o_last"] = 0.0

    # -------- 飛球時間 / フレームオフセット --------
    df["frame_offset"] = df["frame_id"]
    df["time_offset"] = df["frame_offset"] / 10.0  # 10 フレーム / 秒

    if "num_frames_output" in df.columns:
        nfo = df["num_frames_output"].replace(0, np.nan)
        df["frac_of_flight"] = (df["frame_offset"] / nfo).clip(lower=0, upper=1).fillna(0.0)
        df["frames_left"] = (nfo - df["frame_offset"]).clip(lower=0).fillna(0.0)
    else:
        df["frac_of_flight"] = 0.0
        df["frames_left"] = 0.0

    df["time_to_land"] = df["frames_left"] / 10.0
    df["remaining_flight_frac"] = (1.0 - df["frac_of_flight"]).clip(lower=0.0, upper=1.0)

    # -------- LGBM 用に飛球フェーズを粗くカテゴリ化 --------
    df["frame_bin"] = 0
    df.loc[df["frac_of_flight"] > 0.33, "frame_bin"] = 1
    df.loc[df["frac_of_flight"] > 0.66, "frame_bin"] = 2

    # -------- ボール着地点との幾何情報 --------
    df["dist_to_ball_land"] = np.sqrt(
        (df["ball_land_x"] - df["x_last"]) ** 2 +
        (df["ball_land_y"] - df["y_last"]) ** 2
    )
    df["angle_to_ball_land"] = np.arctan2(
        df["ball_land_y"] - df["y_last"],
        df["ball_land_x"] - df["x_last"],
    )

    frames_left_safe = df["frames_left"].replace(0, np.nan)
    df["dist_to_ball_land_per_frame"] = (
        df["dist_to_ball_land"] / frames_left_safe
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    df["cos_dir_to_ball"] = np.cos(df["angle_to_ball_land"] - dir_rad)
    df["cos_orient_to_ball"] = np.cos(df["angle_to_ball_land"] - o_rad)

    # 必要速度と現在速度との差
    time_to_land_safe = df["time_to_land"].replace(0, np.nan)
    df["req_speed_to_ball"] = (
        df["dist_to_ball_land"] / time_to_land_safe
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    df["speed_minus_req"] = s - df["req_speed_to_ball"]
    df["last_step_speed_minus_req"] = df["last_step_speed"] - df["req_speed_to_ball"]

    # -------- ボール着地時点の予測位置（速度／加速度） --------
    dt = df["time_to_land"]

    # 速度のみ
    df["proj_x_vel"] = df["x_last"] + df["vx"] * dt
    df["proj_y_vel"] = df["y_last"] + df["vy"] * dt

    # 速度 + 加速度
    df["proj_x_acc"] = df["x_last"] + df["vx"] * dt + 0.5 * df["ax_comp"] * (dt ** 2)
    df["proj_y_acc"] = df["y_last"] + df["vy"] * dt + 0.5 * df["ay_comp"] * (dt ** 2)

    # ボール着地点との差分
    df["proj_vel_dx_to_ball"] = df["ball_land_x"] - df["proj_x_vel"]
    df["proj_vel_dy_to_ball"] = df["ball_land_y"] - df["proj_y_vel"]
    df["proj_acc_dx_to_ball"] = df["ball_land_x"] - df["proj_x_acc"]
    df["proj_acc_dy_to_ball"] = df["ball_land_y"] - df["proj_y_acc"]

    df["dist_proj_vel_to_ball"] = np.sqrt(
        df["proj_vel_dx_to_ball"] ** 2 + df["proj_vel_dy_to_ball"] ** 2
    )
    df["dist_proj_acc_to_ball"] = np.sqrt(
        df["proj_acc_dx_to_ball"] ** 2 + df["proj_acc_dy_to_ball"] ** 2
    )

    # -------- プレイ方向に合わせた座標の標準化 --------
    play_dir = df.get("play_direction", "right").fillna("right")
    is_left = (play_dir == "left").astype(int)

    df["x_std"] = np.where(is_left == 1, 120.0 - df["x_last"], df["x_last"])
    df["ball_land_x_std"] = np.where(
        is_left == 1, 120.0 - df["ball_land_x"], df["ball_land_x"]
    )

    df["dx_to_land_std"] = df["ball_land_x_std"] - df["x_std"]
    df["dy_to_land"] = df["ball_land_y"] - df["y_last"]

    # -------- フィールドの幅・奥行きに関する特徴 --------
    df["dist_to_sideline"] = np.minimum(df["y_last"], 53.3 - df["y_last"])
    df["dist_to_center"] = np.abs(df["y_last"] - 53.3 / 2.0)

    yard = df["absolute_yardline_number"].fillna(50.0)
    yard_100 = yard.clip(lower=0.0, upper=100.0)
    df["yardline_100"] = yard_100
    df["yardline_norm"] = yard_100 / 100.0
    df["dist_to_endzone"] = 100.0 - yard_100

    # -------- ターゲットレシーバー関連 --------
    df["dist_to_target_last"] = np.sqrt(
        (df["target_last_x"] - df["x_last"]) ** 2 +
        (df["target_last_y"] - df["y_last"]) ** 2
    )

    df["dx_to_target_last"] = df["target_last_x"] - df["x_last"]
    df["dy_to_target_last"] = df["target_last_y"] - df["y_last"]

    df["angle_to_target"] = np.arctan2(
        df["target_last_y"] - df["y_last"],
        df["target_last_x"] - df["x_last"],
    )

    df["cos_dir_to_target"] = np.cos(df["angle_to_target"] - dir_rad)
    df["cos_orient_to_target"] = np.cos(df["angle_to_target"] - o_rad)

    df["is_target"] = (df["nfl_id"] == df["target_nfl_id"]).astype(int)

    # -------- プレイヤーの体格（BMI） --------
    h = df["player_height"].replace(0, np.nan)
    w = df["player_weight"].replace(0, np.nan)
    df["bmi"] = (703.0 * (w / (h ** 2))).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # -------- 学習用ターゲット（train のみ） --------
    if is_train:
        df["dx"] = df["x"] - df["x_last"]
        df["dy"] = df["y"] - df["y_last"]

    return df

def prepare_train(df_in: pd.DataFrame, df_out: pd.DataFrame) -> pd.DataFrame:
    """学習用データセットを作成する関数。player_to_predict==True の選手のみで学習を行う。"""
    print("\n[2/3] 学習用特徴量を準備中...")

    # 最後の観測データを作成
    last_obs = prepare_last_obs(df_in)

    # 目的変数（ターゲット）に関する情報を追加
    last_obs = add_target_info(last_obs)

    # BASE_COLS のうち、実際に last_obs に存在する列だけを残す
    cols_to_keep_existing = [c for c in BASE_COLS if c in last_obs.columns]

    # df_out と last_obs の必要な列を結合
    train = df_out.merge(
        last_obs[cols_to_keep_existing],
        on=["game_id", "play_id", "nfl_id"],
        how="left",
    )

    # 特徴量生成
    train = create_features(train, is_train=True)

    # --- player_to_predict==True の選手だけを残すフィルタリング ---
    if "player_to_predict" in train.columns:
        before = len(train)
        train = train[train["player_to_predict"].astype(bool)].copy()
        after = len(train)
        print(f" player_to_predict==True にフィルタリング: {before} -> {after} 行")

    return train

# ======================== モデル学習 ==========================
def train_models(train: pd.DataFrame):
    """
    2つの LGBM モデル（dx, dy）と、残差を学習する MLP を学習する。
    最終的な予測値 = LGBM + 0.5 * MLP_residual
    """
    global MODEL_DX_LGBM, MODEL_DY_LGBM
    global MODEL_DX_MLP, MODEL_DY_MLP
    global MLP_SCALER, MLP_COLUMNS

    print("\n[3/3] モデル学習中...")

    # すべての特徴量が存在することを保証（なければデフォルト値で追加）
    for col in FEATURES:
        if col not in train.columns:
            train[col] = 0.0
    for col in CAT_FEATS:
        if col not in train.columns:
            train[col] = "unknown"

    # 入力 X を構築
    X = train[FEATURES + CAT_FEATS].copy()
    for c in CAT_FEATS:
        X[c] = X[c].astype("category")

    y_dx = train["dx"].values
    y_dy = train["dy"].values

    # -------- LGBM の基本モデル（dx, dy） --------
    lgbm_params = dict(
        objective="regression",
        boosting_type="gbdt",
        n_estimators=1600,
        learning_rate=0.04,
        num_leaves=127,
        min_data_in_leaf=80,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=1,
        reg_alpha=0.1,
        reg_lambda=0.2,
        n_jobs=-1,
        verbosity=-1,
        random_state=RANDOM_STATE,
    )

    print(" LGBM (dx) を学習中...")
    model_dx = LGBMRegressor(**lgbm_params)
    model_dx.fit(X, y_dx, categorical_feature=CAT_FEATS)

    print(" LGBM (dy) を学習中...")
    model_dy = LGBMRegressor(**lgbm_params)
    model_dy.fit(X, y_dy, categorical_feature=CAT_FEATS)

    MODEL_DX_LGBM = model_dx
    MODEL_DY_LGBM = model_dy

    # -------- MLP による残差モデル --------
    print(" MLP（残差モデル）用のデータ準備中...")

    # カテゴリ変数を one-hot 化
    X_dense = pd.get_dummies(X, columns=CAT_FEATS, dummy_na=True)
    MLP_COLUMNS = list(X_dense.columns)

    # スケーリング
    MLP_SCALER = StandardScaler()
    X_scaled = MLP_SCALER.fit_transform(X_dense)

    # LGBM の予測値
    lgbm_dx_pred = model_dx.predict(X)
    lgbm_dy_pred = model_dy.predict(X)

    # 残差を計算
    res_dx = y_dx - lgbm_dx_pred
    res_dy = y_dy - lgbm_dy_pred

    # MLP パラメータ
    mlp_params = dict(
        hidden_layer_sizes=(128, 128),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=40,
        batch_size=1024,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=RANDOM_STATE,
        verbose=False,
    )

    print(" MLP（dx 残差）を学習中...")
    mlp_dx = MLPRegressor(**mlp_params)
    mlp_dx.fit(X_scaled, res_dx)

    print(" MLP（dy 残差）を学習中...")
    mlp_dy = MLPRegressor(**mlp_params)
    mlp_dy.fit(X_scaled, res_dy)

    MODEL_DX_MLP = mlp_dx
    MODEL_DY_MLP = mlp_dy

    print("✓ モデル学習完了（LGBM + MLP 残差モデル）")
    return model_dx, model_dy, mlp_dx, mlp_dy

# ======================== INFERENCE HELPERS ======================
def prepare_inference_batch(test_pd: pd.DataFrame, test_input_pd: pd.DataFrame) -> pd.DataFrame:
    """
    推論用の行を準備する処理：

    - test_input の (game_id, play_id, nfl_id) ごとの最新フレーム（最後の観測値）を取得し、
      その動き（直前の変化量）を付与する
    - レシーバーのターゲット情報や周囲環境の特徴量を追加する
    - 現在のバッチ test（id, game_id, play_id, nfl_id, frame_id）とマージする
    - train 時と同じ特徴量を構築する

    以上を行った DataFrame を返す。
    """
    last_obs = prepare_last_obs(test_input_pd)
    last_obs = add_target_info(last_obs)

    # 既存の BASE_COLS のうち、last_obs に存在する列だけ残す
    cols_to_keep_existing = [c for c in BASE_COLS if c in last_obs.columns]

    # test（id, game_id, play_id, nfl_id, frame_id）と結合
    test_rows = test_pd.merge(
        last_obs[cols_to_keep_existing],
        on=["game_id", "play_id", "nfl_id"],
        how="left",
    )

    # 推論用特徴量を生成
    test_rows = create_features(test_rows, is_train=False)
    return test_rows


# ======================== PREDICT API (EVAL) =====================
def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame:
    """
    Kaggle の evaluation API から呼び出されるメイン推論関数。

    引数:
      - test: Polars DataFrame
          必須列 → [id, game_id, play_id, nfl_id, frame_id]
      - test_input: Polars DataFrame
          対応するプレーのパス前までの tracking データ

    戻り値:
      - Polars DataFrame（列: ["x", "y"]）
        test と同じ行数で返す
    """
    assert MODEL_DX_LGBM is not None and MODEL_DY_LGBM is not None, "Models are not trained"

    # Pandas に変換して従来の処理を利用
    test_pd = test.to_pandas()
    test_input_pd = test_input.to_pandas()

    # バッチ用の特徴量構築
    test_rows = prepare_inference_batch(test_pd, test_input_pd)

    # すべての特徴量が存在していることを保証
    for col in FEATURES:
        if col not in test_rows.columns:
            test_rows[col] = 0.0
    for col in CAT_FEATS:
        if col not in test_rows.columns:
            test_rows[col] = "unknown"

    X_test = test_rows[FEATURES + CAT_FEATS].copy()
    for c in CAT_FEATS:
        X_test[c] = X_test[c].astype("category")

    # ---- LGBM の予測 ----
    pred_dx_lgbm = MODEL_DX_LGBM.predict(X_test)
    pred_dy_lgbm = MODEL_DY_LGBM.predict(X_test)

    # ---- 残差 MLP の補正（訓練してあるときのみ）----
    if (MODEL_DX_MLP is not None) and (MLP_SCALER is not None) and (MLP_COLUMNS is not None):

        # One-hot 化
        X_test_dense = pd.get_dummies(X_test, columns=CAT_FEATS, dummy_na=True)

        # 学習時の列順に合わせる（足りない列は 0 埋め）
        X_test_dense = X_test_dense.reindex(columns=MLP_COLUMNS, fill_value=0.0)

        # スケーリング
        X_test_scaled = MLP_SCALER.transform(X_test_dense)

        # MLP による残差予測
        res_dx_mlp = MODEL_DX_MLP.predict(X_test_scaled)
        res_dy_mlp = MODEL_DY_MLP.predict(X_test_scaled)

        # LGBM + 残差の半分
        pred_dx = pred_dx_lgbm + 0.5 * res_dx_mlp
        pred_dy = pred_dy_lgbm + 0.5 * res_dy_mlp

    else:
        # MLP がなければ LGBM のみ
        pred_dx = pred_dx_lgbm
        pred_dy = pred_dy_lgbm

    # ---- 最終座標の復元 ----
    x_pred = test_rows["x_last"].to_numpy() + pred_dx
    y_pred = test_rows["y_last"].to_numpy() + pred_dy

    # フィールド内にクリップ
    x_pred = np.clip(x_pred, 0, 120)
    y_pred = np.clip(y_pred, 0, 53.3)

    # Polars DataFrame で返す
    return pl.DataFrame({"x": x_pred, "y": y_pred})

# ======================== MAIN (TRAIN + SERVER) ==================
if __name__ == "__main__":
    # 1) 公開されている train データで学習する
    df_in, df_out = load_train(DATA_DIR)
    train_df = prepare_train(df_in, df_out)
    train_models(train_df)

    # 2) 推論サーバーを起動（モジュールがある場合のみ）
    if HAS_EVAL_SERVER and NFLInferenceServer is not None:
        inference_server = NFLInferenceServer(predict)

        # Kaggle のスコアリングモードでは環境変数がセットされる
        if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
            # 本番モード：
            # Kaggle がサーバーへリクエストを送り、submission を自動生成する
            inference_server.serve()
        else:
            # Kaggle 内でのローカルモード：
            # mock test を使って submission.csv を生成できる
            print("\n[LOCAL] 公開モックテストを使って submission.csv を生成します...")
            inference_server.run_local_gateway((DATA_DIR,))
            print("✓ submission.csv が作業ディレクトリに生成されました")
    else:
        print(
            "\nNFLInferenceServer が利用できません（kaggle_evaluation が見つかりません）。\n"
            "ローカル環境ではモデル学習や特徴量のデバッグはできますが、\n"
            "submission.csv を生成するには、Kaggle 上で\n"
            "データセット 'nfl-big-data-bowl-2026-prediction' を Data タブで接続した状態で\n"
            "このコードを実行する必要があります。"
        )
