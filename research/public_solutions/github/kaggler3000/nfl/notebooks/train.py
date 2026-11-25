# Cell 1
from google.colab import drive

drive.mount("/content/drive")
import sys, os
from pathlib import Path

sys.path.append("/content/drive/MyDrive/NFL/nfl2/")

# Cell 2
from src.config import Config
from src.preprocess import (
    load_and_preprocess,
    preprocess
)
from src.model import (
    MLPRegressor,
    train_model,
    PFTransformer,
    train_all_folds,
)
from src.utils import (
    set_seed,
    set_folder,
)
import json
import joblib
import numpy as np

# Cell 3
# @title Random Seed
RANDOM_SEED = 888
set_seed(RANDOM_SEED)

# Cell 5
# @title Reset file paths

Config.BASE_DIR = Path("/content/drive/MyDrive/NFL/nfl2")
Config.DATA_DIR = Path("/content/drive/MyDrive/NFL/nfl_big_data_bowl_2026_prediction/")
Config.G_DATA_DIR = Path("/content/drive/MyDrive/NFL/nfl2/data/")
Config.G_DATA_VERSION = 25
Config.TRAIN_PATH = Config.DATA_DIR / "train"
Config.OUTPUT_DIR = Path("/content/drive/MyDrive/NFL/ckpt/")
Config.DEBUG = False
set_folder()  # set folder structure for experiment outputs

# Cell 6
Config.TRAIN = True

# Cell 7
# @title Preprocess data

CWDIR = Path("/content/drive/MyDrive/NFL/nfl/")
train_data_path = Config.G_DATA_DIR / f"train_data_{Config.G_DATA_VERSION}.npz"
val_data_path = Config.G_DATA_DIR / f"val_data_{Config.G_DATA_VERSION}.npz"
scaler_path = Config.G_DATA_DIR / f"scaler_{Config.G_DATA_VERSION}.pkl"
fold_path = Config.G_DATA_DIR / f"gkf_split_{Config.G_DATA_VERSION}.pkl"

if not os.path.exists(
    train_data_path
):  # comment out if preprocessing needs to be completed again (updating new features)
    if Config.split_type == "gkf":
        _input_df, _output_df = preprocess()
        X, K, y, m, scaler, fold_indices = load_and_preprocess(_input_df, _output_df)
        import joblib

        joblib.dump(scaler, scaler_path)
        joblib.dump(fold_indices, fold_path)
        np.savez(train_data_path, X_train=X, K_train=K, y_train=y, m_train=m)
    else:  # tts, train_test_split
        X_train, K_train, y_train, m_train, X_val, K_val, y_val, m_val, scaler = (
            load_and_preprocess()
        )
        np.savez(
            train_data_path,
            X_train=X_train,
            K_train=K_train,
            y_train=y_train,
            m_train=m_train,
        )
        np.savez(val_data_path, X_val=X_val, K_val=K_val, y_val=y_val, m_val=m_val)

        import joblib

        joblib.dump(scaler, scaler_path)

# Cell 8
# @title Load Data

if Config.TRAIN:
    if Config.split_type == "tts":  # train_test_split
        Xt = np.load(train_data_path)
        Xv = np.load(val_data_path)
        import joblib

        scaler = joblib.load(scaler_path)

        X_train, K_train, y_train, m_train = (
            Xt["X_train"],
            Xt["K_train"],
            Xt["y_train"],
            Xt["m_train"],
        )
        X_val, K_val, y_val, m_val = Xv["X_val"], Xv["K_val"], Xv["y_val"], Xv["m_val"]

        from src.preprocess import get_dataloaders

        train_loader, val_loader = get_dataloaders(
            X_train,
            K_train,
            y_train,
            m_train,
            X_val,
            K_val,
            y_val,
            m_val,
        )

        input_dim = len(Config.feature_cols)

        print(f"#samples train: {len(train_loader.dataset)}")
        print(f"#samples val:   {len(val_loader.dataset)}")
        print(f"#features:      {input_dim}")
        print(f"#train batches: {len(train_loader)}")
        print(f"#eval batches:  {len(val_loader)}")

    else:  # gkfold
        train_loaded = np.load(train_data_path)
        X_train = train_loaded["X_train"]
        K_train = train_loaded["K_train"]
        y_train = train_loaded["y_train"]
        m_train = train_loaded["m_train"]
        import joblib

        fold_indices = joblib.load(fold_path)

# Cell 10
# @title Training Random Seeds
SEEDS = [888, 3407, 42, 0, 1]

# Cell 11
if Config.TRAIN:
    if Config.split_type == "tts":
        for seed in SEEDS:
            print(f"\n\nTraining on seed {seed} ...")
            set_seed(seed)
            print(f"Random seed is set!")
            model = PFTransformer(
                input_dim=Config.input_dim,
                hidden_dim=Config.st_hidden_dim,
                output_dim=Config.output_dim,
                time_nheads=Config.time_nheads,
                player_nheads=Config.player_nheads,
                dim_feedforward=Config.dim_feedforward,
                num_time_encoder_layers=Config.num_time_encoder_layers,
                num_player_encoder_layers=Config.num_player_encoder_layers,
                dropout=Config.dropout,
            )
            print(f"Training Model: ")
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                seed=seed,
                verbose=True,
                fold_id=0,  # assume it's only "1 fold"
            )

    else:
        for seed in SEEDS:
            print(f"\n\nTraining on seed {seed} ...")
            set_seed(seed)
            print(f"Random seed is set!")
            train_all_folds(
                X_train,
                K_train,
                y_train,
                m_train,
                fold_indices,
                seed=seed,
                verbose=True,
            )

# Cell 13
Config.TEST_TAG = Config.TIME_TAG

# Cell 14
"""
The evaluation API requires that you set up a server which will respond to inference requests.
We have already defined the server; you just need write the predict function.
When we evaluate your submission on the hidden test set the client defined in `nfl_gateway` will run in a different container
with direct access to the hidden test set and hand off the data timestep by timestep.
Your code will always have access to the published copies of the copmetition files.
"""

import os

import pandas as pd
import polars as pl

sys.path.append("/content/drive/MyDrive/NFL/nfl_big_data_bowl_2026_prediction")
import kaggle_evaluation.nfl_inference_server
from src.predict import (
    pf_inference,
)

if Config.TRAIN:
    Config.TRAIN = False


def predict(
    test: pl.DataFrame, test_input: pl.DataFrame
) -> pl.DataFrame | pd.DataFrame:
    """Replace this function with your inference code.
    You can return either a Pandas or Polars dataframe, though Polars is recommended for performance.
    Each batch of predictions (except the very first) must be returned within 5 minutes of the batch features being provided.
    """
    # predictions = pl.DataFrame({'x': [0.0] * len(test), 'y': [0.0] * len(test)})
    if isinstance(test, pl.DataFrame):
        test = test.to_pandas()
    if isinstance(test_input, pl.DataFrame):
        test_input = test_input.to_pandas()

    predictions = pf_inference(test, test_input, time_tag=Config.TEST_TAG, seeds=SEEDS)

    assert isinstance(predictions, (pd.DataFrame, pl.DataFrame))
    assert len(predictions) == len(test)
    return predictions


# When your notebook is run on the hidden test set, inference_server.serve must be called within 10 minutes of the notebook starting
# or the gateway will throw an error. If you need more than 15 minutes to load your model you can do so during the very
# first `predict` call, which does not have the usual 5 minute response deadline.
inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway((Config.DATA_DIR,))

# Cell 16
test = pd.read_csv(Config.DATA_DIR / "test.csv")
test_input = pd.read_csv(Config.DATA_DIR / "test_input.csv")
predictions = predict(test, test_input)

# Cell 17
predictions.head()

# Cell 18
test = pd.read_csv(Config.TRAIN_PATH / "output_2023_w01.csv")
test_input = pd.read_csv(Config.TRAIN_PATH / "input_2023_w01.csv")

bad_game_id = 2023091100
bad_play_id = 3167

test = test[~((test["game_id"] == bad_game_id) & (test["play_id"] == bad_play_id))]
test_input = test_input[
    ~((test_input["game_id"] == bad_game_id) & (test_input["play_id"] == bad_play_id))
]

predictions = predict(test.drop(columns=["x", "y"]), test_input)

# Cell 19
predictions.head()

# Cell 20
import torch
from src_2.utils import evaluate_rmse


def RMSE(y_pred, y_true):
    sq_err = (y_pred - y_true) ** 2
    return ((0.5 * sq_err.mean()) ** 0.5).item()


y_pred = torch.tensor(predictions.values)
y_true = torch.tensor(test[["x", "y"]].values)
rmse = RMSE(y_pred, y_true)  #
rmse

# Cell 21
test[["x", "y"]].head()

# Cell 22

