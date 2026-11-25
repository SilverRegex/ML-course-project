# Original notebook cell 0
import functools
import gc
import itertools
import joblib
import json
import os
import random
from pathlib import Path

import kaggle_evaluation.nfl_inference_server
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import psutil
import tensorflow as tf
#from tensorflow.keras.layers impot Input, Masking, Bidirectional, LSTM, 
from sklearn import compose, metrics, model_selection, preprocessing
from tqdm import tqdm

# Original notebook cell 1
tf.keras.backend.backend()

# Original notebook cell 3
categorical_features = [
    "play_direction",
    "absolute_yardline_number",
    "player_name",
    "player_height",
    "player_weight",
    "player_position",
    "player_side",
    "player_role",
    "num_frames_output"
]

continuous_features = [
    "x", "y", "s", "a", "dir", "o", "ball_land_x", "ball_land_y"
]

# Original notebook cell 4
longest_input_sequence = 0
longest_output_sequence = 0
combined_ids = []

dir_path = Path("/kaggle/input/nfl-big-data-bowl-2026-prediction/train")
for file_path in list(dir_path.glob("input_*")):
    data = pd.read_csv(file_path)
    file_longest_input_sequence = data.groupby(["game_id", "play_id", "nfl_id"]).size().max()
    if file_longest_input_sequence > longest_input_sequence:
        longest_input_sequence = file_longest_input_sequence
    if data["num_frames_output"].max() > longest_output_sequence:
        longest_output_sequence = data["num_frames_output"].max()
    combined_ids.append(data[["game_id", "play_id", "nfl_id"]][data["player_to_predict"]].drop_duplicates())

combined_ids = pd.concat(combined_ids, ignore_index=True)

print("longest input sequence:", longest_input_sequence)
print("longest output sequence:", longest_output_sequence)

# Original notebook cell 5
train_ids, validation_test_ids = model_selection.train_test_split(combined_ids, test_size=0.2)
print("train size:", len(train_ids))
# validation_ids, test_ids = model_selection.train_test_split(validation_test_ids, test_size=0.5)
validation_ids = validation_test_ids
print("validation size:", len(validation_ids))
#print("test size:", len(test_ids))

# Original notebook cell 6
def fit_feature_preprocessors():
    categorical_sets = {name: set() for name in categorical_features}
    input_standard_scaler = preprocessing.StandardScaler()
    output_standard_scaler = preprocessing.StandardScaler()
    
    dir_path = Path("/kaggle/input/nfl-big-data-bowl-2026-prediction/train")
    for file_path in list(dir_path.glob("input_*"))[:2]:
        data = pd.read_csv(file_path)
        data = data[data["player_to_predict"]]
        train_data = pd.merge(
            data,
            train_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        for feature in categorical_features:
            categorical_sets[feature].update(train_data[feature].tolist())
        input_standard_scaler.partial_fit(train_data[continuous_features])
    
    for file_path in list(dir_path.glob("output_*"))[:2]:
        data = pd.read_csv(file_path)
        train_data = pd.merge(
            data,
            train_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        output_standard_scaler.partial_fit(train_data[["x", "y"]])

    one_hot_encoder = preprocessing.OneHotEncoder(
        categories=[[str(value) for value in values] for values in categorical_sets.values()],
        handle_unknown="ignore",
        sparse_output=False
    )
    input_ = pd.read_csv("/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv")
    one_hot_encoder.fit(input_[categorical_features])

    return input_standard_scaler, output_standard_scaler, one_hot_encoder

# Original notebook cell 7
input_standard_scaler, output_standard_scaler, one_hot_encoder = fit_feature_preprocessors()

joblib.dump(input_standard_scaler, "/kaggle/working/input_standard_scaler.joblib")
joblib.dump(output_standard_scaler, "/kaggle/working/output_standard_scaler.joblib")
joblib.dump(one_hot_encoder, "/kaggle/working/one_hot_encoder.joblib")

# Original notebook cell 8
padding_value = -10.0

# Original notebook cell 9
def prepare_input_sequences(input_) -> list:
    input_groups = input_[input_["player_to_predict"]].groupby(["game_id", "play_id", "nfl_id"], sort=False)
    return [
        np.hstack([
            one_hot_encoder.transform(group[categorical_features]),
            input_standard_scaler.transform(group[continuous_features])
        ])
        for _, group in input_groups
    ]

# Original notebook cell 10
def prepare_output_sequences(output) -> list:
    output_groups = output.groupby(["game_id", "play_id", "nfl_id"], sort=False)
    return [
        np.hstack([
            output_standard_scaler.transform(group[["x", "y"]])
        ])
        for _, group in output_groups
    ]

# Original notebook cell 11
def serialise_example(input_sequence, output_sequence):
    input_ = []
    for i in range(input_sequence.shape[0]):
        input_.append(
            tf.train.Feature(float_list=tf.train.FloatList(value=input_sequence[i, :]))
        )
    input_ = tf.train.FeatureList(feature=input_)
    output = []
    for i in range(output_sequence.shape[0]):
        output.append(
            tf.train.Feature(float_list=tf.train.FloatList(value=output_sequence[i, :]))
        )
    output = tf.train.FeatureList(feature=output)
    feature_lists = tf.train.FeatureLists(feature_list={
        "input": input_,
        "output": output
    })
    return tf.train.SequenceExample(feature_lists=feature_lists)

# Original notebook cell 12
file_pairs = [[str(input_path), str(output_path)] for input_path, output_path in zip(sorted(dir_path.glob("input_*")), sorted(dir_path.glob("output_*")))]
len(file_pairs)
random.shuffle(file_pairs)

# Original notebook cell 13
def preprocess_file_pairs(n):
    for input_path, output_path in file_pairs[:n]:
        print("processing:", input_path)
        input_ = pd.read_csv(input_path)
        output = pd.read_csv(output_path)
        train_input = pd.merge(
            input_,
            train_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        validation_input = pd.merge(
            input_,
            validation_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        train_output = pd.merge(
            output,
            train_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        validation_output = pd.merge(
            output,
            validation_ids,
            left_on=["game_id", "play_id", "nfl_id"],
            right_on=["game_id", "play_id", "nfl_id"],
            how="inner"
        )
        prepared_train_input_sequences = prepare_input_sequences(train_input)
        prepared_validation_input_sequences = prepare_input_sequences(validation_input)
        prepared_train_output_sequences = prepare_output_sequences(train_output)
        prepared_validation_output_sequences = prepare_output_sequences(validation_output)
        proto_path = input_path.split("/")[-1][6:-4]
        print("train")
        with tf.io.TFRecordWriter(proto_path + "_train.proto") as writer:
            for i in range(len(prepared_train_input_sequences)):
                example = serialise_example(
                    prepared_train_input_sequences[i],
                    prepared_train_output_sequences[i]
                )
                writer.write(example.SerializeToString())
                if (i + 1) % 500 == 0:
                    print("processed example:", i + 1)
        print("validation")
        with tf.io.TFRecordWriter(proto_path + "_validation.proto") as writer:
            for i in range(len(prepared_validation_input_sequences)):
                example = serialise_example(
                    prepared_validation_input_sequences[i],
                    prepared_validation_output_sequences[i]
                )
                writer.write(example.SerializeToString())
                if (i + 1) % 500 == 0:
                    print("processed example:", i + 1)
        print("finished processing:", input_path)

# Original notebook cell 14
def parse_example(example_proto):
    sequence_features = {
        "input": tf.io.VarLenFeature(
            "float32"
        ),
        "output": tf.io.VarLenFeature(
            "float32"
        )
    }
    _, example = tf.io.parse_single_sequence_example(
        serialized=example_proto,
        sequence_features=sequence_features
    )
    input_ = tf.sparse.to_dense(example["input"])
    output = tf.sparse.to_dense(example["output"])
    return input_[-longest_input_sequence:, :], output[:longest_output_sequence, :]

# Original notebook cell 15
input_ = pd.read_csv("/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv")
prepared_input_sequences = prepare_input_sequences(input_)
n_input_features = prepared_input_sequences[0].shape[1]
print("n input features:", n_input_features)

# Original notebook cell 16
batch_size = 32

# Original notebook cell 17
def prepare_datasets():
    train_files = tf.data.Dataset.list_files("/kaggle/working/*.proto")
    train_dataset = train_files.interleave(
        lambda file_path: tf.data.TFRecordDataset(file_path),
        4,
        1,
        tf.data.AUTOTUNE
    )
    train_dataset = train_dataset.map(parse_example)
    train_dataset = train_dataset.padded_batch(
        batch_size,
        (
            [longest_input_sequence, n_input_features],
            [longest_output_sequence, 2]
        ),
        (padding_value, padding_value),
        True
    )
    train_dataset = train_dataset.shuffle(128)
    
    # validation_files = tf.data.Dataset.list_files("/kaggle/working/*_validation.proto")
    # validation_dataset = validation_files.interleave(
    #     lambda file_path: tf.data.TFRecordDataset(file_path),
    #     4,
    #     1,
    #     tf.data.AUTOTUNE
    # )
    # validation_dataset = validation_dataset.map(parse_example)
    # validation_dataset = validation_dataset.padded_batch(
    #     batch_size,
    #     (
    #         [longest_input_sequence, n_input_features],
    #         [longest_output_sequence, 2]
    #     ),
    #     (padding_value, padding_value),
    #     True
    # )
    # validation_dataset = validation_dataset.shuffle(128)

    return train_dataset#, validation_dataset

# Original notebook cell 19
@tf.keras.utils.register_keras_serializable()
def masked_mse(y_true, y_pred):
    mask = tf.cast(tf.not_equal(y_true, padding_value), dtype=tf.float32)
    squared_error = tf.square(y_true - y_pred)
    masked_squared_error = squared_error * mask
    sum_squared_error = tf.reduce_sum(masked_squared_error)
    n_non_padded = tf.reduce_sum(mask)
    # Epsilon (1e-6) prevents division by zero
    return sum_squared_error / (n_non_padded + 1e-6)

# Original notebook cell 20
def build_model(n_units, bidirectional, n_layers, learning_rate, dropout):
    encoder_inputs = tf.keras.layers.Input(shape=(longest_input_sequence, n_input_features))
    x = tf.keras.layers.Masking(mask_value=padding_value)(encoder_inputs)
    for _ in range(n_layers - 1):
        if bidirectional:
            x = tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(n_units, return_sequences=True, dropout=dropout),
                merge_mode="concat"
            )(x)
        else:
            x = tf.keras.layers.LSTM(n_units, return_sequences=True, dropout=dropout)(x)
    # Final encoder layer
    if bidirectional:
        encoder_output = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(n_units, return_sequences=False, dropout=dropout),
            merge_mode="concat"
        )(x)
    else:
        encoder_output = tf.keras.layers.LSTM(n_units, return_sequences=False, dropout=dropout)(x)

    d = tf.keras.layers.RepeatVector(longest_output_sequence)(encoder_output)

    for _ in range(n_layers):
        d = tf.keras.layers.LSTM(n_units, return_sequences=True)(d)
    decoder_outputs = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(2, activation="linear"))(d)

    model = tf.keras.Model(inputs=encoder_inputs, outputs=decoder_outputs)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=masked_mse)
    return model

# Original notebook cell 21
class MemoryCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        for device in tf.config.list_physical_devices("GPU"):
            print("device:", device.name)
            memory_info = tf.config.experimental.get_memory_info(device.name.replace("/physical_device:", ""))
            print(f"\tpeak: {memory_info['peak'] / (1024 ** 3):.2f} GB, current: {memory_info['current'] / (1024 ** 3):.2f} GB")
        
        process = psutil.Process(os.getpid())
        bytes_ = process.memory_info().rss
        gb = bytes_ / (1024 ** 3)
        print(f"RAM used: {gb:.2f} GB")

# Original notebook cell 22
class MyPruningCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial, monitor='val_loss', interval=1):
        super().__init__()
        self.trial = trial
        self.monitor = monitor
        self.interval = interval

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        # 1. Check if we should report this epoch (e.g., every 5th epoch)
        if (epoch + 1) % self.interval != 0:
            return

        # 2. Get the metric value
        current_score = logs.get(self.monitor)
        if current_score is None:
            return  # Metric not found, skip reporting

        # 3. Report the intermediate value to Optuna
        # 'step' is usually the epoch number
        self.trial.report(current_score, step=epoch)

        # 4. Check if the trial should be pruned
        if self.trial.should_prune():
            message = f"Trial pruned at epoch {epoch} due to poor performance: {current_score}"
            raise optuna.TrialPruned(message)


# Original notebook cell 23
class Objective:
    def __init__(self, train_dataset, validation_dataset):
        self._train_dataset = train_dataset
        self._validation_dataset = validation_dataset

    def __call__(self, trial):
        tf.keras.backend.clear_session()
        gc.collect()

        n_units = trial.suggest_int("n_units", 64, 1024, step=64)
        bidirectional = trial.suggest_categorical("bidirectional", [True, False])
        n_layers = trial.suggest_int("n_layers", 1, 3)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        dropout = 0 #trial.suggest_float("dropout", 0.1, 0.5)

        print("trial:", json.dumps(trial.params, indent=2))

        model = build_model(n_units, bidirectional, n_layers, learning_rate, dropout)
        history = model.fit(
            self._train_dataset,
            epochs=100,
            validation_data=self._validation_dataset,
            verbose=2,
            callbacks=[
                MemoryCallback(),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                MyPruningCallback(trial)
            ]
        )
    
        return min(history.history["val_loss"])

# Original notebook cell 24
is_data_preprocessed = False

# Original notebook cell 25
is_model_trained = False

# Original notebook cell 26
# best_hyperparams = None

best_hyperparams = {
    "n_units": 320,
    "bidirectional": False,
    "n_layers": 2,
    "learning_rate": 0.00025750889587803743
}

# Original notebook cell 27
final_model = None

# Original notebook cell 28
n_file_pairs_to_preprocess = 18

# Original notebook cell 29
def predict(test, test_input):
    global is_data_preprocessed
    global is_model_trained
    global final_model

    if not is_data_preprocessed:
        preprocess_file_pairs(n_file_pairs_to_preprocess)
        is_data_preprocessed = True

    if not is_model_trained and best_hyperparams is None:
        train_dataset, validation_dataset = prepare_datasets()

        study = optuna.create_study(
            direction="minimize",
            storage="sqlite:///optuna.db",
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5, n_warmup_steps=10, interval_steps=1
            )
        )
        objective = Objective(train_dataset, validation_dataset)
        study.optimize(objective, n_trials=100, timeout=21600) # 6 hours
        print("best hyperparams:", study.best_trial.params)

        tf.keras.backend.clear_session()
        final_model = build_model(
            study.best_trial.params["n_units"],
            study.best_trial.params["bidirectional"],
            study.best_trial.params["n_layers"],
            study.best_trial.params["learning_rate"],
            0 #study.best_trial.params["dropout"]
        )
        final_model.fit(
            train_dataset,
            epochs=100,
            validation_data=validation_dataset,
            verbose=2,
            callbacks=[
                MemoryCallback(),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ]
        )

        is_model_trained = True

    if not is_model_trained and best_hyperparams is not None:
        #train_dataset, validation_dataset = prepare_datasets()
        train_dataset = prepare_datasets()

        print("training model:", best_hyperparams)

        tf.keras.backend.clear_session()
        final_model = build_model(
            best_hyperparams["n_units"],
            best_hyperparams["bidirectional"],
            best_hyperparams["n_layers"],
            best_hyperparams["learning_rate"],
            0 #best_hyperparams["dropout"]
        )
        final_model.fit(
            train_dataset,
            #epochs=1,
            epochs=47,
            verbose=2,
            callbacks=[
                MemoryCallback(),
                #tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ]
        )
        final_model.save("/kaggle/working/final_model.keras")
        print(final_model.summary())

        is_model_trained = True
    
    try:
        test = test.to_pandas()
        test_input = test_input.to_pandas()
    except AttributeError as e:
        print("Already Pandas DataFrames:", e)
    
    test_input_sequences = prepare_input_sequences(test_input)
    test_input_sequences_3d = tf.keras.utils.pad_sequences(
        test_input_sequences,
        longest_input_sequence,
        "float32",
        value=padding_value,
        padding="post"
    )
    print(test_input_sequences_3d.shape)
    
    test_predictions = final_model.predict(test_input_sequences_3d)
    
    test_input_groups = test_input[test_input["player_to_predict"]].groupby(["game_id", "play_id", "nfl_id"], sort=False)
    predictions = []
    for i, group in enumerate(test_input_groups):
        frames_to_predict = group[1]["num_frames_output"].values[0]
        positions = output_standard_scaler.inverse_transform(test_predictions[i][:frames_to_predict])

        last_row = positions[-1, :]
        repeats = np.tile(last_row, (frames_to_predict - positions.shape[0], 1))
        positions = np.vstack([positions, repeats])
        
        game_id, play_id, nfl_id = group[1][["game_id", "play_id", "nfl_id"]].values[0]
        predictions.append(
            pd.DataFrame({
                "x": positions[:, 0],
                "y": positions[:, 1]
            })
        )
        
    predictions_final = pd.concat(predictions).reset_index(drop=True)
    assert len(predictions_final) == len(test)
    return predictions_final

# Original notebook cell 30
inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway(("/kaggle/input/nfl-big-data-bowl-2026-prediction/",))

# Original notebook cell 32

