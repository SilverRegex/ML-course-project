# Cell 0
import pandas as pd
import numpy as np
import warnings
import os
import gc
import pickle
import glob
import random
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Seed for reproducibility
SEED = 42

def set_seed(seed=42):
    """Fix all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to {seed}")

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else
  "cpu")
print(f"Using device: {device}")

# Cell 1
print("="*80)
print("LOADING DATA")
print("="*80)

BASE_DIR = "/kaggle/input/nfl-big-data-bowl-2026-prediction"
TRAIN_DIR = os.path.join(BASE_DIR, "train")

# Load training data
input_files = sorted(glob.glob(os.path.join(TRAIN_DIR, 'input_*.csv')))
output_files = sorted(glob.glob(os.path.join(TRAIN_DIR, 'output_*.csv')))

print(f"Found {len(input_files)} input files and {len(output_files)} output files")

train_input_list = []
train_output_list = []

for i, (inp_file, out_file) in enumerate(zip(input_files, output_files)):
    print(f"Loading week {i+1}/{len(input_files)}...")
    inp_df = pd.read_csv(inp_file)
    out_df = pd.read_csv(out_file)
    train_input_list.append(inp_df)
    train_output_list.append(out_df)

train_input = pd.concat(train_input_list, ignore_index=True)
train_output = pd.concat(train_output_list, ignore_index=True)

print(f"Train input shape: {train_input.shape}")
print(f"Train output shape: {train_output.shape}")

test_input = pd.read_csv(os.path.join(BASE_DIR, 'test_input.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))

print(f"Test input shape: {test_input.shape}")
print(f"Test shape: {test.shape}")

# Cell 2
def add_enhanced_features(df):
    """Enhanced feature engineering with opponent interaction features"""
    df = df.copy()
    print("Adding enhanced features...")

    # Mirror transform - normalize to right direction
    left_mask = df["play_direction"] == "left"
    df.loc[left_mask, "x"] = 120 - df.loc[left_mask, "x"]
    df.loc[left_mask, "y"] = 53.3 - df.loc[left_mask, "y"]
    df.loc[left_mask, "ball_land_x"] = 120 - df.loc[left_mask, "ball_land_x"]
    df.loc[left_mask, "ball_land_y"] = 53.3 - df.loc[left_mask, "ball_land_y"]

    # Direction encoding (circular features)
    df["dir_rad"] = np.deg2rad(df["dir"]) % (2 * np.pi)
    df["dir_sin"] = np.sin(df["dir_rad"])
    df["dir_cos"] = np.cos(df["dir_rad"])
    df["o_rad"] = np.deg2rad(df["o"]) % (2 * np.pi)
    df["o_sin"] = np.sin(df["o_rad"])
    df["o_cos"] = np.cos(df["o_rad"])

    # Velocity components
    df["vx"] = df["s"] * np.cos(df["dir_rad"])
    df["vy"] = df["s"] * np.sin(df["dir_rad"])

    # Acceleration components
    df["ax"] = df["a"] * np.cos(df["dir_rad"])
    df["ay"] = df["a"] * np.sin(df["dir_rad"])

    # Ball landing features
    df["dx_to_land"] = df["ball_land_x"] - df["x"]
    df["dy_to_land"] = df["ball_land_y"] - df["y"]
    df["dist_to_land"] = np.sqrt(df["dx_to_land"]**2 + df["dy_to_land"]**2)

    # Position encoding
    position_map = {'QB':0, 'RB':1, 'WR':2, 'TE':3, 'FB':4, 'OL':5, 'DL':6, 'LB':7, 'DB':8, 'S':9}
    df["pos_enc"] = df["player_position"].map(position_map).fillna(10)

    # Target receiver flag
    if "player_to_predict" in df.columns:
        df["is_target"] = df["player_to_predict"]
    else:
        df["is_target"] = 0

    # Sort for temporal and spatial features
    df = df.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])
    group_cols = ['game_id', 'play_id', 'nfl_id']

    # Lag features (1 only)
    df['x_lag1'] = df.groupby(group_cols)['x'].shift(1)
    df['y_lag1'] = df.groupby(group_cols)['y'].shift(1)
    df['s_lag1'] = df.groupby(group_cols)['s'].shift(1)

    # Speed change
    df['speed_change'] = df.groupby(group_cols)['s'].diff()

    # Distance to sidelines
    df['dist_from_sideline'] = np.minimum(df['y'], 53.3 - df['y'])

    # Opponent/Teammate interaction features (optimized)
    print("Computing player interactions (optimized)...")
    df = add_opponent_features_fast(df)

    # Fill NaN values
    df = df.fillna(0)
    
    print("Enhanced feature engineering complete!")
    return df

def add_opponent_features_fast(df):
    """Add opponent features - optimized version (last frame only)"""
    # Get last frame for each player in each play
    last_frames = (df.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])
                     .groupby(['game_id', 'play_id', 'nfl_id'])
                     .tail(1)
                     .copy())
    
    # Initialize result columns
    opponent_data = []
    
    # Process each unique play
    for (gid, pid), play_group in tqdm(last_frames.groupby(['game_id', 'play_id']), 
                                       desc="Player interactions"):
        if len(play_group) < 2:
            # Not enough players, use defaults
            for idx in play_group.index:
                opponent_data.append({
                    'game_id': gid,
                    'play_id': pid,
                    'nfl_id': play_group.loc[idx, 'nfl_id'],
                    'nearest_teammate_dist': 50.0,
                    'nearest_opponent_dist': 50.0,
                    'num_nearby_3yd': 0
                })
            continue
        
        positions = play_group[['x', 'y']].values
        sides = play_group['player_side'].values
        nfl_ids = play_group['nfl_id'].values
        
        for i in range(len(play_group)):
            # Calculate distances to all other players
            other_mask = np.arange(len(positions)) != i
            other_positions = positions[other_mask]
            other_sides = sides[other_mask]
            
            # Compute distances
            distances = np.sqrt(((positions[i] - other_positions) ** 2).sum(axis=1))
            
            # Nearest teammate
            teammate_mask = other_sides == sides[i]
            nearest_teammate = distances[teammate_mask].min() if teammate_mask.any() else 50.0
            
            # Nearest opponent
            opponent_mask = other_sides != sides[i]
            nearest_opponent = distances[opponent_mask].min() if opponent_mask.any() else 50.0
            
            # Count nearby players
            num_nearby = (distances < 3.0).sum()
            
            opponent_data.append({
                'game_id': gid,
                'play_id': pid,
                'nfl_id': nfl_ids[i],
                'nearest_teammate_dist': nearest_teammate,
                'nearest_opponent_dist': nearest_opponent,
                'num_nearby_3yd': int(num_nearby)
            })
    
    # Create dataframe and merge
    opponent_df = pd.DataFrame(opponent_data)
    df = df.merge(opponent_df, on=['game_id', 'play_id', 'nfl_id'], how='left')
    
    # Fill missing values with defaults
    df['nearest_teammate_dist'] = df['nearest_teammate_dist'].fillna(50.0)
    df['nearest_opponent_dist'] = df['nearest_opponent_dist'].fillna(50.0)
    df['num_nearby_3yd'] = df['num_nearby_3yd'].fillna(0)
    
    return df

# Define features - 28 features (25 + 3 opponent features)
FEATURES = [
    # Base position and motion (8)
    'x', 'y', 'vx', 'vy', 's', 'a', 'ax', 'ay',
    
    # Direction encoding (4)
    'dir_sin', 'dir_cos', 'o_sin', 'o_cos',
    
    # Ball landing (3)
    'dx_to_land', 'dy_to_land', 'dist_to_land',
    
    # Player info (3)
    'pos_enc', 'is_target', 'absolute_yardline_number',
    
    # Lag features (3)
    'x_lag1', 'y_lag1', 's_lag1',
    
    # Temporal changes (1)
    'speed_change',
    
    # Field boundary (1)
    'dist_from_sideline',
    
    # Opponent interactions (3)
    'nearest_teammate_dist', 'nearest_opponent_dist', 'num_nearby_3yd'
]

print(f"Total features: {len(FEATURES)}")  # Should be 28

# Cell 3
def prepare_data_efficient(input_df, output_df, max_inp=60, max_out=40):
    """Prepare forecasting data: Input -> Output"""
    print("Preparing forecasting data...")

    input_plays = input_df.groupby(['game_id', 'play_id'])
    output_plays = output_df.groupby(['game_id', 'play_id'])

    inp_seqs, out_seqs, inp_masks, out_masks = [], [], [], []

    for (gid, pid), inp_group in tqdm(input_plays, desc="Processing"):
        try:
            out_group = output_plays.get_group((gid, pid))
        except KeyError:
            continue

        for nid in inp_group['nfl_id'].unique():
            inp_player = inp_group[inp_group['nfl_id'] == nid].sort_values('frame_id')
            out_player = out_group[out_group['nfl_id'] == nid].sort_values('frame_id')

            if len(out_player) == 0:
                continue

            inp_feat = inp_player[FEATURES].values
            out_pos = out_player[['x', 'y']].values

            # Pad/truncate input
            if len(inp_feat) > max_inp:
                inp_feat = inp_feat[-max_inp:]
                inp_mask = np.ones(max_inp)
            else:
                pad = max_inp - len(inp_feat)
                inp_feat = np.vstack([inp_feat, np.zeros((pad, len(FEATURES)))])
                inp_mask = np.concatenate([np.ones(len(inp_player)), np.zeros(pad)])

            # Pad/truncate output
            if len(out_pos) > max_out:
                out_pos = out_pos[:max_out]
                out_mask = np.ones(max_out)
            else:
                pad = max_out - len(out_pos)
                out_pos = np.vstack([out_pos, np.zeros((pad, 2))])
                out_mask = np.concatenate([np.ones(len(out_player)), np.zeros(pad)])

            inp_seqs.append(inp_feat)
            out_seqs.append(out_pos)
            inp_masks.append(inp_mask)
            out_masks.append(out_mask)

    print(f"Created {len(inp_seqs)} sequences")
    return (np.array(inp_seqs, dtype='float32'),
            np.array(out_seqs, dtype='float32'),
            np.array(inp_masks, dtype='float32'),
            np.array(out_masks, dtype='float32'))

# Cell 4
class LightweightForecaster(nn.Module):
    """Encoder-Decoder for position forecasting"""
    def __init__(self, input_dim=16, hidden_dim=256, max_out=40):
        super().__init__()
        self.max_out = max_out

        # Encoder
        self.enc_embed = nn.Linear(input_dim, hidden_dim)
        self.enc_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)

        # Decoder
        self.dec_embed = nn.Linear(2, hidden_dim)
        self.dec_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)

        # Output
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(self, x, target=None):
        B = x.size(0)

        # Encode
        enc = F.relu(self.enc_embed(x))
        _, h = self.enc_gru(enc)

        if self.training and target is not None:
            # Teacher forcing
            dec_inp = torch.cat([torch.zeros(B, 1, 2, device=x.device), target[:, :-1]], dim=1)
            dec = F.relu(self.dec_embed(dec_inp))
            dec_out, _ = self.dec_gru(dec, h)
            return self.out_proj(dec_out)
        else:
            # Autoregressive
            outputs = []
            prev = torch.zeros(B, 1, 2, device=x.device)
            h_dec = h

            for _ in range(self.max_out):
                dec = F.relu(self.dec_embed(prev))
                dec_out, h_dec = self.dec_gru(dec, h_dec)
                pos = self.out_proj(dec_out)
                outputs.append(pos)
                prev = pos

            return torch.cat(outputs, dim=1)

print("Model defined!")

# Cell 5
class SimpleDataset(Dataset):
    def __init__(self, inp, out, inp_mask, out_mask):
        self.inp = torch.from_numpy(inp)
        self.out = torch.from_numpy(out)
        self.inp_mask = torch.from_numpy(inp_mask)
        self.out_mask = torch.from_numpy(out_mask)

    def __len__(self):
        return len(self.inp)

    def __getitem__(self, i):
        return self.inp[i], self.out[i], self.inp_mask[i], self.out_mask[i]

def train_model(model, train_loader, val_loader, epochs=50):
    criterion = nn.MSELoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_rmse = float('inf')
    patience = 8
    counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0

        for inp, out, _, out_mask in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            inp, out, out_mask = inp.to(device), out.to(device), out_mask.to(device)

            optimizer.zero_grad()
            pred = model(inp, target=out)

            loss = criterion(pred, out).sum(-1) * out_mask
            loss = loss.sum() / (out_mask.sum() + 1e-6)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * len(inp)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_preds, val_tgts, val_masks = [], [], []

        with torch.no_grad():
            for inp, out, _, out_mask in val_loader:
                inp = inp.to(device)
                pred = model(inp)
                val_preds.append(pred.cpu())
                val_tgts.append(out)
                val_masks.append(out_mask)

        val_preds = torch.cat(val_preds)
        val_tgts = torch.cat(val_tgts)
        val_masks = torch.cat(val_masks)

        mask_exp = val_masks.unsqueeze(-1).expand_as(val_preds) > 0
        rmse = torch.sqrt(((val_preds[mask_exp] - val_tgts[mask_exp])**2).mean()).item()

        print(f"Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | RMSE: {rmse:.4f}")

        scheduler.step()

        if rmse < best_rmse:
            best_rmse = rmse
            counter = 0
            torch.save(model.state_dict(), "best_model.pt")
            print(f"Saved! Best: {rmse:.4f}")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping")
                break

    return best_rmse

print("Training function ready!")

# Cell 6
print("="*80)
print("TRAINING PIPELINE")
print("="*80)

# Feature engineering
print("Feature Engineering...")
train_input_enh = add_enhanced_features(train_input)
test_input_enh = add_enhanced_features(test_input)

# Train/Val split
print("Train/Val Split...")
play_keys = train_input[["game_id","play_id"]].drop_duplicates()
train_plays, val_plays = train_test_split(play_keys, test_size=0.2, random_state=SEED)

train_idx = train_input_enh.set_index(["game_id","play_id"]).index.isin(
    train_plays.set_index(["game_id","play_id"]).index
)
val_idx = train_input_enh.set_index(["game_id","play_id"]).index.isin(
    val_plays.set_index(["game_id","play_id"]).index
)

print(f"Train samples: {train_idx.sum()}, Val samples: {val_idx.sum()}")

# Prepare data
print("Preparing Data...")
inp_train, out_train, mask_inp_train, mask_out_train = prepare_data_efficient(
    train_input_enh.loc[train_idx],
    train_output[train_output.set_index(['game_id','play_id']).index.isin(
        train_input_enh.loc[train_idx].set_index(['game_id','play_id']).index
    )],
    max_inp=60, max_out=40
)
gc.collect()

inp_val, out_val, mask_inp_val, mask_out_val = prepare_data_efficient(
    train_input_enh.loc[val_idx],
    train_output[train_output.set_index(['game_id','play_id']).index.isin(
        train_input_enh.loc[val_idx].set_index(['game_id','play_id']).index
    )],
    max_inp=60, max_out=40
)
gc.collect()

print(f"Train shape: {inp_train.shape}, Val shape: {inp_val.shape}")

# Scaling
print("Scaling...")
scaler = RobustScaler()
inp_train_flat = inp_train.reshape(-1, len(FEATURES))
scaler.fit(inp_train_flat)
inp_train = scaler.transform(inp_train_flat).reshape(inp_train.shape)
inp_val = scaler.transform(inp_val.reshape(-1, len(FEATURES))).reshape(inp_val.shape)
del inp_train_flat
gc.collect()

# Save scaler
print("Saving scaler...")
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler saved")

# Dataloaders
print("Creating Dataloaders...")
train_loader = DataLoader(
    SimpleDataset(inp_train, out_train, mask_inp_train, mask_out_train),
    batch_size=64, shuffle=True
)
val_loader = DataLoader(
    SimpleDataset(inp_val, out_val, mask_inp_val, mask_out_val),
    batch_size=128, shuffle=False
)

# Train
print("Training Model...")
model = LightweightForecaster(input_dim=len(FEATURES), hidden_dim=256, max_out=40).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

best_rmse = train_model(model, train_loader, val_loader, epochs=100)

print(f"{'='*80}")
print(f"TRAINING COMPLETE - Best RMSE: {best_rmse:.4f}")
print(f"{'='*80}")

# Cell 7
# =========================================================
# INFERENCE USING KAGGLE EVALUATION API
# =========================================================
print("\n" + "="*80)
print("INFERENCE SETUP")
print("="*80)

# Load best model
print("Loading best model...")
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.eval()
print("Model loaded!")

# Load scaler
print("Loading scaler...")
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("Scaler loaded!")

try:
    import polars as pl
    import kaggle_evaluation.nfl_inference_server
    KAGGLE_MODE = True
    print("Kaggle environment detected")
except ImportError:
    KAGGLE_MODE = False
    print("Local environment - Kaggle evaluation not available")

def prepare_test_sequences(test_input_df, max_inp=60):
    """Prepare test input sequences for the model"""
    test_with_features = add_enhanced_features(test_input_df)
    
    # Group by play and player
    grouped = test_with_features.groupby(['game_id', 'play_id', 'nfl_id'])
    
    sequences = []
    metadata = []
    
    for (gid, pid, nid), group in grouped:
        group = group.sort_values('frame_id')
        inp_feat = group[FEATURES].values
        
        # Pad/truncate input
        if len(inp_feat) > max_inp:
            inp_feat = inp_feat[-max_inp:]
        else:
            pad = max_inp - len(inp_feat)
            inp_feat = np.vstack([inp_feat, np.zeros((pad, len(FEATURES)))])
        
        sequences.append(inp_feat)
        metadata.append({'game_id': gid, 'play_id': pid, 'nfl_id': nid})
    
    sequences = np.array(sequences, dtype='float32')
    
    # Apply scaler
    sequences = scaler.transform(sequences.reshape(-1, len(FEATURES))).reshape(sequences.shape)
    
    return sequences, metadata

if KAGGLE_MODE:
    def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame:
        """
        Inference function for NFL Big Data Bowl 2026.
        
        Args:
            test: DataFrame with rows we need to predict for (game_id, play_id, nfl_id, frame_id)
            test_input: DataFrame with input features for prediction
        
        Returns:
            DataFrame with 'x' and 'y' columns, same length as test
        """
        # Convert polars to pandas
        test_pd = test.to_pandas()
        test_input_pd = test_input.to_pandas()
        
        # Prepare sequences
        sequences, metadata = prepare_test_sequences(test_input_pd, max_inp=60)
        
        # Generate predictions (batch inference)
        with torch.no_grad():
            sequences_tensor = torch.from_numpy(sequences).to(device)
            predictions_all = model(sequences_tensor).cpu().numpy()  # Shape: (num_sequences, 40, 2)
        
        # Create mapping from (game_id, play_id, nfl_id) to predictions
        pred_map = {}
        for meta, pred in zip(metadata, predictions_all):
            key = (meta['game_id'], meta['play_id'], meta['nfl_id'])
            pred_map[key] = pred
        
        # Extract predictions for the specific frames in test
        results = []
        for _, row in test_pd.iterrows():
            key = (row['game_id'], row['play_id'], row['nfl_id'])
            frame_id = row['frame_id']
            
            if key in pred_map:
                # frame_id is 1-indexed in output, array is 0-indexed
                frame_idx = frame_id - 1
                if 0 <= frame_idx < 40:
                    x_pred, y_pred = pred_map[key][frame_idx]
                else:
                    # Out of range, use last prediction
                    x_pred, y_pred = pred_map[key][-1]
            else:
                # No prediction available, use field center
                x_pred, y_pred = 60.0, 26.65
            
            # Clip to field boundaries
            x_pred = np.clip(x_pred, 0.0, 120.0)
            y_pred = np.clip(y_pred, 0.0, 53.3)
            
            results.append({'x': float(x_pred), 'y': float(y_pred)})
        
        # Create prediction dataframe
        predictions_df = pl.DataFrame(results)
        
        return predictions_df
    
    print("✓ Predict function defined")
    
    # Create inference server
    inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)
    print("✓ Inference server created")
    
    # Start server based on environment
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        print("🚀 Starting inference server for competition evaluation...")
        inference_server.serve()
    else:
        print("🧪 Running local gateway for testing...")
        inference_server.run_local_gateway(('/kaggle/input/nfl-big-data-bowl-2026-prediction/',))
else:
    # Local mode: Generate submission.csv
    print("\nGenerating predictions for local submission...")
    
    # Prepare test sequences
    sequences, metadata = prepare_test_sequences(test_input, max_inp=60)
    
    # Generate predictions
    print("Running inference...")
    with torch.no_grad():
        sequences_tensor = torch.from_numpy(sequences).to(device)
        predictions_all = model(sequences_tensor).cpu().numpy()
    
    # Create prediction mapping
    pred_map = {}
    for meta, pred in zip(metadata, predictions_all):
        key = (meta['game_id'], meta['play_id'], meta['nfl_id'])
        pred_map[key] = pred
    
    # Extract predictions for test.csv
    print("Matching predictions to test rows...")
    results = []
    for _, row in test.iterrows():
        key = (row['game_id'], row['play_id'], row['nfl_id'])
        frame_id = row['frame_id']
        
        if key in pred_map:
            frame_idx = frame_id - 1
            if 0 <= frame_idx < 40:
                x_pred, y_pred = pred_map[key][frame_idx]
            else:
                x_pred, y_pred = pred_map[key][-1]
        else:
            x_pred, y_pred = 60.0, 26.65
        
        # Clip to field boundaries
        x_pred = np.clip(x_pred, 0.0, 120.0)
        y_pred = np.clip(y_pred, 0.0, 53.3)
        
        results.append({'x': float(x_pred), 'y': float(y_pred)})
    
    # Create submission
    submission = pd.DataFrame(results)
    submission.to_csv('submission.csv', index=False)
    print(f"\n✓ Submission saved! Shape: {submission.shape}")
    print(submission.head())
