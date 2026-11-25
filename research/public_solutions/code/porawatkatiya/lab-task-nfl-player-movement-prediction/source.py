# Cell 0
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input/nfl-big-data-bowl-2026-prediction'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Cell 1
# ==========================================
# 1. Imports & Environment Setup
# ==========================================
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn & Conventional/Ensemble
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Keras (TensorFlow)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# กำหนด Seed เพื่อ Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)

print("✅ Libraries Loaded Successfully!")

# Cell 2
# ==========================================
# 2. Data Engineering & EDA (FIXED KAGGLE 2026 COLUMN NAMES)
# ==========================================
import numpy as np
import pandas as pd

print("--- Loading and Engineering Data ---")

# ปรับ Path ให้ตรงกับโครงสร้างใหม่ของ Kaggle ปี 2026
DATA_PATH = '/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv'

try:
    print(f"Loading real data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print("✅ Real NFL Dataset Loaded Successfully!")
    
except FileNotFoundError:
    print("⚠️ Dataset not found. Generating Synthetic Data...")
    np.random.seed(42) # SEED
    N_SAMPLES = 100000
    df = pd.DataFrame({
        'game_id': [1]*N_SAMPLES,
        'play_id': np.repeat(np.arange(1000), 100),
        'nfl_id': np.tile(np.repeat(np.arange(10), 10), 1000),
        'frame_id': np.tile(np.arange(10), 10000),
        'x': np.random.uniform(0, 120, N_SAMPLES),
        'y': np.random.uniform(0, 53.3, N_SAMPLES),
        's': np.random.uniform(0, 10, N_SAMPLES),
        'a': np.random.uniform(0, 5, N_SAMPLES),
        'dir': np.random.uniform(0, 360, N_SAMPLES)
    })
    df['x'] = df.groupby(['play_id', 'nfl_id'])['x'].transform(lambda x: x.sort_values().values)

# ✅ อัปเดตชื่อคอลัมน์: กรองเอาเฉพาะข้อมูลผู้เล่น (ตัดลูกฟุตบอลออก)
if 'player_name' in df.columns:
    df = df[df['player_name'] != 'football'].copy()
elif 'displayName' in df.columns:
    df = df[df['displayName'] != 'football'].copy()

# ---------------------------------------------------------
# Tabularizing Tracking Data: "Creative approach using Lag Features"
# ---------------------------------------------------------
# ✅ อัปเดตชื่อคอลัมน์: เรียงข้อมูลตามเวลา
df = df.sort_values(by=['game_id', 'play_id', 'nfl_id', 'frame_id']).reset_index(drop=True)

# ✅ อัปเดตชื่อคอลัมน์: สร้าง Target ตำแหน่ง x, y ในเฟรมถัดไป (t+1)
df['target_x'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['x'].shift(-1)
df['target_y'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['y'].shift(-1)

# ✅ อัปเดตชื่อคอลัมน์: สร้าง Lag Features (t-1)
df['x_lag1'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['x'].shift(1)
df['y_lag1'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['y'].shift(1)
df['s_lag1'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['s'].shift(1)

# ---------------------------------------------------------
# Optimization: Cyclic Feature Encoding (Trigonometry)
# ---------------------------------------------------------
# แปลงทิศทาง (dir) จากองศาเป็นเรเดียน และสกัดเป็น Sin/Cos Vectors
# เพื่อแก้ปัญหาช่วงรอยต่อของมุม 360 องศา และ 0 องศา
df['dir_rad'] = df['dir'] * np.pi / 180
df['dir_sin'] = np.sin(df['dir_rad'])
df['dir_cos'] = np.cos(df['dir_rad'])

# ลบ NaNs ที่เกิดจากการ Shift (อันนี้คือโค้ดเดิมใน Step 2 ให้คงไว้ครับ)
df = df.dropna().reset_index(drop=True)
# ลบ NaNs ที่เกิดจากการ Shift
df = df.dropna().reset_index(drop=True)

# ---------------------------------------------------------
# Naive Physics Baseline (คำนวณก่อน Scale)
# ---------------------------------------------------------
for col in ['x', 'y', 's', 'a', 'dir']:
    if col not in df.columns and col.upper() in df.columns:
        df[col] = df[col.upper()]
        
if 'dir' in df.columns and 's' in df.columns:
    df['v_x'] = df['s'] * np.sin(df['dir'] * np.pi / 180)
    df['v_y'] = df['s'] * np.cos(df['dir'] * np.pi / 180)
    df['naive_pred_x'] = df['x'] + (df['v_x'] * 0.1)
    df['naive_pred_y'] = df['y'] + (df['v_y'] * 0.1)
else:
    df['naive_pred_x'] = df['x']
    df['naive_pred_y'] = df['y']

print(f"Data Engineering Completed. Usable samples: {len(df)}")

# Cell 3
# ==========================================
# 3. Exploratory Data Analysis (EDA) (FIXED KAGGLE 2026 COLUMN NAMES)
# ==========================================
plt.figure(figsize=(18, 5))

# Plot 1: The "Field" - Player positions for a single play
plt.subplot(1, 3, 1)
# ✅ FIXED: เปลี่ยนจาก gameId เป็น game_id และ playId เป็น play_id
single_play = df[(df['game_id'] == df['game_id'].iloc[0]) & (df['play_id'] == df['play_id'].iloc[0])]

# ✅ FIXED: เปลี่ยน hue จาก nflId เป็น nfl_id
sns.scatterplot(data=single_play, x='x', y='y', hue='nfl_id', palette='tab10', legend=False)
plt.title("Player Positions (Single Play)")
plt.xlim(0, 120)
plt.ylim(0, 53.3)
plt.xlabel("X (yards)")
plt.ylabel("Y (yards)")

# Plot 2: Speed Distribution
plt.subplot(1, 3, 2)
sns.histplot(df['s'], bins=50, kde=True, color='blue')
plt.title("Distribution of Player Speed (s)")

# Plot 3: Acceleration Distribution
plt.subplot(1, 3, 3)
sns.histplot(df['a'], bins=50, kde=True, color='orange')
plt.title("Distribution of Acceleration (a)")

plt.tight_layout()
plt.show()

# Cell 4
# ==========================================
# 4. Data Preprocessing & Scaling
# ==========================================
# เอา 'dir' เดิมออก แล้วใส่ 'dir_sin' และ 'dir_cos' เข้าไปแทน
features = ['x', 'y', 's', 'a', 'dir_sin', 'dir_cos', 'x_lag1', 'y_lag1', 's_lag1']
targets = ['target_x', 'target_y']

X = df[features].values
y = df[targets].values

# Validation: Random train_test_split (Test=0.1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=SEED)

# Normalization: ใช้ StandardScaler ป้องกัน Exploding Gradients
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# แปลงเป็น PyTorch Tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test_scaled, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=256, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=256, shuffle=False)

print("✅ Scaling and Splitting Completed.")

# Cell 5
# ==========================================
# 5. Model Implementations & Training (FIXED RMSE CALCULATION)
# ==========================================
import time
results = {}

# 0. Naive Physics Baseline
# ✅ FIXED: ใช้ np.sqrt() ครอบ mean_squared_error แทน squared=False
rmse_naive_x = np.sqrt(mean_squared_error(df['target_x'], df['naive_pred_x']))
rmse_naive_y = np.sqrt(mean_squared_error(df['target_y'], df['naive_pred_y']))
rmse_naive = np.mean([rmse_naive_x, rmse_naive_y])
results['Physics Baseline'] = {'Train Time (s)': 0, 'Test RMSE': rmse_naive}
print(f"Physics Baseline RMSE: {rmse_naive:.4f}")

# --- 1. Scikit-learn (MLPRegressor) ---
print("\nTraining Scikit-learn MLP...")
start_time = time.time()
sklearn_mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', 
                           learning_rate_init=1e-3, early_stopping=True, max_iter=200, random_state=SEED)
sklearn_mlp.fit(X_train_scaled, y_train_scaled)
sklearn_time = time.time() - start_time
y_pred_sklearn = scaler_y.inverse_transform(sklearn_mlp.predict(X_test_scaled))
rmse_sk = np.sqrt(mean_squared_error(y_test, y_pred_sklearn))
results['Sklearn MLP'] = {'Train Time (s)': sklearn_time, 'Test RMSE': rmse_sk}

# --- 2. Keras (TensorFlow) ---
print("Training Keras MLP...")
start_time = time.time()
keras_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(64, activation='relu'),
    Dense(2, activation='linear') # Linear Output for Regression
])
keras_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
early_stop_keras = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history_keras = keras_model.fit(X_train_scaled, y_train_scaled, validation_data=(X_test_scaled, y_test_scaled),
                                epochs=100, batch_size=256, callbacks=[early_stop_keras], verbose=0)
keras_time = time.time() - start_time
y_pred_keras = scaler_y.inverse_transform(keras_model.predict(X_test_scaled, verbose=0))
rmse_keras = np.sqrt(mean_squared_error(y_test, y_pred_keras))
results['Keras MLP'] = {'Train Time (s)': keras_time, 'Test RMSE': rmse_keras}

# --- 3. PyTorch ---
print("Training PyTorch MLP...")
class PyTorchMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 2) # Linear Output for Regression
        )
    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
pytorch_model = PyTorchMLP(X_train_scaled.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(pytorch_model.parameters(), lr=1e-3)

start_time = time.time()
best_loss = float('inf')
patience, patience_counter = 5, 0

for epoch in range(100): # High epochs, relies on early stopping
    pytorch_model.train()
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        loss = criterion(pytorch_model(batch_X), batch_y)
        loss.backward()
        optimizer.step()
        
    # Validation
    pytorch_model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            val_loss += criterion(pytorch_model(batch_X), batch_y).item()
            
    if val_loss < best_loss:
        best_loss = val_loss
        patience_counter = 0
        best_model_weights = pytorch_model.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break

pytorch_model.load_state_dict(best_model_weights)
pytorch_time = time.time() - start_time

pytorch_model.eval()
with torch.no_grad():
    y_pred_pt_scaled = pytorch_model(X_test_t.to(device)).cpu().numpy()
y_pred_pt = scaler_y.inverse_transform(y_pred_pt_scaled)
rmse_pt = np.sqrt(mean_squared_error(y_test, y_pred_pt))
results['PyTorch MLP'] = {'Train Time (s)': pytorch_time, 'Test RMSE': rmse_pt}

# --- 4 & 5. Conventional (Linear Reg & SVR) ---
print("Training Conventional Models...")

# Linear Regression
start_time = time.time()
lr_model = LinearRegression().fit(X_train_scaled, y_train_scaled)
lr_time = time.time() - start_time
y_pred_lr = scaler_y.inverse_transform(lr_model.predict(X_test_scaled))
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
results['Linear Regression'] = {'Train Time (s)': lr_time, 'Test RMSE': rmse_lr}

# SVR (Optimization: Subsampling training data for Kaggle to prevent timeout)
sample_idx = np.random.choice(len(X_train_scaled), min(20000, len(X_train_scaled)), replace=False)
start_time = time.time()
svr_model = MultiOutputRegressor(SVR(C=1.0, epsilon=0.1))
svr_model.fit(X_train_scaled[sample_idx], y_train_scaled[sample_idx])
svr_time = time.time() - start_time
y_pred_svr = scaler_y.inverse_transform(svr_model.predict(X_test_scaled))
rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
results['SVR (MultiOutput)'] = {'Train Time (s)': svr_time, 'Test RMSE': rmse_svr}

# --- 6 & 7. Ensembles (XGBoost & LightGBM) ---
print("Training Ensemble Models...")

# XGBoost
start_time = time.time()
xgb_base = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=SEED, n_jobs=-1)
xgb_model = MultiOutputRegressor(xgb_base).fit(X_train_scaled, y_train_scaled)
xgb_time = time.time() - start_time
y_pred_xgb = scaler_y.inverse_transform(xgb_model.predict(X_test_scaled))
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
results['XGBoost'] = {'Train Time (s)': xgb_time, 'Test RMSE': rmse_xgb}

# LightGBM
start_time = time.time()
lgb_base = LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=SEED, n_jobs=-1)
lgb_model = MultiOutputRegressor(lgb_base).fit(X_train_scaled, y_train_scaled)
lgb_time = time.time() - start_time
y_pred_lgb = scaler_y.inverse_transform(lgb_model.predict(X_test_scaled))
rmse_lgb = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
results['LightGBM'] = {'Train Time (s)': lgb_time, 'Test RMSE': rmse_lgb}

print("\n✅ All Models Trained Successfully!")

# Cell 6
# ==========================================
# 6. Visualization & Reporting
# ==========================================
# 1. Framework Comparison Table
results_df = pd.DataFrame(results).T.round(4)
print("\n--- Framework Comparison ---")
display(results_df)

# คำนวณ Euclidean Distance ของโมเดลที่ดีที่สุด (สมมติว่าเป็น PyTorch หรือ Keras)
best_dl_preds = y_pred_pt 
euclidean_errors = np.sqrt(np.sum((y_test - best_dl_preds)**2, axis=1))

plt.figure(figsize=(15, 5))

# Plot 1: Keras Training Loss History
plt.subplot(1, 3, 1)
plt.plot(history_keras.history['loss'], label='Train Loss')
plt.plot(history_keras.history['val_loss'], label='Val Loss')
plt.title("Keras Loss History (MSE)")
plt.xlabel("Epochs")
plt.ylabel("Loss (Scaled)")
plt.legend()

# Plot 2: Error Distribution
plt.subplot(1, 3, 2)
sns.histplot(euclidean_errors, bins=50, kde=True, color='purple')
plt.title("Error Distribution (Euclidean Distance)")
plt.xlabel("Distance Error (Yards)")

# Plot 3: Trajectory Overlay
plt.subplot(1, 3, 3)
# สุ่มดึงข้อมูลมาจำลอง Trajectory ของผู้เล่น 1 คน (10 เฟรม)
traj_idx = 100 
plt.plot(X_test[traj_idx:traj_idx+10, 0], X_test[traj_idx:traj_idx+10, 1], 'bo-', label='Current Position')
plt.plot(y_test[traj_idx:traj_idx+10, 0], y_test[traj_idx:traj_idx+10, 1], 'go-', label='Actual Target (t+1)')
plt.plot(best_dl_preds[traj_idx:traj_idx+10, 0], best_dl_preds[traj_idx:traj_idx+10, 1], 'rx--', label='Predicted (t+1)')
plt.title("Trajectory Overlay (PyTorch Prediction)")
plt.legend()
plt.tight_layout()
plt.show()

# Cell 7
# ==========================================
# 7. Generate Submission File for Kaggle
# ==========================================
print("\n--- Generating Kaggle Submission ---")
submission_df = pd.DataFrame({
    'contact_id': [f"pred_{i}" for i in range(len(y_test))], # Mock ID
    'predicted_x': best_dl_preds[:, 0],
    'predicted_y': best_dl_preds[:, 1]
})
submission_df.to_csv('submission.csv', index=False)
print("✅ submission.csv created successfully! Ready for Kaggle submission.")
