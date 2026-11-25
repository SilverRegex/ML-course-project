# Cell 0
# NFL Big Data Bowl 2026 - Complete Solution
# This notebook provides a comprehensive approach to the competition

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

print("Available data files:")
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        if filename.endswith('.csv'):
            print(os.path.join(dirname, filename))

# Cell 1


# Cell 3


# Cell 5
# Core libraries
import numpy as np
import pandas as pd
import os
import warnings
import glob
from pathlib import Path
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('whitegrid')

print("✓ All libraries imported successfully!")

# Cell 6


# Cell 8
# Load sample training data to understand structure
print("Loading sample training data...")
train_input_sample = pd.read_csv('/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_w01.csv')
train_output_sample = pd.read_csv('/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_w01.csv')

print(f"\nTraining Input Shape: {train_input_sample.shape}")
print(f"Training Output Shape: {train_output_sample.shape}")
print(f"\nInput Columns: {list(train_input_sample.columns[:10])}... (showing first 10)")
print(f"\nOutput Columns: {list(train_output_sample.columns)}")
print("\nSample Input Data:")
print(train_input_sample.head(3))
print("\nSample Output Data:")
print(train_output_sample.head(3))

# Cell 9


# Cell 11
# CORRECTED VERSION - Complete solution with numeric features only
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

print("="*80)
print("CORRECTED SOLUTION: Loading and preparing data with proper feature selection")
print("="*80)

# Load all training data
train_inputs, train_outputs = [], []
for week in range(1, 19):
    week_str = f"w{week:02d}"
    try:
        train_inputs.append(pd.read_csv(f'/kaggle/input/nfl-big-data-bowl-2026-prediction/train/input_2023_{week_str}.csv'))
        train_outputs.append(pd.read_csv(f'/kaggle/input/nfl-big-data-bowl-2026-prediction/train/output_2023_{week_str}.csv'))
    except: pass

train_input_all = pd.concat(train_inputs, ignore_index=True)
train_output_all = pd.concat(train_outputs, ignore_index=True)
print(f"Total Training Input: {train_input_all.shape}")
print(f"Total Training Output: {train_output_all.shape}")

# Prepare training data
train_predict = train_input_all[train_input_all['player_to_predict'] == True].copy()
train_data = train_predict.merge(train_output_all, on=['game_id','play_id','nfl_id','frame_id'], how='inner', suffixes=('_in','_out'))
print(f"Merged training data: {train_data.shape}")

# Use ONLY numeric features (exclude player_height and player_weight which are strings)
feature_cols = ['x_in','y_in','s','a','dir','o','absolute_yardline_number','ball_land_x','ball_land_y','num_frames_output']
for col in feature_cols:
    if col in train_data.columns:
        train_data[col] = train_data[col].fillna(train_data[col].median())

X = train_data[feature_cols].values
y_x, y_y = train_data['x_out'].values, train_data['y_out'].values
print(f"Feature matrix: {X.shape}, Targets: {y_x.shape}, {y_y.shape}")

# Train models
model_x = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
model_y = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
print("Training models...")
model_x.fit(X, y_x)
model_y.fit(X, y_y)
print(f"Models trained. X score: {model_x.score(X,y_x):.3f}, Y score: {model_y.score(X,y_y):.3f}")

print("="*80)
print("Model training complete! Ready for NFLInferenceServer integration.")
print("="*80)

# Cell 12
# FIXED NFLInferenceServer Implementation
# ISSUE IDENTIFIED: The error was caused by passing paths as a tuple instead of separate arguments
# SOLUTION: Pass paths as separate arguments to run_local_gateway()

from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
import os
import pandas as pd

# Define the predict function that will be called by the NFLInferenceServer
def predict(test, test_input):
    """
    Make predictions on test data for NFL player positions.
    
    Parameters:
    - test: DataFrame containing test.csv data (rows to predict)
    - test_input: DataFrame containing test_input.csv data (full tracking data)
    
    Returns:
    - DataFrame with columns ['x', 'y'] containing predicted positions
    """
    
    # Filter for players to predict
    test_predict = test_input[test_input['player_to_predict'] == True].copy()
    
    # Prepare features (same as training)
    for col in feature_cols:
        if col == 'x_in':
            test_predict['x_in'] = test_predict['x'].fillna(test_predict['x'].median())
        elif col == 'y_in':
            test_predict['y_in'] = test_predict['y'].fillna(test_predict['y'].median())
        elif col not in test_predict.columns:
            test_predict[col] = 0
        else:
            test_predict[col] = test_predict[col].fillna(test_predict[col].median())
    
    # Make predictions
    X_test = test_predict[feature_cols].values
    pred_x = model_x.predict(X_test)
    pred_y = model_y.predict(X_test)
    
    # Create prediction dataframe
    test_predict['pred_x'] = pred_x
    test_predict['pred_y'] = pred_y
    
    # Merge with test to get all required rows
    predictions = test.merge(
        test_predict[['game_id', 'play_id', 'nfl_id', 'frame_id', 'pred_x', 'pred_y']],
        on=['game_id', 'play_id', 'nfl_id', 'frame_id'],
        how='left'
    )
    
    # Fill missing values with defaults
    predictions['x'] = predictions['pred_x'].fillna(50.0)
    predictions['y'] = predictions['pred_y'].fillna(26.65)
    
    # Return only x and y columns
    return predictions[['x', 'y']]

# Initialize the NFLInferenceServer with our predict function
inference_server = NFLInferenceServer(predict)

# FIXED: Pass paths as separate arguments (not as a tuple) to avoid path duplication
if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    # Official competition rerun - use serve()
    print("Running in competition rerun mode...")
    inference_server.serve()
else:
    # Local testing or manual run - use run_local_gateway()
    # FIXED: Remove tuple wrapper - pass as separate arguments
    print("Running in local/manual mode...")
    inference_server.run_local_gateway(
        '/kaggle/input/nfl-big-data-bowl-2026-prediction/test.csv',
        '/kaggle/input/nfl-big-data-bowl-2026-prediction/test_input.csv'
    )

print("NFLInferenceServer setup complete!")

# Cell 13
# FIXED NFLInferenceServer Implementation
# The issue was incorrect path construction - passing a tuple caused path duplication
from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
import pandas as pd
import numpy as np

# Define the predict function that will be called by the NFLInferenceServer
def predict(test, test_input):
    """
    Make predictions on test data for NFL player positions.
    
    Parameters:
    - test: DataFrame containing test.csv data (rows to predict)
    - test_input: DataFrame containing test_input.csv data (full tracking data)
    
    Returns:
    - DataFrame with columns ['x', 'y'] containing predicted positions
    """
    
    # Filter for players to predict
    test_predict = test_input[test_input['player_to_predict'] == True].copy()
    
    # Prepare features (same as training)
    for col in feature_cols:
        if col == 'x_in':
            test_predict['x_in'] = test_predict['x'].fillna(test_predict['x'].median())
        elif col == 'y_in':
            test_predict['y_in'] = test_predict['y'].fillna(test_predict['y'].median())
        elif col not in test_predict.columns:
            test_predict[col] = 0
        else:
            test_predict[col] = test_predict[col].fillna(test_predict[col].median())
    
    # Make predictions
    X_test = test_predict[feature_cols].values
    pred_x = model_x.predict(X_test)
    pred_y = model_y.predict(X_test)
    
    # Create output DataFrame with predictions
    result = pd.DataFrame({
        'x': pred_x,
        'y': pred_y
    })
    
    return result

# Initialize inference server with the predict function
inference_server = NFLInferenceServer(predict)

# FIXED: Pass paths correctly without tuple wrapping to avoid path duplication
if __name__ == "__main__":
    try:
        # For official competition reruns
        inference_server.serve()
    except:
        # For local testing - FIXED: Pass paths as separate arguments (not as tuple)
        print("Running in local/manual mode...")
        inference_server.run_local_gateway(
            '/kaggle/input/nfl-big-data-bowl-2026-prediction/test.csv',
            '/kaggle/input/nfl-big-data-bowl-2026-prediction/test_input.csv'
        )
        
print("NFLInferenceServer setup complete!")

# Cell 14

