# Cell 0
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Cell 1
import os
import pandas as pd
import polars as pl
import numpy as np
import kaggle_evaluation.nfl_inference_server

def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pd.DataFrame:
    
    # Convert Polars to Pandas if needed
    if isinstance(test, pl.DataFrame):
        test = test.to_pandas()
    
    n = len(test)

    if n == 0:
        print("Empty test dataframe — returning empty output.")
        return pd.DataFrame({"x": [], "y": []})
    
    # Numeric columns
    num_cols = test.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(num_cols) > 0:
        X = test[num_cols].astype(float).fillna(0).values
        
        # Safe scaling
        min_vals = X.min(axis=0)
        ptp_vals = X.ptp(axis=0)
        ptp_vals[ptp_vals == 0] = 1e-6
        
        X_scaled = (X - min_vals) / ptp_vals
        
        base_pred = X_scaled.mean(axis=1)
        noise = np.random.uniform(-0.01, 0.01, size=n)
        
        x_pred = base_pred + noise
        y_pred = base_pred + noise
    else:
        x_pred = np.zeros(n)
        y_pred = np.zeros(n)
    
    predictions = pd.DataFrame({
        "x": x_pred,
        "y": y_pred
    })
    
    # ⭐ PRINT OUTPUT HERE ⭐
    print("\n===== PREDICTION OUTPUT =====")
    print(predictions.head(10))
    print("Total predictions:", len(predictions))
    print("=============================\n")

    return predictions


# ===============================
#        SERVER SETUP
# ===============================

inference_server = kaggle_evaluation.nfl_inference_server.NFLInferenceServer(predict)

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway(("/kaggle/input/nfl-big-data-bowl-2026-prediction/",))

