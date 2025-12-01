"""
Train centralized models to predict:
  - duration (B) -> regression
  - scheduling score proxy (C) -> regression

Requirements: scikit-learn, lightgbm, pandas, joblib
Install: pip install scikit-learn lightgbm pandas joblib
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score
import joblib

FEATURE_CSV = "data/processed/tasks_features.csv"
OUT_DIR = "models"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

def prepare_data(df):
    # select numerical features
    df = df.copy()
    # fill na
    df['duration'] = df['duration'].fillna(df['duration'].median())
    # Add derived features
    df['data_ratio'] = df['total_outgoing'] / (df['input_data'] + 1)
    df['io_sum'] = df['input_data'] + df['output_data'] + df['total_incoming'] + df['total_outgoing']
    # owner -> one-hot (small)
    owners = pd.get_dummies(df['owner'], prefix='owner')
    X = pd.concat([
        df[['input_data','output_data','total_incoming','total_outgoing','n_parents','n_children','cpu_req','mem_req','longest_upstream_dur','data_ratio','io_sum','priority']],
        owners
    ], axis=1)
    y_duration = df['duration'].astype(float)
    y_score = df['sched_score_proxy'].astype(float)
    return X, y_duration, y_score

def train_regressors(X, y1, y2):
    # split
    X_train, X_test, y1_train, y1_test, y2_train, y2_test = train_test_split(
        X, y1, y2, test_size=0.2, random_state=42
    )

    # scale numeric cols
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    # Model A: LightGBM for duration
    lgb_train = lgb.Dataset(X_train, label=y1_train)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'verbosity': -1,
        'seed': 42
    }
    model_duration = lgb.train(params, lgb_train, num_boost_round=100)

    # Model B: RandomForest for score (fast baseline)
    model_score = RandomForestRegressor(n_estimators=100, random_state=42)
    model_score.fit(X_train, y2_train)

    # Evaluate
    y1_pred = model_duration.predict(X_test)
    y2_pred = model_score.predict(X_test)

    print("Duration RMSE:", mean_squared_error(y1_test, y1_pred, squared=False))
    print("Duration R2:", r2_score(y1_test, y1_pred))
    print("Score RMSE:", mean_squared_error(y2_test, y2_pred, squared=False))
    print("Score R2:", r2_score(y2_test, y2_pred))

    # save
    joblib.dump(model_duration, os.path.join(OUT_DIR, "model_duration_lgb.pkl"))
    joblib.dump(model_score, os.path.join(OUT_DIR, "model_score_rf.pkl"))
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))
    print("Saved models to", OUT_DIR)
    return model_duration, model_score, scaler

if __name__ == "__main__":
    if not os.path.exists(FEATURE_CSV):
        raise SystemExit("Features file not found. Run the featurizer first: python src/features/featurize.py")
    df = pd.read_csv(FEATURE_CSV)
    X, y1, y2 = prepare_data(df)
    train_regressors(X, y1, y2)
