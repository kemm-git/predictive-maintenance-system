import pandas as pd
import numpy as np
import joblib
import sqlite3
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, recall_score
from imblearn.over_sampling import SMOTE

ORIGINAL_DATA_PATH = "ai4i2020.csv"
MODEL_PATH         = "failure_model.pkl"
SCALER_PATH        = "scaler.pkl"
THRESHOLD_PATH     = "threshold.pkl"
MIN_NEW_SAMPLES    = 200   # minimum new labeled rows before retraining

FEATURE_COLS = [
    'Type', 'air_temp', 'proc_temp', 'rpm', 'torque', 'tool_wear',
    'temp_diff', 'power', 'torque_wear_ratio', 'rpm_torque_interaction',
    'wear_stage'
]

def load_combined_data():
    """
    Combine original training data with new labeled production data.
    This is how the model learns from real-world outcomes over time.
    """
    # Load original dataset
    original = pd.read_csv(ORIGINAL_DATA_PATH)
    original = original.drop(columns=['UDI', 'Product ID'])
    original['Type'] = original['Type'].map({'L': 0, 'M': 1, 'H': 2})
    original = original.rename(columns={
        'Air temperature [K]':     'air_temp',
        'Process temperature [K]': 'proc_temp',
        'Rotational speed [rpm]':  'rpm',
        'Torque [Nm]':             'torque',
        'Tool wear [min]':         'tool_wear',
        'Machine failure':         'failure'
    })

    # Load new labeled production data from database
    conn     = sqlite3.connect("predictions.db")
    new_data = pd.read_sql_query(
        "SELECT * FROM predictions WHERE actual_failure IS NOT NULL", conn
    )
    conn.close()

    print(f"Original data:      {len(original)} rows")
    print(f"New labeled data:   {len(new_data)} rows")

    if len(new_data) < MIN_NEW_SAMPLES:
        print(f"\nNot enough new data to retrain. "
              f"Need {MIN_NEW_SAMPLES}, have {len(new_data)}.")
        print("Retraining on original data only.")

    return original, new_data

def engineer_features(df):
    """Apply the same feature engineering as Phase 3."""
    df = df.copy()
    df['temp_diff']           = df['proc_temp'] - df['air_temp']
    df['power']               = df['torque'] * df['rpm']
    df['torque_wear_ratio']   = df['torque'] / (df['tool_wear'] + 1)
    df['rpm_torque_interaction'] = df['rpm'] / (df['torque'] + 1)
    df['wear_stage']          = pd.cut(
        df['tool_wear'], bins=[0, 80, 160, 250],
        labels=[0, 1, 2], include_lowest=True
    )
    df['wear_stage'] = df['wear_stage'].fillna(0).astype(int)   # fill missing with 0 (early stage)
    return df

def retrain_model(force=False):
    """
    Full retraining pipeline.
    force=True skips the minimum sample check.
    """
    print(f"\n{'='*55}")
    print(f" MODEL RETRAINING — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*55}\n")

    original, new_data = load_combined_data()

    if not force and len(new_data) < MIN_NEW_SAMPLES:
        return False

    # Prepare original data
    original = engineer_features(original)
    X_orig   = original[FEATURE_COLS]
    y_orig   = original['failure']

    # Merge with new production data if available
    if len(new_data) >= 10:
        new_data = new_data.rename(columns={'actual_failure': 'failure'})
        new_data = engineer_features(new_data)
        X_new = new_data[FEATURE_COLS]
        y_new = new_data['failure']
        X_combined = pd.concat([X_orig, X_new], ignore_index=True)
        y_combined = pd.concat([y_orig, y_new], ignore_index=True)
        print(f"Combined dataset:  {len(X_combined)} rows")
    else:
        X_combined = X_orig
        y_combined = y_orig

    # Balance with SMOTE
    smote               = SMOTE(random_state=42)
    X_res, y_res        = smote.fit_resample(X_combined, y_combined)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )

    # Scale
    new_scaler      = StandardScaler()
    X_train_scaled  = new_scaler.fit_transform(X_train)
    X_test_scaled   = new_scaler.transform(X_test)

    # Train model
    print("\nTraining new model...")
    new_model = RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    new_model.fit(X_train_scaled, y_train)

    # Evaluate
    y_prob   = new_model.predict_proba(X_test_scaled)[:, 1]
    threshold = 0.30
    y_pred   = (y_prob >= threshold).astype(int)
    recall   = recall_score(y_test, y_pred)

    print("\nNew model performance:")
    print(classification_report(y_test, y_pred,
          target_names=['Normal', 'Failure']))

    # Only save if new model is better or equal
    try:
        old_model  = joblib.load(MODEL_PATH)
        old_scaler = joblib.load(SCALER_PATH)
        old_preds  = (old_model.predict_proba(
                        old_scaler.transform(X_test))[:, 1] >= threshold
                     ).astype(int)
        old_recall = recall_score(y_test, old_preds)
        print(f"\nOld model recall: {old_recall*100:.1f}%")
        print(f"New model recall: {recall*100:.1f}%")

        if recall >= old_recall - 0.02:   # allow 2% tolerance
            save = True
            print("✅ New model is better or equal — saving.")
        else:
            save = False
            print("⚠️  New model is worse — keeping old model.")
    except FileNotFoundError:
        save = True
        print("No existing model found — saving new model.")

    if save:
        # Version the old model before overwriting
        version_tag = datetime.now().strftime("%Y%m%d_%H%M")
        if os.path.exists(MODEL_PATH):
            os.rename(MODEL_PATH, f"failure_model_{version_tag}.pkl")
        joblib.dump(new_model,   MODEL_PATH)
        joblib.dump(new_scaler,  SCALER_PATH)
        joblib.dump(threshold,   THRESHOLD_PATH)
        print(f"\nNew model saved. Previous version archived as "
              f"failure_model_{version_tag}.pkl")

    return save

if __name__ == "__main__":
    retrain_model(force=True)   # force=True for manual runs