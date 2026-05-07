import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime

DB_PATH = "predictions.db"

# Baseline statistics captured right after training
# These come from your Phase 3 training data — update these
# with your actual values from: X_train_df.describe()
BASELINE_STATS = {
    "air_temp":   {"mean": 300.0, "std": 2.0},
    "proc_temp":  {"mean": 310.0, "std": 1.5},
    "rpm":        {"mean": 1500.0, "std": 50.0},
    "torque":     {"mean": 40.0,  "std": 10.0},
    "tool_wear":  {"mean": 108.0, "std": 63.0},
}

def check_feature_drift(hours=24, p_threshold=0.05):
    """
    Compare recent sensor distributions against training baseline.
    Uses the KS test — flags drift if distributions diverge significantly.
    p < 0.05 means the current data is statistically different from training.
    """
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(f"""
        SELECT air_temp, proc_temp, rpm, torque, tool_wear
        FROM predictions
        WHERE timestamp >= datetime('now', '-{hours} hours')
    """, conn)
    conn.close()

    if len(df) < 50:
        print(f"Not enough data yet ({len(df)} rows). Need at least 50 predictions.")
        return {}

    print(f"\n{'='*50}")
    print(f" DRIFT DETECTION REPORT — last {hours} hours")
    print(f" Analysed {len(df)} predictions")
    print(f"{'='*50}")

    drift_report = {}
    for feature, baseline in BASELINE_STATS.items():
        current_mean = df[feature].mean()
        current_std  = df[feature].std()

        # Generate synthetic baseline sample for KS test
        baseline_sample = np.random.normal(
            baseline["mean"], baseline["std"], size=1000
        )
        ks_stat, p_value = stats.ks_2samp(baseline_sample, df[feature].values)

        drifted = p_value < p_threshold
        mean_shift = ((current_mean - baseline["mean"]) / baseline["mean"]) * 100

        status = "DRIFT DETECTED" if drifted else "stable"
        print(f"\n{feature}:")
        print(f"  Baseline mean: {baseline['mean']:.1f}  |  Current mean: {current_mean:.1f}")
        print(f"  Mean shift:    {mean_shift:+.1f}%")
        print(f"  KS p-value:    {p_value:.4f}   →  {status}")

        drift_report[feature] = {
            "drifted":    drifted,
            "p_value":    round(p_value, 4),
            "mean_shift": round(mean_shift, 2),
            "status":     status
        }

    drifted_features = [f for f, v in drift_report.items() if v["drifted"]]
    if drifted_features:
        print(f"\n⚠️  DRIFT WARNING: Retraining recommended.")
        print(f"   Drifted features: {', '.join(drifted_features)}")
    else:
        print(f"\n✅ All features stable. No retraining needed yet.")

    return drift_report

def check_prediction_drift(hours=24):
    """
    Monitor whether the model's failure rate is shifting over time.
    A sudden spike in predicted failures may mean drift or a real problem.
    """
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(f"""
        SELECT DATE(timestamp) as date,
               AVG(failure_prob) as avg_prob,
               SUM(CASE WHEN risk_level='CRITICAL' THEN 1 ELSE 0 END) as alerts,
               COUNT(*) as total
        FROM predictions
        GROUP BY DATE(timestamp)
        ORDER BY date DESC
        LIMIT 7
    """, conn)
    conn.close()

    if df.empty:
        print("No prediction history yet.")
        return

    print(f"\n{'='*50}")
    print(" PREDICTION TREND — last 7 days")
    print(f"{'='*50}")
    print(df.to_string(index=False))

    if len(df) >= 2:
        recent_rate  = df.iloc[0]["avg_prob"]
        previous_rate = df.iloc[1]["avg_prob"]
        change = ((recent_rate - previous_rate) / (previous_rate + 1e-9)) * 100
        if abs(change) > 30:
            print(f"\n⚠️  Failure rate changed {change:+.1f}% vs yesterday — investigate.")

if __name__ == "__main__":
    check_feature_drift(hours=24)
    check_prediction_drift()