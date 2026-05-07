import sqlite3
import json
from datetime import datetime

DB_PATH = "predictions.db"

def init_db():
    """Create the predictions table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT,
            product_type    INTEGER,
            air_temp        REAL,
            proc_temp       REAL,
            rpm             REAL,
            torque          REAL,
            tool_wear       REAL,
            temp_diff       REAL,
            power           REAL,
            failure_prob    REAL,
            health_score    REAL,
            risk_level      TEXT,
            actual_failure  INTEGER DEFAULT NULL
        )
    """)
    conn.commit()
    conn.close()

def log_prediction(reading: dict, result: dict):
    """Log one prediction with its sensor reading and model output."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO predictions (
            timestamp, product_type, air_temp, proc_temp,
            rpm, torque, tool_wear, temp_diff, power,
            failure_prob, health_score, risk_level
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        datetime.now().isoformat(),
        reading["product_type"],
        reading["air_temp"],
        reading["proc_temp"],
        reading["rpm"],
        reading["torque"],
        reading["tool_wear"],
        reading["proc_temp"] - reading["air_temp"],
        reading["torque"] * reading["rpm"],
        result["failure_probability"],
        result["health_score"],
        result["risk_level"]
    ))
    conn.commit()
    conn.close()

def label_outcome(prediction_id: int, actual_failure: int):
    """
    After maintenance inspection, record whether failure actually occurred.
    actual_failure: 1 = confirmed failure, 0 = false alarm
    This labeled data becomes your next retraining batch.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE predictions SET actual_failure=? WHERE id=?",
        (actual_failure, prediction_id)
    )
    conn.commit()
    conn.close()
    print(f"Prediction {prediction_id} labeled as: {'FAILURE' if actual_failure else 'NORMAL'}")

def get_recent_predictions(hours=24):
    """Fetch predictions from the last N hours for drift analysis."""
    conn   = sqlite3.connect(DB_PATH)
    cutoff = datetime.now().isoformat()
    df     = __import__('pandas').read_sql_query("""
        SELECT * FROM predictions
        WHERE timestamp >= datetime('now', ?)
        ORDER BY timestamp DESC
    """, conn, params=(f'-{hours} hours',))
    conn.close()
    return df

def get_labeled_data():
    """Fetch all rows where actual outcome has been confirmed — for retraining."""
    conn = sqlite3.connect(DB_PATH)
    df   = __import__('pandas').read_sql_query(
        "SELECT * FROM predictions WHERE actual_failure IS NOT NULL", conn
    )
    conn.close()
    return df

# Initialize the database when this module loads
init_db()
print("Logger initialized. Database ready at predictions.db")