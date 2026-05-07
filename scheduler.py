import schedule
import time
from drift_detector import check_feature_drift, check_prediction_drift
from retrain import retrain_model
from health_report import generate_report

def run_drift_check():
    print("\n[SCHEDULER] Running drift check...")
    report = check_feature_drift(hours=24)
    drifted = any(v["drifted"] for v in report.values())
    if drifted:
        print("[SCHEDULER] Drift detected — triggering retrain...")
        retrain_model()

def run_weekly_report():
    print("\n[SCHEDULER] Generating weekly report...")
    generate_report(days=7)

# Drift check every 6 hours
schedule.every(6).hours.do(run_drift_check)

# Weekly PDF report every Monday at 8am
schedule.every().monday.at("08:00").do(run_weekly_report)

# Forced retrain every 30 days regardless of drift
schedule.every(30).days.do(lambda: retrain_model(force=True))

print("Scheduler running. Press Ctrl+C to stop.")
print("Drift check: every 6 hours")
print("Weekly report: every Monday 08:00")
print("Forced retrain: every 30 days\n")

while True:
    schedule.run_pending()
    time.sleep(60)