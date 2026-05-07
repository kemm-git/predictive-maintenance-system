import requests
import numpy as np
import time
import random
from datetime import datetime

API_URL = "http://localhost:8000/predict"

def simulate_normal_reading():
    """Generate sensor values typical of healthy pump operation."""
    return {
        "product_type": random.choice([0, 1, 2]),
        "air_temp":   round(np.random.normal(300, 2), 1),
        "proc_temp":  round(np.random.normal(310, 1.5), 1),
        "rpm":        round(np.random.normal(1500, 50)),
        "torque":     round(np.random.normal(40, 5), 1),
        "tool_wear":  round(np.random.uniform(0, 200), 1)
    }

def simulate_failure_reading(failure_type="heat"):
    """Inject a failure scenario into the sensor stream."""
    reading = simulate_normal_reading()

    if failure_type == "heat":
        # Heat dissipation failure: temperatures spike
        reading["proc_temp"] += np.random.uniform(12, 20)
        reading["air_temp"]  += np.random.uniform(5, 10)

    elif failure_type == "power":
        # Power failure: torque and RPM go unstable
        reading["torque"] += np.random.uniform(20, 35)
        reading["rpm"]    -= np.random.uniform(200, 400)

    elif failure_type == "wear":
        # Overstrain: tool wear critically high
        reading["tool_wear"] = np.random.uniform(220, 250)
        reading["torque"]   += np.random.uniform(15, 25)

    return reading

def run_simulation(cycles=50, failure_every=10):
    """
    Run the pump simulation.
    Injects a failure reading every `failure_every` cycles.
    """
    print(f"\n{'='*55}")
    print(" PUMP HEALTH MONITORING — LIVE SIMULATION")
    print(f"{'='*55}\n")

    for i in range(1, cycles + 1):
        # Inject failure every N cycles for testing
        if i % failure_every == 0:
            failure_type = random.choice(["heat", "power", "wear"])
            reading = simulate_failure_reading(failure_type)
            injected = f"[INJECTED: {failure_type} failure]"
        else:
            reading = simulate_normal_reading()
            injected = ""

        try:
            resp = requests.post(API_URL, json=reading, timeout=10)
            result = resp.json()

            ts    = datetime.now().strftime("%H:%M:%S")
            risk  = result["risk_level"]
            score = result["health_score"]
            prob  = result["failure_probability"]

            # Color-coded console output
            if risk == "CRITICAL":
                tag = "*** CRITICAL ALERT ***"
            elif risk == "WARNING":
                tag = "!  WARNING            "
            else:
                tag = "   OK                 "

            print(f"[{ts}] Cycle {i:03d} | Health: {score:5.1f}% | "
                  f"P(fail): {prob:.3f} | {tag} {injected}")
        

        except requests.exceptions.Timeout:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] Cycle {i:03d} | ⏱️ Request timed out – skipping")
        except requests.exceptions.ConnectionError:
            print("API not reachable – is uvicorn running?")
            break
        except Exception as e:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] Cycle {i:03d} | ❌ Error: {e}")


        time.sleep(2)  # 1 reading per second

if __name__ == "__main__":
    run_simulation(cycles=60, failure_every=10)