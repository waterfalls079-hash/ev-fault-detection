"""EV sensor SIMULATOR (synthetic data only, numpy + pandas, no scikit-learn).

Run `python ev_sim.py` to create ev_sensor_data_large.csv and ev_profile.json.
    python ev_sim.py                 -> 400V EV-car style pack (default)
    python ev_sim.py --pack 48V      -> small 48V pack (e-scooter style)
All numbers are illustrative, NOT real vehicle limits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FEATURES = ["battery_voltage", "battery_temperature", "motor_temperature", "current",
            "vibration", "charging_voltage", "charging_current", "charger_temperature"]
TARGETS = ["battery_fault", "motor_fault", "controller_fault", "charging_fault"]

# normal = (mean, std) per feature.  fx = size of each fault's effect (scaled by random severity 0.4-1.0)
PROFILES = {
    "48V": {
        "normal": {"battery_voltage": (48, 2), "battery_temperature": (32, 3), "motor_temperature": (42, 4),
                   "current": (11, 2), "vibration": (0.3, 0.08), "charging_voltage": (54, 1.5),
                   "charging_current": (15, 1.5), "charger_temperature": (35, 3)},
        "fx": {"bat_v": -12, "bat_t": 28, "mot_t": 48, "mot_vib": 1.4, "ctl_i": 16, "ctl_mt": 4,
               "chg_v": 9, "chg_i": 8, "chg_t": 25},
    },
    "400V": {
        "normal": {"battery_voltage": (400, 8), "battery_temperature": (32, 3), "motor_temperature": (60, 6),
                   "current": (150, 15), "vibration": (0.3, 0.08), "charging_voltage": (420, 5),
                   "charging_current": (32, 3), "charger_temperature": (35, 3)},
        "fx": {"bat_v": -60, "bat_t": 28, "mot_t": 50, "mot_vib": 1.4, "ctl_i": 130, "ctl_mt": 5,
               "chg_v": 35, "chg_i": 14, "chg_t": 25},
    },
}


def simulate(n, pack="400V", seed=42, fault_prob=0.15, faults=None):
    """Return a DataFrame with the 8 sensor columns + 4 fault labels."""
    p = PROFILES[pack]
    rng = np.random.default_rng(seed)
    if faults is None:
        faults = (rng.random((n, 4)) < fault_prob).astype(int)
    else:
        faults = np.asarray(faults, dtype=int).reshape(n, 4)
    bat, mot, ctl, chg = faults.T
    d = {k: rng.normal(m, s, n) for k, (m, s) in p["normal"].items()}
    sev = lambda: rng.uniform(0.4, 1.0, n)
    fx = p["fx"]
    d["battery_voltage"] += bat * sev() * fx["bat_v"]
    d["battery_temperature"] += bat * sev() * fx["bat_t"]
    d["motor_temperature"] += mot * sev() * fx["mot_t"]
    d["vibration"] += mot * sev() * fx["mot_vib"]
    d["current"] += ctl * sev() * fx["ctl_i"]
    d["motor_temperature"] += ctl * sev() * fx["ctl_mt"]
    d["charging_voltage"] += chg * rng.choice([-1, 1], n) * sev() * fx["chg_v"]
    d["charging_current"] += chg * rng.choice([-1, 1], n) * sev() * fx["chg_i"]
    d["charger_temperature"] += chg * sev() * fx["chg_t"]
    df = pd.DataFrame(d)[FEATURES].round(2)
    for i, t in enumerate(TARGETS):
        df[t] = faults[:, i]
    return df


def preset_rows(pack="400V", severity=0.85):
    """Example readings for the dashboard dropdown, built from the profile."""
    p = PROFILES[pack]
    base = {k: m for k, (m, s) in p["normal"].items()}
    fx = p["fx"]

    def make(bat=0, mot=0, ctl=0, chg=0):
        v = dict(base)
        v["battery_voltage"] += bat * severity * fx["bat_v"]
        v["battery_temperature"] += bat * severity * fx["bat_t"]
        v["motor_temperature"] += mot * severity * fx["mot_t"] + ctl * severity * fx["ctl_mt"]
        v["vibration"] += mot * severity * fx["mot_vib"]
        v["current"] += ctl * severity * fx["ctl_i"]
        v["charging_voltage"] -= chg * severity * fx["chg_v"]
        v["charging_current"] -= chg * severity * fx["chg_i"]
        v["charger_temperature"] += chg * severity * fx["chg_t"]
        return [round(v[f], 2) for f in FEATURES]

    return {
        "Normal": make(),
        "Battery fault": make(bat=1),
        "Motor fault": make(mot=1),
        "Controller fault": make(ctl=1),
        "Charging fault": make(chg=1),
        "Battery + Motor": make(bat=1, mot=1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="400V", choices=list(PROFILES))
    ap.add_argument("--rows", type=int, default=3000)
    a = ap.parse_args()
    df = simulate(a.rows, a.pack)
    df.to_csv(BASE / "ev_sensor_data_large.csv", index=False)
    (BASE / "ev_profile.json").write_text(json.dumps({"pack": a.pack}))
    print(f"Pack profile: {a.pack}  |  rows: {len(df)}")
    print(df[TARGETS].sum().to_string())
    print("Rows with 2+ faults:", int((df[TARGETS].sum(axis=1) >= 2).sum()))
    print("Saved: ev_sensor_data_large.csv, ev_profile.json  (synthetic data)")