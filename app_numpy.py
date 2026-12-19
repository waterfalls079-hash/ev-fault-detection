import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import ev_sim  # shared simulator (synthetic data)

MODEL = BASE / "ev_numpy_model.npz"
FEATURES = ev_sim.FEATURES
NAMES = ["Battery fault pattern", "Motor fault pattern", "Controller fault pattern", "Charging fault pattern"]
SHORT = ["Battery", "Motor", "Controller", "Charging"]
ADVICE = [
    "Arrange inspection by a qualified EV technician. Ask them to review battery-management-system warnings and the approved battery diagnostic report.",
    "Arrange a qualified inspection of motor temperature, cooling, and manufacturer diagnostic warnings.",
    "Ask a qualified EV technician to inspect controller-related diagnostic codes using manufacturer-approved procedures.",
    "Have the charging equipment, connector condition, and charging-system diagnostic messages checked by a qualified technician.",
]
LABELS = {
    "battery_voltage": "Battery voltage (V)", "battery_temperature": "Battery temp (°C)",
    "motor_temperature": "Motor temp (°C)", "current": "Current (A)", "vibration": "Vibration",
    "charging_voltage": "Charging voltage (V)", "charging_current": "Charging current (A)",
    "charger_temperature": "Charger temp (°C)",
}

# Pack profile the model was trained on (written by `python ev_sim.py`); older 48V data = default
try:
    PACK = json.loads((BASE / "ev_profile.json").read_text()).get("pack", "48V")
except Exception:
    PACK = "48V"
if PACK not in ev_sim.PROFILES:
    PACK = "48V"
PRESETS = ev_sim.preset_rows(PACK)

# Severity weights and thresholds are ASSUMPTIONS for this demo (not industry standards)
WEIGHTS = np.array([1.0, 0.8, 0.7, 0.5])  # battery, motor, controller, charging
HIGH, MEDIUM = 70, 30


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))


def predict_proba(values):
    m = np.load(MODEL)
    z = (np.array([values[f] for f in FEATURES], float) - m["mean"]) / m["std"]
    x = np.concatenate([z, z ** 2])
    return sigmoid(m["W"] @ x + m["B"])


def out_of_range(values, margin=0.10):
    """Features outside the training range (plus a 10% margin). Empty list if the model has no range info."""
    m = np.load(MODEL)
    if "lo" not in m.files:
        return []
    lo, hi = m["lo"], m["hi"]
    span = hi - lo
    bad = []
    for i, f in enumerate(FEATURES):
        v = float(values[f])
        if v < lo[i] - margin * span[i] or v > hi[i] + margin * span[i]:
            bad.append((f, v, float(lo[i]), float(hi[i])))
    return bad


def risk_score(probs):
    """0-100:  100 * (1 - product(1 - weight * probability))"""
    return float(100 * (1 - np.prod(1 - WEIGHTS * np.asarray(probs))))


def priority_label(score):
    return "High" if score >= HIGH else ("Medium" if score >= MEDIUM else "Low")


def rank_fleet(df):
    rows = []
    for _, r in df.iterrows():
        vals = {f: float(r[f]) for f in FEATURES}
        probs = predict_proba(vals)
        sc = risk_score(probs)
        found = [SHORT[i] for i, p in enumerate(probs) if p >= 0.5]
        rows.append({
            "vehicle_id": str(r["vehicle_id"]), "risk_score": round(sc, 1), "priority": priority_label(sc),
            "faults_detected": ", ".join(found) if found else "None",
            "note": "Out of training range" if out_of_range(vals) else "",
        })
    out = pd.DataFrame(rows).sort_values("risk_score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


ICON = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

st.set_page_config(page_title="EV Fault Detection Demo", page_icon="🔋", layout="wide")
st.title("🔋 AI and EV Multiple Fault Detection")
st.caption(f"Educational prototype using synthetic sensor data (numpy model, {PACK} pack profile)")
st.warning("Demo only: trained on synthetic data. Not validated for real vehicle diagnosis and must not be used to assess vehicle safety.")

if not MODEL.exists():
    st.error("Model file not found. Run `python ev_sim.py` and then `python train_numpy.py` first.")
    st.stop()

# ---------------- live-monitor state helpers ----------------
if "live" not in st.session_state:
    st.session_state.live = {"i": 0, "faults": np.zeros(4, dtype=int), "hist": []}


def add_reading():
    L = st.session_state.live
    rng = np.random.default_rng(1000 + L["i"])
    on = L["faults"].astype(bool)
    start = rng.random(4) < 0.06   # a healthy part develops a fault
    stop = rng.random(4) < 0.25    # an existing fault clears (e.g. after service)
    L["faults"] = np.where(on, ~stop, start).astype(int)
    row = ev_sim.simulate(1, PACK, seed=2000 + L["i"], faults=L["faults"].reshape(1, 4)).iloc[0]
    vals = {f: float(row[f]) for f in FEATURES}
    probs = predict_proba(vals)
    sc = risk_score(probs)
    L["hist"].append({
        "n": L["i"] + 1, "vals": vals, "probs": probs, "score": sc,
        "truth": [SHORT[i] for i in range(4) if L["faults"][i]],
        "found": [SHORT[i] for i in range(4) if probs[i] >= 0.5],
        "oor": bool(out_of_range(vals)),
    })
    L["hist"] = L["hist"][-12:]
    L["i"] += 1


def live_body():
    L = st.session_state.live
    if st.session_state.get("live_on"):
        add_reading()
    if not L["hist"]:
        st.info("Press **Next reading** (or switch on Auto stream) to start the simulated sensor feed.")
        return
    cur = L["hist"][-1]
    st.markdown(f"**Reading #{cur['n']}**  —  risk score **{cur['score']:.0f}**  {ICON[priority_label(cur['score'])]} {priority_label(cur['score'])}")
    cols = st.columns(4)
    for i, f in enumerate(FEATURES):
        cols[i % 4].metric(LABELS[f], f"{cur['vals'][f]:.1f}")
    for name, p in zip(SHORT, cur["probs"]):
        st.write(f"{name}: {p*100:.0f}%")
        st.progress(float(p))
    rows = []
    for h in reversed(L["hist"]):
        pr = priority_label(h["score"])
        rows.append([h["n"], f"{h['vals']['battery_voltage']:.0f}", f"{h['vals']['battery_temperature']:.0f}",
                     f"{h['vals']['motor_temperature']:.0f}", f"{h['vals']['current']:.0f}",
                     f"{h['score']:.0f}", f"{ICON[pr]} {pr}",
                     ", ".join(h["found"]) or "None", ", ".join(h["truth"]) or "None"])
    st.markdown(md_table(["#", "Batt V", "Batt °C", "Motor °C", "Current A", "Risk", "Priority", "Detected", "Injected (truth)"], rows))
    st.caption("'Injected' = faults the simulator put in; 'Detected' = what the model predicted. Compare them to see how well the model works.")


tab1, tab2, tab3 = st.tabs(["Single sample", "Fleet priority ranking", "Live monitor"])

# ---------------- Tab 1: single sample ----------------
with tab1:
    preset = st.selectbox("Load example", list(PRESETS))
    v = PRESETS[preset]
    st.subheader("Sensor readings (illustrative values)")
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(FEATURES):
        with cols[i // 2]:
            vals[f] = st.number_input(LABELS[f], 0.0, 1000.0, float(v[i]), key=f"{f}_{preset}")

    if st.button("Analyse sample", type="primary"):
        bad = out_of_range(vals)
        if bad:
            names = "; ".join(f"{LABELS[f]} = {x:g} (trained on {lo:g} to {hi:g})" for f, x, lo, hi in bad)
            st.warning(f"Input outside the training range, so the result may be unreliable: {names}")
        probs = predict_proba(vals)
        st.subheader("Model output (fault probability)")
        found = []
        for name, p in zip(NAMES, probs):
            flag = p >= 0.5
            if flag:
                found.append(name)
            st.write(f"**{name}**: {p*100:.1f}%  —  {'⚠️ Pattern detected' if flag else '✅ Not detected'}")
            st.progress(float(p))
        sc = risk_score(probs)
        st.write(f"**Risk score:** {sc:.0f} / 100  —  {ICON[priority_label(sc)]} {priority_label(sc)} priority")
        st.subheader("Maintenance support")
        if found:
            for name in found:
                st.info(f"{name}: {ADVICE[NAMES.index(name)]}")
        else:
            st.info("No fault pattern predicted for this sample. This does not prove a real vehicle is fault-free.")
        st.caption("General inspection suggestions only, not repair instructions or a real diagnosis.")

# ---------------- Tab 2: fleet priority ranking ----------------
with tab2:
    st.subheader("Fleet priority ranking")
    st.write("Which vehicle should be serviced first? Each vehicle gets a risk score (0-100) from its fault probabilities, "
             "weighted by severity (battery 1.0, motor 0.8, controller 0.7, charging 0.5). "
             f"High: score >= {HIGH}, Medium: {MEDIUM} to {HIGH}, Low: below {MEDIUM}.")
    st.caption("Severity weights and thresholds are assumptions for this demo, not industry standards.")
    uploaded = st.file_uploader("Upload fleet CSV (vehicle_id + the 8 sensor columns), or use the sample fleet", type="csv")
    if "fleet_seed" not in st.session_state:
        st.session_state.fleet_seed = 1
    if st.button("Generate new sample fleet"):
        st.session_state.fleet_seed += 1

    fleet = None
    if uploaded is not None:
        try:
            fleet = pd.read_csv(uploaded)
            if "vehicle_id" not in fleet.columns:
                fleet.insert(0, "vehicle_id", [f"EV-{i+1:02d}" for i in range(len(fleet))])
            missing = [c for c in FEATURES if c not in fleet.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                fleet = None
        except Exception as exc:
            st.error(f"Could not read the CSV: {exc}")
    else:
        fleet = ev_sim.simulate(12, PACK, seed=100 + st.session_state.fleet_seed, fault_prob=0.30)[FEATURES]
        fleet.insert(0, "vehicle_id", [f"EV-{i+1:02d}" for i in range(len(fleet))])
        st.caption("Showing a simulated 12-vehicle fleet.")

    if fleet is not None:
        ranked = rank_fleet(fleet)
        m1, m2, m3 = st.columns(3)
        m1.metric("High priority", int((ranked["priority"] == "High").sum()))
        m2.metric("Medium priority", int((ranked["priority"] == "Medium").sum()))
        m3.metric("Low priority", int((ranked["priority"] == "Low").sum()))
        rows = [[r["rank"], r["vehicle_id"], r["risk_score"], f"{ICON[r['priority']]} {r['priority']}",
                 r["faults_detected"], r["note"]] for _, r in ranked.iterrows()]
        st.markdown(md_table(["Rank", "Vehicle", "Risk score", "Priority", "Faults detected", "Note"], rows))
        top = ranked.iloc[0]
        if top["priority"] != "Low":
            st.info(f"Service first: {top['vehicle_id']} (risk {top['risk_score']}, {top['faults_detected']}). "
                    "Have a qualified EV technician inspect it using manufacturer-approved procedures.")
        else:
            st.info("No vehicle is above Low priority in this fleet.")
        st.download_button("Download ranking as CSV", ranked.to_csv(index=False), "fleet_priority_ranking.csv", "text/csv")
        st.caption("Advisory only. Not a real diagnosis or safety decision.")

# ---------------- Tab 3: live monitor ----------------
with tab3:
    st.subheader("Live monitor (simulated sensor stream)")
    st.write("A simulated vehicle sends a new sensor reading every 2 seconds. Faults appear and clear at random, "
             "like a real fleet monitor would show.")
    c1, c2, c3 = st.columns(3)
    c1.toggle("Auto stream (every 2 s)", key="live_on")
    if c2.button("Next reading"):
        add_reading()
    if c3.button("Reset"):
        st.session_state.live = {"i": 0, "faults": np.zeros(4, dtype=int), "hist": []}
    st.fragment(run_every=2 if st.session_state.get("live_on") else None)(live_body)()