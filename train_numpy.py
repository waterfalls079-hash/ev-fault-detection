"""Numpy-only multi-label trainer (no scikit-learn needed).
Run `python ev_sim.py` first to create ev_sensor_data_large.csv (or use your own CSV).
Reads ev_sensor_data_large.csv, trains 4 logistic-regression classifiers
on standardized features + squared terms, prints test metrics, saves ev_numpy_model.npz"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "ev_sensor_data_large.csv"
OUT = BASE / "ev_numpy_model.npz"
FEATURES = ["battery_voltage", "battery_temperature", "motor_temperature", "current",
            "vibration", "charging_voltage", "charging_current", "charger_temperature"]
TARGETS = ["battery_fault", "motor_fault", "controller_fault", "charging_fault"]

def expand(Z):
    return np.hstack([Z, Z ** 2])          # squared terms catch "too high OR too low"

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))

def fit_logreg(X, y, lr=0.1, epochs=3000, l2=1e-3):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
        b -= lr * np.mean(p - y)
    return w, b

def metrics(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return (tp + tn) / len(y), prec, rec, f1, [[tn, fp], [fn, tp]]

def main():
    if not DATA.exists():
        raise FileNotFoundError("Put ev_sensor_data_large.csv in this folder first.")
    df = pd.read_csv(DATA)
    X = df[FEATURES].to_numpy(float); Y = df[TARGETS].to_numpy(float)
    idx = np.random.default_rng(42).permutation(len(df))
    cut = int(0.8 * len(df)); tr, te = idx[:cut], idx[cut:]
    mean, std = X[tr].mean(0), X[tr].std(0) + 1e-9
    Xtr = expand((X[tr] - mean) / std); Xte = expand((X[te] - mean) / std)

    W, B = [], []
    print(f"Train rows: {len(tr)}, Test rows: {len(te)}\n")
    pred_all = np.zeros((len(te), 4))
    for i, t in enumerate(TARGETS):
        w, b = fit_logreg(Xtr, Y[tr, i]); W.append(w); B.append(b)
        pred = (sigmoid(Xte @ w + b) >= 0.5).astype(int); pred_all[:, i] = pred
        acc, p, r, f1, cm = metrics(Y[te, i], pred)
        print(f"{t:17s} acc={acc:.3f} precision={p:.3f} recall={r:.3f} F1={f1:.3f}  confusion={cm}")
    print(f"\nExact-match accuracy (all 4 labels): {(pred_all == Y[te]).all(axis=1).mean():.3f}")
    np.savez(OUT, W=np.array(W), B=np.array(B), mean=mean, std=std,
             lo=X[tr].min(0), hi=X[tr].max(0))   # training range, used for out-of-range warnings
    print(f"\nModel saved: {OUT.name}")
    print("Note: trained on SYNTHETIC data only.")

if __name__ == "__main__":
    main()