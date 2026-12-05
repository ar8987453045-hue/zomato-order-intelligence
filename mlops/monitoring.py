import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd


def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (<0.10 stable, 0.10-0.25 moderate shift, >0.25 drift)."""
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    ref_pct = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), 1e-4, None)
    cur_pct = np.clip(np.histogram(cur, bins=edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_model.joblib")

    cols = ["distance_km", "prep_time_min", "rider_load", "order_value_inr"]
    print("Feature Drift Check (PSI: train vs test):")
    for c in cols:
        psi = compute_psi(train[c].to_numpy(dtype=float), test[c].to_numpy(dtype=float))
        status = "OK" if psi < 0.10 else ("WARN" if psi < 0.25 else "DRIFT")
        print(f"  {c:18s} PSI={psi:.4f} [{status}]")

    pred_train = eta_pipe.predict(train)
    pred_test = eta_pipe.predict(test)
    pred_psi = compute_psi(pred_train, pred_test)
    print(f"\nPrediction Drift (ETA): PSI={pred_psi:.4f} "
          f"| mean_train={pred_train.mean():.2f} min | mean_test={pred_test.mean():.2f} min")


if __name__ == "__main__":
    main()