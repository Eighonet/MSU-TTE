from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    e = y_pred - y_true
    ae = np.abs(e)
    return {
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mape": float(np.mean(ae / np.maximum(y_true, 1e-9))),
        "sr_10pct": float(np.mean(ae / np.maximum(y_true, 1e-9) <= 0.10) * 100.0),
        "n": int(len(y_true)),
    }
