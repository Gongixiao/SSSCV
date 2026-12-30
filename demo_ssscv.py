"""Small, deterministic variable selection and regression example."""
from pathlib import Path
import sys
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from SSSCV import Standardizer, fit, predict, rmse


def main():
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(300, 20))
    y = x[:, 0] + x[:, 1] + (x[:, 2] - 1) ** 2 - 2 * np.sin(x[:, 3]) + rng.normal(0, 0.1, len(x))
    train, valid, test = slice(0, 160), slice(160, 220), slice(220, None)
    scale = Standardizer(x[train], y[train])
    X, Y = scale.x(x), scale.y(y)
    model = fit(X[train], Y[train], X[valid], Y[valid], k=32, seed=42)
    pred = scale.inv_y(predict(model, X[train], Y[train], X[test], k=64))
    print("True inputs (one-based):     1 2 3 4")
    print("Selected inputs (one-based):", *(model.selected + 1))
    print("Spike scale:", model.v0)
    print("Test RMSE: %.6f" % rmse(pred, y[test]))


if __name__ == "__main__":
    main()
