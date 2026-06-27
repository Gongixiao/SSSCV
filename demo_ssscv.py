from __future__ import annotations
import numpy as np
from SSSCV import SSSCVConfig, draw_simulation, evaluation, rmse, train


if __name__ == "__main__":
    y_train, X_train, f_train, active = draw_simulation.experiment1(n=160, p=40, noise_sd=0.10, seed=1)
    y_val, X_val, f_val, _ = draw_simulation.experiment1(n=80, p=40, noise_sd=0.10, seed=2)
    y_test, X_test, f_test, _ = draw_simulation.experiment1(n=120, p=40, noise_sd=0.10, seed=3)
    k, k_scores = train.select_k(y_train, X_train, y_val, X_val, k_grid=[8, 16, 24, 32])

    config = SSSCVConfig(
        k=k,
        v0_grid=(1e-4, 5e-4, 1e-3, 5e-3, 1e-2),
        em_steps=4,
        gradient_steps=5,
        minibatch=32,
        learning_rate=0.02,
        seed=2026,
    )
    result = train.model(y_train, X_train, config=config, standardize=True)
    y_pred = evaluation.predict(result, X_test)
    pruned = train.validation_prune(result, X_val, y_val)

    print("True active variables:        ", active.tolist())
    print("Selected k:                   ", k)
    print("Raw PIP-selected variables:   ", result.selected().tolist())
    print("Validation-pruned variables:  ", pruned.tolist())
    print("Selected v0:                  ", result.v0)
    print("Test response RMSE:           ", round(rmse(y_pred, y_test), 4))
    print("Test latent-function RMSE:    ", round(rmse(y_pred, f_test), 4))
    print("Top 10 PIPs:")
    top = np.argsort(-result.pip)[:10]
    for j in top:
        print(f"  variable {j:2d}: PIP={result.pip[j]:.3f}, theta={result.theta[j]:.3f}")
