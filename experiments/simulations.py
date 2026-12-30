"""Synthetic designs and metrics used in Tables 1 through 8."""
from __future__ import annotations
from time import perf_counter as clock
from typing import Any, Optional, Dict
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import SSSCV as gp

Array = np.ndarray


def noise_vector(n: int, scenario: Dict[str, Any], f: Optional[Array] = None) -> Array:
    noise_type = str(scenario["noise_type"]).lower()
    normal_sd = float(scenario.get("normal_sd", 0.1))
    eta = float(scenario.get("eta", 0.05))
    if noise_type == "gaussian":
        return np.random.normal(0.0, normal_sd, n)
    if noise_type == "contaminated":
        z = np.random.binomial(1, eta, size=n)
        eps = np.random.normal(0.0, normal_sd, size=n)
        m = int(np.sum(z == 1))
        if m > 0:
            eps[z == 1] = np.random.normal(0.0, float(scenario.get("outlier_sd", 3.0)), size=m)
        return eps
    if noise_type == "t":
        return np.random.standard_t(df=float(scenario.get("t_df", 3.0)), size=n)
    raise ValueError("Unsupported simulation noise.")


def generate_data(
    experiment: str, n: int, p: int, scenario: Dict[str, Any]
) -> tuple[Array, Array, Array, Array]:
    x = np.random.normal(0.0, 1.0, size=(n, p))
    if experiment == "experiment1":
        f = x[:, 0] + x[:, 1] + (x[:, 2] - 1.0) ** 2 - 2.0 * np.sin(x[:, 3])
        active = np.array([0, 1, 2, 3], dtype=int)
    elif experiment == "experiment2":
        interaction = 0.2 * np.pi * x[:, 0] * x[:, 1]
        f = 3.0 * np.sin(x[:, 0]) + 4.0 * np.cos(x[:, 1]) + np.sin(interaction) + np.cos(interaction)
        active = np.array([0, 1], dtype=int)
    else:
        raise ValueError("experiment must be experiment1 or experiment2")
    y = f + noise_vector(n, scenario, f=f)
    return (y, x, f, active)


def generate(case, n, p, seed):
    ex = "experiment2" if case.startswith("E2") else "experiment1"
    if case.startswith("M"):
        noise = dict(noise_type="contaminated", eta=int(case[1:3]) / 100, outlier_sd=int(case[-1]))
    else:
        noise = dict(noise_type="gaussian" if case.endswith("G") else "t")
    if seed is not None:
        np.random.seed(seed)
    return generate_data(ex, n, p, noise)


# Section 4.4. The order fixes independent streams for the Gaussian controls.
MATCHED = ("E1t", "E2t", "M05s3", "M10s3", "M20s3", "M20s5")
ARD = ("E1G", "E1t", "E2G", "E2t", "M05s3", "M20s5")


def variance(case):
    if case.endswith("t"):
        return 3.0
    eta = int(case[1:3]) / 100
    return (1 - eta) * 0.1**2 + eta * int(case[-1])**2


def design(row, seed, gaussian=False):
    case, n, p = row.case, row.n, row.p
    yt, x, ft, active = generate(case, n, p, seed)
    # Validation follows the training sample in the same random stream.
    yv, xv, fv, _ = generate(case, 100, p, None)
    ytest, xt, f, _ = generate(case, 1000, p, seed + row.test_offset)
    if gaussian:
        rng = np.random.default_rng([7407, MATCHED.index(case), seed])
        sd = np.sqrt(variance(case))
        yt, yv, ytest = [u + rng.normal(0, sd, len(u)) for u in (ft, fv, f)]
    sc = gp.Standardizer(x, yt)
    return dict(
        sc=sc,
        x=sc.x(x),
        y=sc.y(yt),
        xv=sc.x(xv),
        yv=sc.y(yv),
        xt=sc.x(xt),
        yt=ytest,
        ft=f,
        f=ft,
        truth=set(active),
    )


def pilot(row):
    """Recreate the stored training and prediction neighborhood sizes."""
    case, n, p = row.case, row.n, row.p
    shift = {"M05s3": 0, "M10s3": 10000, "M20s3": 20000, "M20s5": 30000}
    offset = shift.get(case, 40000 if case.endswith("t") else 0)
    start = 24680 + (500000 if case.startswith("E2") else 0) + offset + 1000 * n
    grid = np.arange(16, 145 if case.startswith("E2") else 161, 16)
    curves = []
    for seed in range(start, start + 20):
        d = design(row, seed)
        curves.append(gp.pilot_curve(d["x"], d["y"], d["xv"], d["yv"], grid))
    means = np.mean(curves, axis=0)
    j = means.argmin()
    upper = means[j] + np.std(curves, axis=0, ddof=1)[j] / np.sqrt(20)
    return int(grid[means <= upper][0]), int(grid[j])


def metrics(d, mu, fit, idx):
    train = d["sc"].inv_y(fit) - d["f"]
    test = d["sc"].inv_y(mu)
    result = dict(
        FRMSE=np.sqrt(np.mean(train**2)),
        FMAE=np.mean(abs(train)),
        PRMSE=gp.rmse(test, d["yt"]),
        PMAE=np.mean(abs(test - d["yt"])),
        test_f=gp.rmse(test, d["ft"]),
    )
    if idx is not None:
        truth, chosen = d["truth"], set(idx)
        result.update(
            TPR=len(truth & chosen) / len(truth),
            FDP=len(chosen - truth) / max(1, len(chosen)),
            exact=int(chosen == truth),
            size=len(chosen),
            selected=" ".join(str(i + 1) for i in sorted(chosen)),
        )
    return result


def loo_check(z, x, y, idx, k):
    # Hold parameters fixed for the single-pass timing comparison.
    th = z.theta * np.isin(np.arange(x.shape[1]), idx)
    t = clock()
    loc = gp.local_loo_score(y, x, th, z.tau, z.sigma2, k)[0]
    lt = clock() - t
    t = clock()
    n = len(y)
    K = gp.ard_kernel(th, z.tau, x) + (z.sigma2 + 1e-7) * np.eye(n)
    fac = cho_factor(K, lower=True, check_finite=False)
    inv = cho_solve(fac, np.eye(n), check_finite=False)
    d = np.diag(inv)
    alpha = inv @ y
    full = -0.5 * np.mean(np.log(2 * np.pi / d) + alpha**2 / d)
    ft = clock() - t
    assert np.isfinite([loc, full]).all()
    return dict(local_score=loc, full_score=full, local_sec=lt, full_sec=ft)


def ssscv(d, row, seed, neighborhood="SSSCV"):
    x, y = d["x"], d["y"]
    start = clock()
    z = gp.fit(x, y, d["xv"], d["yv"], row.k_train, seed, neighborhood=neighborhood)
    mu = gp.predict(z, x, y, d["xt"], row.k_pred)
    stats = dict(
        total=clock() - start,
        k_train=row.k_train,
        k_pred=row.k_pred,
        v0=z.v0,
        screen_size=len(z.screen),
        screen_exact=int(set(z.screen) == d["truth"]),
        screen_recall=len(set(z.screen) & d["truth"]) / len(d["truth"]),
        extra=int(bool(set(z.selected) - d["truth"])),
        missed=int(bool(d["truth"] - set(z.selected))),
        bic=z.bic,
    )
    if row.study == "efficiency":
        stats.update(loo_check(z, x, y, z.selected, row.k_train))
    fit = gp.predict(z, x, y, x, row.k_pred)
    idx = z.selected
    _, v = gp.predict_local_gp(y, x[:, idx], d["xt"][:, idx], z.theta[idx], z.tau, z.sigma2, row.k_pred)
    variance = v * d["sc"].y_std ** 2
    stats["nll"] = 0.5 * np.mean(
        np.log(2 * np.pi * variance) + (d["sc"].inv_y(mu) - d["yt"]) ** 2 / variance
    )
    if row.study == "main" and row.n == 500 and row.case.endswith("G") and seed == 538001:
        # The path in Figures 1 and 2 uses the first Gaussian replicate.
        t = np.linspace(-2.5, 2.5, 301)
        X = np.zeros((len(t), row.p))
        X[:, : len(d["truth"])] = t[:, None]
        v = 0.2 * np.pi * t * t
        signal = (
            2 * t + (t - 1) ** 2 - 2 * np.sin(t)
            if row.case == "E1G"
            else 3 * np.sin(t) + 4 * np.cos(t) + np.sin(v) + np.cos(v)
        )
        curve = d["sc"].inv_y(gp.predict(z, x, y, d["sc"].x(X), row.k_pred))
        stats["path"] = np.column_stack([t, signal, curve]).tolist()
    return mu, fit, idx, stats


def sensitivity(d, row, seed):
    result = []
    for scale in gp.SCALES:
        z = gp.fit(d["x"], d["y"], d["xv"], d["yv"], row.k_train, seed, [scale])
        predict = lambda x: gp.predict(z, d["x"], d["y"], x, row.k_pred)
        result.append(
            dict(v0=scale, bic=z.bic, **metrics(d, predict(d["xt"]), predict(d["x"]), z.selected))
        )
    return result
