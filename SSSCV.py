"""Sparse local Gaussian process fitting and prediction with a spike-and-slab prior."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree, KDTree

Array = np.ndarray
SCALES = (
    0.0001,
    0.00024297810658061288,
    0.0005903836027749967,
    0.0014345028995850922,
    0.003485527984255851,
    0.00846906990048226,
    0.02057798568918039,
    0.049999999999999996,
)


@dataclass
class Model:
    theta: Array
    pip: Array
    tau: float
    sigma2: float
    v0: float
    screen: Array
    bic: float
    selected: Optional[Array] = None


def as_1d(x: Array) -> Array:
    return np.asarray(x, dtype=float).reshape(-1)


def winsorize(y: Array, q: float = 0.02) -> Array:
    y = as_1d(y)
    if q <= 0:
        return y.copy()
    lo, hi = np.quantile(y, [q, 1.0 - q])
    return np.clip(y, lo, hi)


def rmse(pred: Array, truth: Array) -> float:
    pred = as_1d(pred)
    truth = as_1d(truth)
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def gaussian_kernel_from_distance(distance: Array, tau: float) -> Array:
    return float(tau) * np.exp(-0.5 * distance**2)


def ard_kernel(theta: Array, tau: float, x: Array) -> Array:
    theta = as_1d(theta).reshape(1, -1)
    return gaussian_kernel_from_distance(cdist(x * theta, x * theta), tau)


def ard_kernel_cross(theta: Array, tau: float, x_train: Array, x_test: Array) -> Array:
    theta = as_1d(theta).reshape(1, -1)
    return gaussian_kernel_from_distance(cdist(x_train * theta, x_test * theta), tau).T


def safe_cholesky_factor(matrix: Array):
    matrix = np.asarray(matrix, dtype=float)
    jitter = 1e-08 * max(1.0, float(np.mean(np.diag(matrix))))
    eye = np.eye(matrix.shape[0])
    for _ in range(6):
        try:
            return cho_factor(matrix + jitter * eye, lower=True, check_finite=False)
        except Exception:
            jitter *= 10.0
    return cho_factor(matrix + jitter * eye, lower=True, check_finite=False)


def safe_cholesky_solve(matrix: Array, rhs: Array) -> Array:
    rhs = np.asarray(rhs, dtype=float)
    try:
        return cho_solve(safe_cholesky_factor(matrix), rhs, check_finite=False)
    except Exception:
        matrix = np.asarray(matrix, dtype=float)
        jitter = 1e-06 * max(1.0, float(np.mean(np.diag(matrix))))
        return np.linalg.solve(matrix + jitter * np.eye(matrix.shape[0]), rhs)


def log_normal_density(y: float, mean: float, variance: float) -> float:
    variance = max(float(variance), 1e-10)
    resid = float(y) - float(mean)
    return -0.5 * np.log(2.0 * np.pi * variance) - 0.5 * resid * resid / variance


def build_neighbor_tree(x_scaled: Array):
    return KDTree(x_scaled) if x_scaled.shape[1] < 100 else BallTree(x_scaled)


def neighbor_index(x: Array, theta: Array, k: int) -> Array:
    n = x.shape[0]
    k = int(min(max(1, k), n - 1))
    x_scaled = x * as_1d(theta).reshape(1, -1)
    tree = build_neighbor_tree(x_scaled)
    # Exclude the actual row, even if equal distances put another row first.
    ids = tree.query(x_scaled, k=k + 1)[1]
    return np.array([row[row != i][:k] for i, row in enumerate(ids)])


def test_neighbor_index(x_train: Array, x_test: Array, theta: Array, k: int) -> Array:
    k = int(min(max(1, k), x_train.shape[0]))
    theta = as_1d(theta).reshape(1, -1)
    tree = build_neighbor_tree(x_train * theta)
    return tree.query(x_test * theta, k=k)[1]


def starting_theta(y: Array, x: Array, scale: float = 0.3, winsor_q: float = 0.02) -> Array:
    y_proc = winsorize(y, winsor_q)
    y_proc = y_proc - np.mean(y_proc)
    y_std = np.std(y_proc) + 1e-12
    n, p = x.shape
    score = np.zeros(p)
    for j in range(p):
        column = x[:, j]
        best = 0.0
        for transform in (
            column,
            column**2,
            np.sin(column),
            np.cos(column),
            np.sin(2.0 * column),
            np.cos(2.0 * column),
        ):
            z = transform - np.mean(transform)
            corr = abs(float(z @ y_proc)) / (n * (np.std(z) + 1e-12) * y_std)
            best = max(best, corr)
        score[j] = best
    if float(np.max(score)) <= 0.0:
        return np.ones(p) / np.sqrt(p)
    return np.maximum(scale * score / (np.max(score) + 1e-12), 1e-05)


def posterior_inclusion_prob(
    theta: Array, lambda_prior: Array, psi: float, v0: float, v1: float
) -> Array:
    theta = np.maximum(as_1d(theta), 0.0)
    lambda_prior = np.clip(as_1d(lambda_prior), 1e-08, 1.0 - 1e-08)
    log_slab = np.log1p(-lambda_prior) - np.log(v1) - theta / max(psi * v1, 1e-12)
    log_spike = np.log(lambda_prior) - np.log(v0) - theta / max(psi * v0, 1e-12)
    offset = np.maximum(log_slab, log_spike)
    slab = np.exp(log_slab - offset)
    spike = np.exp(log_spike - offset)
    return slab / (slab + spike + 1e-300)


class Standardizer:
    def __init__(self, x: Array, y: Array):
        self.x_mean = np.asarray(x, dtype=float).mean(axis=0)
        self.x_std = np.asarray(x, dtype=float).std(axis=0) + 1e-08
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y) + 1e-08)

    def x(self, x: Array) -> Array:
        return (np.asarray(x, dtype=float) - self.x_mean) / self.x_std

    def y(self, y: Array) -> Array:
        return (as_1d(y) - self.y_mean) / self.y_std

    def f(self, f: Array) -> Array:
        return (as_1d(f) - self.y_mean) / self.y_std

    def inv_y(self, y_scaled: Array) -> Array:
        return as_1d(y_scaled) * self.y_std + self.y_mean


def local_loo_gradient(
    y: Array,
    x: Array,
    theta: Array,
    tau: float,
    sigma2: float,
    k: int,
    index: Array,
    samples: Array,
    prior_weight: Array,
    psi: float,
    ridge: float = 1e-07,
) -> tuple[float, Array, float, float]:
    y = as_1d(y)
    n, p = x.shape
    grad_theta = np.zeros(p)
    grad_tau = 0.0
    grad_sigma2 = 0.0
    score = 0.0
    kernel = ard_kernel(theta, tau, x) if k >= 80 and n <= 500 else None
    for i in samples:
        nn = index[i]
        x_nn = x[nn]
        y_nn = y[nn]
        x_i = x[i]
        k_nn = ard_kernel(theta, tau, x_nn) if kernel is None else kernel[np.ix_(nn, nn)]
        k_obs = k_nn + (sigma2 + ridge) * np.eye(len(nn))
        k_star = (
            ard_kernel_cross(theta, tau, x_nn, x_i[None, :]).reshape(-1)
            if kernel is None
            else kernel[i, nn]
        )
        factor = safe_cholesky_factor(k_obs)
        alpha = cho_solve(factor, y_nn, check_finite=False)
        beta = cho_solve(factor, k_star, check_finite=False)
        mean = float(k_star @ alpha)
        variance = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
        resid = y[i] - mean
        score += log_normal_density(y[i], mean, variance)
        variance_coef = 0.5 * (resid**2 / variance**2 - 1.0 / variance)
        # Expand pairwise squared distances once for all columns.
        # H(z)_j = beta.T @ (K * squared_dist_j) @ z
        x2 = x_nn * x_nn
        bx = beta[:, None] * x_nn
        diff = (x_nn - x_i) ** 2
        shared = k_nn @ beta
        cross = x_nn * (k_nn @ bx)

        def H(z):
            return (beta * (k_nn @ z) + z * shared) @ x2 - 2 * (z @ cross)

        d_mean = -theta * ((k_star * alpha) @ diff - H(alpha))
        d_variance = theta * (2 * ((k_star * beta) @ diff) - H(beta))
        inc = resid / variance * d_mean + variance_coef * d_variance
        grad_theta += inc
        d_k_tau = k_nn / max(tau, 1e-12)
        d_k_star_tau = k_star / max(tau, 1e-12)
        d_mean_tau = d_k_star_tau @ alpha - beta @ (d_k_tau @ alpha)
        d_var_tau = 1.0 - 2.0 * d_k_star_tau @ beta + beta @ (d_k_tau @ beta)
        grad_tau += resid / variance * d_mean_tau + variance_coef * d_var_tau
        d_mean_sig = -beta @ alpha
        d_var_sig = 1.0 + beta @ beta
        grad_sigma2 += resid / variance * d_mean_sig + variance_coef * d_var_sig
    batch_size = max(1, len(samples))
    grad_theta /= batch_size
    grad_tau /= batch_size
    grad_sigma2 /= batch_size
    score /= batch_size
    grad_theta -= as_1d(prior_weight) / max(psi, 1e-12) / max(1, n)
    return (score, grad_theta, float(grad_tau), float(grad_sigma2))


def predict_local_gp(
    y: Array,
    x_train: Array,
    x_test: Array,
    theta: Array,
    tau: float,
    sigma2: float,
    k: int,
    ridge: float = 1e-07,
) -> tuple[Array, Array]:
    y = as_1d(y)
    K = ard_kernel(theta, tau, x_train)
    C = ard_kernel_cross(theta, tau, x_train, x_test)
    index = test_neighbor_index(x_train, x_test, theta, k)
    mean = np.zeros(x_test.shape[0])
    variance = np.zeros(x_test.shape[0])
    for i, nn in enumerate(index):
        y_nn = y[nn]
        k_nn = K[np.ix_(nn, nn)]
        k_obs = k_nn + (sigma2 + ridge) * np.eye(len(nn))
        k_star = C[i, nn]
        alpha = safe_cholesky_solve(k_obs, y_nn)
        beta = safe_cholesky_solve(k_obs, k_star)
        mean[i] = k_star @ alpha
        variance[i] = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
    return (mean, variance)


def local_loo_score(
    y: Array,
    x: Array,
    theta: Array,
    tau: float,
    sigma2: float,
    k: int,
    index: Optional[Array] = None,
    ridge: float = 1e-07,
) -> tuple[float, Array, Array]:
    y = as_1d(y)
    K = ard_kernel(theta, tau, x)
    n = x.shape[0]
    if index is None:
        index = neighbor_index(x, theta, k)
    pred = np.zeros(n)
    variance = np.zeros(n)
    score = 0.0
    for i in range(n):
        nn = index[i]
        y_nn = y[nn]
        k_nn = K[np.ix_(nn, nn)]
        k_obs = k_nn + (sigma2 + ridge) * np.eye(len(nn))
        k_star = K[i, nn]
        alpha = safe_cholesky_solve(k_obs, y_nn)
        beta = safe_cholesky_solve(k_obs, k_star)
        pred[i] = k_star @ alpha
        variance[i] = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
        score += log_normal_density(y[i], pred[i], variance[i])
    return (score / n, pred, variance)


def point(z, y, x, xt, idx, b):
    use = np.sort(idx)
    x = x[:, use]
    xt = xt[:, use]
    th = z.theta[use]
    noise = z.sigma2 + 1e-7
    nn = test_neighbor_index(x, xt, th, b)
    out = np.zeros(len(xt))
    eye = noise * np.eye(b)
    for i, ix in enumerate(nn):
        mat = x[ix]
        L = ard_kernel(th, z.tau, mat) + eye
        cross = ard_kernel_cross(th, z.tau, mat, xt[i : i + 1]).ravel()
        out[i] = cross @ safe_cholesky_solve(L, y[ix])
    return out


class BatchNeighbors:
    """Query only the sampled indices when the training set is large."""

    def __init__(self, x, theta, k):
        self.u = x * theta.reshape(1, -1)
        self.tree = build_neighbor_tree(self.u)
        self.k = k

    def __getitem__(self, i):
        ids = self.tree.query(self.u[i : i + 1], k=self.k + 1)[1][0]
        return ids[ids != i][: self.k]


def fit_scale(x, y, k, v0, seed, neighborhood="SSSCV"):
    """Fit a single scale on standardized training data. No validation data enter BIC."""
    n, p = x.shape
    rng = np.random.RandomState(seed)
    theta = starting_theta(y, x)
    tau = float(np.clip(y.var(), 0.05, 5.0))
    noise = float(np.clip(0.1 * y.var(), 0.005, 2.0))
    lam = np.full(p, 0.5)
    psi = 1.0
    # Section 4.4 varies only the neighbors in the training gradient.
    if neighborhood not in ("SSSCV", "Frozen", "Euclid"):
        raise ValueError("Unknown training neighborhood rule.")
    search = BatchNeighbors if n > 2500 else neighbor_index
    neighbors = None
    if neighborhood != "SSSCV":
        neighbors = search(x, theta if neighborhood == "Frozen" else np.ones(p), k)
    moment = np.zeros(p + 2)
    for _ in range(5):
        pip = posterior_inclusion_prob(theta, lam, psi, v0, 1.0)
        weights = (1 - pip) / v0 + pip
        if neighborhood == "SSSCV":
            neighbors = search(x, theta, k)
        for _ in range(6):
            batch = rng.choice(n, min(32, n), replace=False)
            _, dt, da, ds = local_loo_gradient(
                y, x, theta, tau, noise, k, neighbors, batch, weights, psi
            )
            g = np.clip(np.r_[dt, da, ds], -10.0, 10.0)
            moment = 0.9 * moment + 0.1 * g**2
            step = 0.01 * g / (np.sqrt(moment) + 1.0e-8)
            theta = np.clip(theta + step[:p], 0.0, 5.0)
            tau = float(np.clip(tau + step[p], 0.05, 5.0))
            noise = float(np.clip(noise + step[p + 1], 0.005, 2.0))
        pip = posterior_inclusion_prob(theta, lam, psi, v0, 1.0)
        weights = (1 - pip) / v0 + pip
        lam = (1.1 - pip) / (1.1 + 1.1 - 1.0)
        psi = float(np.clip((np.sum(theta * weights) + 10 * (0.05 * p) / 2) / (p + 6.0), 0.02, 1.0))

    pip = posterior_inclusion_prob(theta, lam, psi, v0, 1.0)
    indices = np.flatnonzero(pip >= 0.5)
    if not len(indices):
        indices = np.array([pip.argmax()])
    # Use log odds to resolve floating-point ties in PIP.
    odds = np.log1p(-lam) - theta / psi - (np.log(lam) - np.log(v0) - theta / (psi * v0))
    rank = np.array(sorted(indices[np.argsort(-pip[indices])], key=lambda j: (-pip[j], -odds[j])))
    masked = np.zeros_like(theta)
    masked[rank] = theta[rank]
    avg = local_loo_score(y, x, masked, tau, noise, k)[0]
    return Model(theta, pip, tau, noise, v0, rank, -2 * n * avg + len(rank) * np.log(n))


def prune(model, x, y, xv, yv, k):
    """Choose the smallest eligible prefix, then check deletions one at a time."""

    def loss(cols):
        weights = np.zeros_like(model.theta)
        weights[cols] = model.theta[cols]
        mu, _ = predict_local_gp(y, x, xv, weights, model.tau, model.sigma2, k)
        return rmse(mu, yv)

    rank = model.screen[:12].tolist()
    losses = [loss(rank[:j]) for j in range(1, len(rank) + 1)]
    threshold = 1.02 * min(losses)
    j = next(j for j, value in enumerate(losses) if value <= threshold)
    cols, current = rank[: j + 1], losses[j]
    while len(cols) > 1:
        trials = [(loss([i for i in cols if i != j]), model.pip[j], j) for j in cols]
        value, _, remove = min(trials, key=lambda t: t[:2])
        if value > 1.02 * current:
            break
        cols.remove(remove)
        current = value
    return np.array(sorted(cols), dtype=int)


def fit(x, y, xv, yv, k, seed=0, scales=SCALES, *, neighborhood="SSSCV"):
    """Fit on standardized arrays. Supply a separate validation set for pruning."""
    x, xv = np.asarray(x, float), np.asarray(xv, float)
    y, yv = as_1d(y), as_1d(yv)
    if x.ndim != 2 or xv.ndim != 2 or x.shape[1] != xv.shape[1] or x.shape[1] == 0:
        raise ValueError("Training and validation inputs must have the same positive width.")
    if len(x) != len(y) or len(xv) != len(yv) or not len(yv) or not 1 <= k < len(y):
        raise ValueError("Check the numbers of observations and the neighborhood size.")
    if not all(np.isfinite(a).all() for a in (x, y, xv, yv)):
        raise ValueError("Supply finite observations after preprocessing.")
    candidates = [fit_scale(x, y, k, v, seed, neighborhood) for v in scales]
    best = min(candidates, key=lambda z: z.bic)
    best.selected = prune(best, x, y, xv, yv, k)
    return best


def predict(model, x, y, xt, k):
    """Point predictions on the standardized scale. Column indices are zero-based."""
    if model.selected is None or not 1 <= k <= len(y):
        raise ValueError("Specify a fitted support and a valid prediction neighborhood size.")
    return point(model, as_1d(y), np.asarray(x, float), np.asarray(xt, float), model.selected, k)


def pilot_curve(x, y, xv, yv, grid):
    """Validation RMSE with equal initial weights on standardized inputs."""
    theta = np.ones(x.shape[1]) / np.sqrt(x.shape[1])
    sigma2 = max(0.02, 0.05 * float(np.var(y)))
    if len(x) > 2500:
        initial = Model(theta, None, 1.0, sigma2, None, None, None, np.arange(x.shape[1]))
        return [rmse(predict(initial, x, y, xv, k), yv) for k in grid]
    return [rmse(predict_local_gp(y, x, xv, theta, 1.0, sigma2, k)[0], yv) for k in grid]
