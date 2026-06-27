from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree, KDTree

Array = np.ndarray

def _as_1d(x: Array) -> Array:
    return np.asarray(x, dtype=float).reshape(-1)

def mse(y_hat: Array, y: Array) -> float:
    y_hat = _as_1d(y_hat)
    y = _as_1d(y)
    return float(np.mean((y_hat - y) ** 2))

def rmse(y_hat: Array, y: Array) -> float:
    return float(np.sqrt(mse(y_hat, y)))

def mae(y_hat: Array, y: Array) -> float:
    y_hat = _as_1d(y_hat)
    y = _as_1d(y)
    return float(np.mean(np.abs(y_hat - y)))

def winsorize(y: Array, q: float = 0.02) -> Array:
    y = _as_1d(y)
    if q <= 0:
        return y.copy()
    lo, hi = np.quantile(y, [q, 1.0 - q])
    return np.clip(y, lo, hi)

@dataclass
class Standardizer:
    x_mean: Array
    x_std: Array
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, X: Array, y: Array) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        y = _as_1d(y)
        return cls(
            x_mean=X.mean(axis=0),
            x_std=X.std(axis=0) + 1e-8,
            y_mean=float(y.mean()),
            y_std=float(y.std() + 1e-8),
        )

    def transform_x(self, X: Array) -> Array:
        return (np.asarray(X, dtype=float) - self.x_mean) / self.x_std

    def transform_y(self, y: Array) -> Array:
        return (_as_1d(y) - self.y_mean) / self.y_std

    def inverse_y(self, y_scaled: Array) -> Array:
        return _as_1d(y_scaled) * self.y_std + self.y_mean


class kernel_funcs:

    @staticmethod
    def gaussian_from_distance(distance: Array, tau: float) -> Array:
        return float(tau) * np.exp(-0.5 * np.asarray(distance, dtype=float) ** 2)

    @staticmethod
    def ARD(theta: Array, tau: float, X: Array) -> Array:
        theta = _as_1d(theta).reshape(1, -1)
        X = np.asarray(X, dtype=float)
        return kernel_funcs.gaussian_from_distance(cdist(X * theta, X * theta), tau)

    @staticmethod
    def ARDtest(theta: Array, tau: float, X_train: Array, X_test: Array) -> Array:
        theta = _as_1d(theta).reshape(1, -1)
        X_train = np.asarray(X_train, dtype=float)
        X_test = np.asarray(X_test, dtype=float)
        return kernel_funcs.gaussian_from_distance(cdist(X_train * theta, X_test * theta), tau).T

    @staticmethod
    def build_tree(X_scaled: Array):
        return KDTree(X_scaled) if X_scaled.shape[1] < 100 else BallTree(X_scaled)

    @staticmethod
    def neighbor_index(X: Array, theta: Array, k: int) -> Array:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        k = int(min(max(1, k), n - 1))
        theta = _as_1d(theta).reshape(1, -1)
        tree = kernel_funcs.build_tree(X * theta)
        return tree.query(X * theta, k=k + 1)[1][:, 1:]

    @staticmethod
    def test_neighbor_index(X_train: Array, X_test: Array, theta: Array, k: int) -> Array:
        X_train = np.asarray(X_train, dtype=float)
        X_test = np.asarray(X_test, dtype=float)
        k = int(min(max(1, k), X_train.shape[0]))
        theta = _as_1d(theta).reshape(1, -1)
        tree = kernel_funcs.build_tree(X_train * theta)
        return tree.query(X_test * theta, k=k)[1]


class model_funcs:

    @staticmethod
    def safe_cholesky_factor(K: Array):
        K = np.asarray(K, dtype=float)
        jitter = 1e-8 * max(1.0, float(np.mean(np.diag(K))))
        eye = np.eye(K.shape[0])
        for _ in range(6):
            try:
                return cho_factor(K + jitter * eye, lower=True, check_finite=False)
            except Exception:
                jitter *= 10.0
        return cho_factor(K + jitter * eye, lower=True, check_finite=False)

    @staticmethod
    def safe_cholesky_solve(K: Array, rhs: Array) -> Array:
        return cho_solve(model_funcs.safe_cholesky_factor(K), np.asarray(rhs, dtype=float), check_finite=False)

    @staticmethod
    def log_normal_density(y: float, mean: float, variance: float) -> float:
        variance = max(float(variance), 1e-10)
        resid = float(y) - float(mean)
        return -0.5 * np.log(2.0 * np.pi * variance) - 0.5 * resid * resid / variance

    @staticmethod
    def predict_local_gp(
        y_train: Array,
        X_train: Array,
        X_test: Array,
        theta: Array,
        tau: float,
        sigma2: float,
        k: int,
        ridge: float = 1e-7,
    ) -> tuple[Array, Array]:
        y_train = _as_1d(y_train)
        X_train = np.asarray(X_train, dtype=float)
        X_test = np.asarray(X_test, dtype=float)
        index = kernel_funcs.test_neighbor_index(X_train, X_test, theta, k)
        mean = np.zeros(X_test.shape[0])
        variance = np.zeros(X_test.shape[0])
        for i, nn in enumerate(index):
            X_nn = X_train[nn]
            y_nn = y_train[nn]
            K_nn = kernel_funcs.ARD(theta, tau, X_nn)
            K_obs = K_nn + (float(sigma2) + ridge) * np.eye(len(nn))
            k_star = kernel_funcs.ARDtest(theta, tau, X_nn, X_test[i : i + 1]).reshape(-1)
            alpha = model_funcs.safe_cholesky_solve(K_obs, y_nn)
            beta = model_funcs.safe_cholesky_solve(K_obs, k_star)
            mean[i] = float(k_star @ alpha)
            variance[i] = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
        return mean, variance

    @staticmethod
    def local_loo_score(
        y: Array,
        X: Array,
        theta: Array,
        tau: float,
        sigma2: float,
        k: int,
        index: Optional[Array] = None,
        ridge: float = 1e-7,
    ) -> tuple[float, Array, Array]:
        y = _as_1d(y)
        X = np.asarray(X, dtype=float)
        if index is None:
            index = kernel_funcs.neighbor_index(X, theta, k)
        pred = np.zeros(X.shape[0])
        var = np.zeros(X.shape[0])
        score = 0.0
        for i in range(X.shape[0]):
            nn = index[i]
            X_nn = X[nn]
            y_nn = y[nn]
            K_nn = kernel_funcs.ARD(theta, tau, X_nn)
            K_obs = K_nn + (float(sigma2) + ridge) * np.eye(len(nn))
            k_star = kernel_funcs.ARDtest(theta, tau, X_nn, X[i : i + 1]).reshape(-1)
            alpha = model_funcs.safe_cholesky_solve(K_obs, y_nn)
            beta = model_funcs.safe_cholesky_solve(K_obs, k_star)
            pred[i] = float(k_star @ alpha)
            var[i] = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
            score += model_funcs.log_normal_density(y[i], pred[i], var[i])
        return score / max(1, X.shape[0]), pred, var

    @staticmethod
    def local_loo_gradient(
        y: Array,
        X: Array,
        theta: Array,
        tau: float,
        sigma2: float,
        k: int,
        index: Array,
        samples: Array,
        active: Array,
        prior_weight: Array,
        psi: float,
        ridge: float = 1e-7,
    ) -> tuple[float, Array, float, float]:
        y = _as_1d(y)
        X = np.asarray(X, dtype=float)
        n, p = X.shape
        active_idx = np.flatnonzero(np.asarray(active, dtype=bool))
        grad_theta = np.zeros(p)
        grad_tau = 0.0
        grad_sigma2 = 0.0
        score = 0.0

        for i in np.asarray(samples, dtype=int):
            nn = index[i]
            X_nn = X[nn]
            y_nn = y[nn]
            x_i = X[i]
            K_nn = kernel_funcs.ARD(theta, tau, X_nn)
            K_obs = K_nn + (float(sigma2) + ridge) * np.eye(len(nn))
            k_star = kernel_funcs.ARDtest(theta, tau, X_nn, x_i[None, :]).reshape(-1)
            factor = model_funcs.safe_cholesky_factor(K_obs)
            alpha = cho_solve(factor, y_nn, check_finite=False)
            beta = cho_solve(factor, k_star, check_finite=False)
            mean = float(k_star @ alpha)
            variance = max(float(tau + sigma2 + ridge - k_star @ beta), 1e-10)
            resid = y[i] - mean
            score += model_funcs.log_normal_density(y[i], mean, variance)
            variance_coef = 0.5 * (resid**2 / variance**2 - 1.0 / variance)

            for j in active_idx:
                diff_nn = X_nn[:, j][:, None] - X_nn[:, j][None, :]
                d_K_nn = -K_nn * theta[j] * diff_nn**2
                diff_star = X_nn[:, j] - x_i[j]
                d_k_star = -k_star * theta[j] * diff_star**2
                d_mean = d_k_star @ alpha - beta @ (d_K_nn @ alpha)
                d_variance = -2.0 * d_k_star @ beta + beta @ (d_K_nn @ beta)
                grad_theta[j] += resid / variance * d_mean + variance_coef * d_variance

            d_K_tau = K_nn / max(float(tau), 1e-12)
            d_k_tau = k_star / max(float(tau), 1e-12)
            d_mean_tau = d_k_tau @ alpha - beta @ (d_K_tau @ alpha)
            d_var_tau = 1.0 - 2.0 * d_k_tau @ beta + beta @ (d_K_tau @ beta)
            grad_tau += resid / variance * d_mean_tau + variance_coef * d_var_tau

            d_mean_sig = -beta @ alpha
            d_var_sig = 1.0 + beta @ beta
            grad_sigma2 += resid / variance * d_mean_sig + variance_coef * d_var_sig

        batch_size = max(1, len(samples))
        grad_theta /= batch_size
        grad_tau /= batch_size
        grad_sigma2 /= batch_size
        score /= batch_size
        grad_theta -= _as_1d(prior_weight) / max(float(psi), 1e-12) / max(1, n)
        return float(score), grad_theta, float(grad_tau), float(grad_sigma2)


@dataclass
class SSSCVConfig:
    k: int = 32
    v0_grid: Sequence[float] = field(
        default_factory=lambda: np.logspace(np.log10(1e-4), np.log10(5e-2), 8).tolist()
    )
    pip_threshold: float = 0.5
    slab_scale: float = 1.0
    beta_a: float = 1.0
    beta_b: float = 1.0
    psi_shape: float = 10.0
    expected_model_size: Optional[float] = None
    em_steps: int = 5
    gradient_steps: int = 6
    minibatch: Optional[int] = 32
    learning_rate: float = 0.02
    refresh_neighbors_every: int = 20
    gradient_clip: float = 10.0
    winsor_q: float = 0.02
    candidate_screen: Optional[int] = None
    seed: Optional[int] = None


@dataclass
class SSSCVResult:
    theta: Array
    tau: float
    sigma2: float
    pip: Array
    v0: float
    k: int
    lambda_prior: Array
    psi: float
    losses: list[float]
    bic_scores: Array
    v0_grid: Array
    X_train: Array
    y_train: Array
    scaler: Standardizer

    def selected(self, threshold: float = 0.5) -> Array:
        selected = np.flatnonzero(np.asarray(self.pip, dtype=float) >= float(threshold))
        if selected.size == 0:
            selected = np.array([int(np.argmax(self.pip))], dtype=int)
        return selected[np.argsort(-self.pip[selected])].astype(int)

    @property
    def selected_(self) -> Array:
        return self.selected(0.5)


def _starting_theta(y: Array, X: Array, scale: float = 0.30, winsor_q: float = 0.02) -> Array:
    y_proc = winsorize(y, winsor_q)
    y_proc = y_proc - np.mean(y_proc)
    y_std = np.std(y_proc) + 1e-12
    n, p = X.shape
    score = np.zeros(p)
    for j in range(p):
        col = X[:, j]
        best = 0.0
        for z in (col, col**2, np.sin(col), np.cos(col)):
            z = z - np.mean(z)
            corr = abs(float(z @ y_proc)) / (n * (np.std(z) + 1e-12) * y_std)
            best = max(best, corr)
        score[j] = best
    if float(np.max(score)) <= 0.0:
        return np.ones(p) / np.sqrt(max(1, p))
    return np.maximum(scale * score / (float(np.max(score)) + 1e-12), 1e-5)


def _posterior_inclusion_prob(theta: Array, lambda_prior: Array, psi: float, v0: float, slab_scale: float) -> Array:
    theta = np.maximum(_as_1d(theta), 0.0)
    lambda_prior = np.clip(_as_1d(lambda_prior), 1e-8, 1.0 - 1e-8)
    log_slab = np.log1p(-lambda_prior) - np.log(slab_scale) - theta / max(float(psi) * float(slab_scale), 1e-12)
    log_spike = np.log(lambda_prior) - np.log(v0) - theta / max(float(psi) * float(v0), 1e-12)
    offset = np.maximum(log_slab, log_spike)
    slab = np.exp(log_slab - offset)
    spike = np.exp(log_spike - offset)
    return slab / (slab + spike + 1e-300)


def _fit_single_v0(y: Array, X: Array, config: SSSCVConfig, v0: float, rng: np.random.Generator) -> SSSCVResult:
    y = _as_1d(y)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    expected_model_size = config.expected_model_size if config.expected_model_size is not None else 0.05 * p
    minibatch = int(config.minibatch if config.minibatch is not None else min(max(12, n // 4), n))
    theta = _starting_theta(y, X, winsor_q=config.winsor_q)

    active = np.ones(p, dtype=bool)
    if config.candidate_screen is not None and 0 < int(config.candidate_screen) < p:
        keep = np.argsort(-theta)[: int(config.candidate_screen)]
        active[:] = False
        active[keep] = True
        theta[~active] = 0.0

    tau = float(np.clip(np.var(y), 0.05, 5.0))
    sigma2 = float(np.clip(0.10 * np.var(y), 0.005, 2.0))
    lambda_prior = np.ones(p) * 0.5
    psi = 1.0
    grad_second_theta = np.zeros(p)
    grad_second_tau = 0.0
    grad_second_sigma2 = 0.0
    losses: list[float] = []
    index = kernel_funcs.neighbor_index(X, theta, config.k)

    for _ in range(int(config.em_steps)):
        pip = _posterior_inclusion_prob(theta, lambda_prior, psi, v0, config.slab_scale)
        prior_weight = (1.0 - pip) / float(v0) + pip / float(config.slab_scale)

        loss = np.nan
        for grad_step in range(int(config.gradient_steps)):
            if grad_step % max(1, int(config.refresh_neighbors_every)) == 0:
                index = kernel_funcs.neighbor_index(X, theta, config.k)
            samples = rng.choice(n, size=min(minibatch, n), replace=False)
            loss, g_theta, g_tau, g_sig = model_funcs.local_loo_gradient(
                y, X, theta, tau, sigma2, config.k, index, samples, active, prior_weight, psi
            )
            clip = float(config.gradient_clip)
            if clip > 0:
                g_theta = np.clip(g_theta, -clip, clip)
                g_tau = float(np.clip(g_tau, -clip, clip))
                g_sig = float(np.clip(g_sig, -clip, clip))
            g_theta[~active] = 0.0
            grad_second_theta = 0.9 * grad_second_theta + 0.1 * g_theta**2
            grad_second_tau = 0.9 * grad_second_tau + 0.1 * g_tau**2
            grad_second_sigma2 = 0.9 * grad_second_sigma2 + 0.1 * g_sig**2
            theta += config.learning_rate * g_theta / (np.sqrt(grad_second_theta) + 1e-8)
            tau += config.learning_rate * g_tau / (np.sqrt(grad_second_tau) + 1e-8)
            sigma2 += config.learning_rate * g_sig / (np.sqrt(grad_second_sigma2) + 1e-8)
            theta = np.clip(theta, 0.0, 5.0)
            theta[~active] = 0.0
            tau = float(np.clip(tau, 0.05, 5.0))
            sigma2 = float(np.clip(sigma2, 0.005, 2.0))

        pip = _posterior_inclusion_prob(theta, lambda_prior, psi, v0, config.slab_scale)
        prior_weight = (1.0 - pip) / float(v0) + pip / float(config.slab_scale)
        denom = float(config.beta_a + config.beta_b - 1.0)
        if abs(denom) < 1e-12:
            denom = 1e-12
        lambda_prior = np.clip((float(config.beta_a) - pip) / denom, 1e-6, 1.0 - 1e-6)
        cd_over_2 = float(config.psi_shape) * float(expected_model_size) / 2.0
        psi = (float(np.sum(theta * prior_weight)) + cd_over_2) / (p + float(config.psi_shape) / 2.0 + 1.0)
        psi = float(np.clip(psi, 0.02, 1.0))
        losses.append(float(loss))

    pip = _posterior_inclusion_prob(theta, lambda_prior, psi, v0, config.slab_scale)
    dummy_scaler = Standardizer.fit(X, y)
    return SSSCVResult(
        theta=theta,
        tau=tau,
        sigma2=sigma2,
        pip=pip,
        v0=float(v0),
        k=int(config.k),
        lambda_prior=lambda_prior,
        psi=psi,
        losses=losses,
        bic_scores=np.array([], dtype=float),
        v0_grid=np.array([], dtype=float),
        X_train=X,
        y_train=y,
        scaler=dummy_scaler,
    )


def _choose_v0_by_bic(results: Sequence[SSSCVResult], y: Array, X: Array, config: SSSCVConfig) -> tuple[int, Array]:
    y = _as_1d(y)
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    scores = []
    for result in results:
        keep = result.pip >= float(config.pip_threshold)
        if not np.any(keep):
            keep[int(np.argmax(result.pip))] = True
        theta = result.theta.copy()
        theta[~keep] = 0.0
        index = kernel_funcs.neighbor_index(X, theta, config.k)
        avg_log_score, _, _ = model_funcs.local_loo_score(y, X, theta, result.tau, result.sigma2, config.k, index=index)
        df = int(np.sum(keep))
        scores.append(float(-2.0 * n * avg_log_score + df * np.log(float(n))))
    scores = np.asarray(scores, dtype=float)
    return int(np.argmin(scores)), scores


class train:

    @staticmethod
    def select_k(
        y_train: Array,
        X_train: Array,
        y_val: Array,
        X_val: Array,
        k_grid: Iterable[int],
        winsor_q: float = 0.02,
    ) -> tuple[int, Array]:
        scaler = Standardizer.fit(X_train, y_train)
        Xs = scaler.transform_x(X_train)
        Xvs = scaler.transform_x(X_val)
        ys = winsorize(scaler.transform_y(y_train), winsor_q)
        yvs = winsorize(scaler.transform_y(y_val), winsor_q)
        theta0 = np.ones(Xs.shape[1]) / np.sqrt(max(1, Xs.shape[1]))
        sigma2 = max(0.02, 0.05 * float(np.var(ys)))
        scores = []
        valid_k = []
        for k in k_grid:
            k = int(min(max(1, int(k)), Xs.shape[0] - 1))
            pred, _ = model_funcs.predict_local_gp(ys, Xs, Xvs, theta0, 1.0, sigma2, k)
            valid_k.append(k)
            scores.append(rmse(pred, yvs))
        scores = np.asarray(scores, dtype=float)
        valid_k = np.asarray(valid_k, dtype=int)
        return int(valid_k[int(np.argmin(scores))]), scores

    @staticmethod
    def model(y: Array, X: Array, config: Optional[SSSCVConfig] = None, standardize: bool = True) -> SSSCVResult:
        if config is None:
            config = SSSCVConfig()
        rng = np.random.default_rng(config.seed)
        X_arr = np.asarray(X, dtype=float)
        y_arr = _as_1d(y)
        if standardize:
            scaler = Standardizer.fit(X_arr, y_arr)
            X_fit = scaler.transform_x(X_arr)
            y_fit = scaler.transform_y(y_arr)
        else:
            scaler = Standardizer(
                x_mean=np.zeros(X_arr.shape[1]),
                x_std=np.ones(X_arr.shape[1]),
                y_mean=0.0,
                y_std=1.0,
            )
            X_fit = X_arr
            y_fit = y_arr
        results = [_fit_single_v0(y_fit, X_fit, config, float(v0), rng) for v0 in config.v0_grid]
        best_index, bic_scores = _choose_v0_by_bic(results, y_fit, X_fit, config)
        best = results[best_index]
        best.bic_scores = bic_scores
        best.v0_grid = np.asarray(list(config.v0_grid), dtype=float)
        best.X_train = X_fit
        best.y_train = y_fit
        best.scaler = scaler if standardize else Standardizer.fit(X_fit, y_fit)
        return best

    @staticmethod
    def validation_prune(
        result: SSSCVResult,
        X_val: Array,
        y_val: Array,
        max_candidates: int = 12,
        max_model_size: int = 8,
        one_se_tol: float = 0.02,
        backward_tol: float = 0.02,
        threshold: float = 0.5,
    ) -> Array:
        X_val_s = result.scaler.transform_x(X_val)
        y_val_s = result.scaler.transform_y(y_val)
        candidates = result.selected(threshold)[: int(max_candidates)].tolist()
        if not candidates:
            return np.array([int(np.argmax(result.pip))], dtype=int)
        max_size = min(int(max_model_size), len(candidates))
        path = []
        for size in range(1, max_size + 1):
            selected = np.asarray(candidates[:size], dtype=int)
            theta = np.zeros_like(result.theta)
            theta[selected] = result.theta[selected]
            pred, _ = model_funcs.predict_local_gp(
                result.y_train, result.X_train, X_val_s, theta, result.tau, result.sigma2, result.k
            )
            path.append((mse(pred, y_val_s), selected.tolist()))
        best_loss = min(item[0] for item in path)
        selected_list = None
        current = None
        for val_loss, selected in path:
            if val_loss <= best_loss * (1.0 + float(one_se_tol)):
                selected_list = list(map(int, selected))
                current = float(val_loss)
                break
        keep = np.zeros_like(result.theta, dtype=bool)
        keep[selected_list] = True
        changed = True
        while changed and len(selected_list) > 1:
            changed = False
            trials = []
            for j in list(selected_list):
                trial_keep = keep.copy()
                trial_keep[j] = False
                theta = result.theta * trial_keep
                pred, _ = model_funcs.predict_local_gp(
                    result.y_train, result.X_train, X_val_s, theta, result.tau, result.sigma2, result.k
                )
                trials.append((mse(pred, y_val_s), float(result.pip[j]), int(j)))
            trials.sort(key=lambda item: (item[0], item[1]))
            best_trial, _, best_j = trials[0]
            if best_trial <= current * (1.0 + float(backward_tol)):
                keep[best_j] = False
                selected_list.remove(best_j)
                current = float(best_trial)
                changed = True
        return np.asarray(sorted(selected_list), dtype=int)


class evaluation:

    @staticmethod
    def predict(result: SSSCVResult, X_test: Array, threshold: float = 0.5, return_std: bool = False):
        X_test_s = result.scaler.transform_x(X_test)
        keep = result.pip >= float(threshold)
        if not np.any(keep):
            keep[int(np.argmax(result.pip))] = True
        theta = result.theta.copy()
        theta[~keep] = 0.0
        mean_s, var_s = model_funcs.predict_local_gp(
            result.y_train, result.X_train, X_test_s, theta, result.tau, result.sigma2, result.k
        )
        mean = result.scaler.inverse_y(mean_s)
        if not return_std:
            return mean
        std = np.sqrt(np.maximum(var_s, 0.0)) * result.scaler.y_std
        return mean, std

    @staticmethod
    def tpr_fdr(selected: Iterable[int], truth: Iterable[int]) -> tuple[float, float]:
        selected_set = set(np.asarray(list(selected), dtype=int).tolist())
        truth_set = set(np.asarray(list(truth), dtype=int).tolist())
        true_positive = len(selected_set.intersection(truth_set))
        false_positive = len(selected_set.difference(truth_set))
        return (
            float(true_positive / max(1, len(truth_set))),
            float(false_positive / max(1, len(selected_set))),
        )


class draw_simulation:

    @staticmethod
    def experiment1(n: int = 300, p: int = 100, noise_sd: float = 0.1, seed: Optional[int] = None):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(int(n), int(p)))
        f = X[:, 0] + X[:, 1] + (X[:, 2] - 1.0) ** 2 - 2.0 * np.sin(X[:, 3])
        y = f + rng.normal(0.0, float(noise_sd), size=int(n))
        active = np.array([0, 1, 2, 3], dtype=int)
        return y, X, f, active

    @staticmethod
    def experiment2(n: int = 300, p: int = 100, noise_sd: float = 0.1, seed: Optional[int] = None):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(int(n), int(p)))
        interaction = 0.2 * np.pi * X[:, 0] * X[:, 1]
        f = 3.0 * np.sin(X[:, 0]) + 4.0 * np.cos(X[:, 1]) + np.sin(interaction) + np.cos(interaction)
        y = f + rng.normal(0.0, float(noise_sd), size=int(n))
        active = np.array([0, 1], dtype=int)
        return y, X, f, active
