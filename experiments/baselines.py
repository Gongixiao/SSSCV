"""Adapters for the paper's two comparators. Both use the same standardized splits."""
import contextlib
from functools import partial
import io
from time import perf_counter as clock
import numpy as np
from scipy.special import logsumexp
import loo


def mixture(ref, d, results, mass, mean):
    """Score the Gaussian mixture using the same sampled weights as test.model."""
    x, y, xt = d["x"], d["y"], d["xt"]
    weights = []
    means = []
    variances = []
    for z, w in zip(results, mass):
        if w <= 0:
            continue
        mask = z[0] != 0
        cols = x[:, mask]
        mus = []
        vs = []
        for j in range(0, len(xt), 200):
            _, _, m, V = ref.test.posterior_predictive(
                y=y[:, None],
                X=cols,
                Xtest=xt[j : j + 200, mask],
                l=z[0][mask],
                s=z[1],
                sig=z[2],
                post_var=True,
                latents=False,
            )
            mus.append(m.ravel())
            vs.append(np.diag(V))
        weights.append(w)
        means.append(np.concatenate(mus))
        variances.append(np.concatenate(vs))
    W = np.array(weights)[:, None]
    U = np.array(means)
    V = np.array(variances)
    assert np.isclose(W.sum(), 1.0) and (V > 0).all() and np.isfinite(V).all()
    np.testing.assert_allclose((W * U).sum(0), mean.ravel(), atol=1.0e-8, rtol=1.0e-7)
    sc = d["sc"]
    U = U * sc.y_std + sc.y_mean
    V *= sc.y_std**2
    log_pdf = np.log(W) - 0.5 * (np.log(2 * np.pi * V) + (U - d["yt"]) ** 2 / V)
    return -logsumexp(log_pdf, axis=0).mean()


def ssvgp(d, seed):
    from vendor import SSVGP as ref

    x, y = d["x"], d["y"]
    np.random.seed(seed)
    start = clock()
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(over="ignore"):
        l, s, sig, _, _, opt = ref.train.kernel_param_optimise(y.reshape(-1, 1), x)
        results, _ = ref.train.model(
            y,
            x,
            training_args=["l0", "s0", "sig0", "init_grad_step", "optimisation_sums"],
            training_arg_vals=[l, s, sig, 0, opt],
        )
        _, pip, _, w = ref.evaluation.model(y, x, results)
    if not (np.isfinite(pip).all() and (w >= 0).all() and np.isclose(w.sum(), 1)):
        raise ArithmeticError("Invalid SSVGP inclusion probabilities or model weights.")
    idx = np.flatnonzero(pip >= 0.5)
    train = clock() - start
    if "truth" not in d:
        np.random.seed(0)
    state = np.random.get_state()

    def predict(xx):
        np.random.set_state(state)
        return ref.test.model(y, x, xx, partial(ref.test.posterior_predictive), results, w)[1].ravel()

    start = clock()
    mu = predict(d["xt"])
    stats = dict(size=len(idx), total=train + clock() - start)
    np.random.set_state(state)
    mass = np.random.multinomial(1000, w, 1)[0] / 1000.0
    stats["ssvgp"] = dict(pip=pip.ravel().tolist(), weights=w.tolist(), sampled=mass.tolist())
    fit = None
    if "truth" in d:
        fit = predict(x)
        stats["nll"] = mixture(ref, d, results, mass, mu)
    return mu, fit, idx, stats


base_score = loo.score


def blocked_neighbours(x, xt, t, k, exclude):
    z = x / loo.parms(t)[0]
    out = []
    for start in range(0, len(xt), 128):
        D = loo.dist2(xt[start : start + 128] / loo.parms(t)[0], z)
        if exclude:
            j = np.arange(len(D))
            D[j, start + j] = np.inf
        out.append(np.sort(np.argpartition(D, k - 1, axis=1)[:, :k], axis=1))
    return np.ascontiguousarray(np.vstack(out))


def blocked_score(x, y, t, nn, batch):
    k = nn.shape[1]
    local = np.arange(1, k + 1)[None, :]
    zero = np.array([0])
    val = 0.0
    grad = np.zeros_like(t)
    for i in batch:
        ix = np.r_[i, nn[i]]
        ll, g = base_score(x[ix], y[ix], t, local, zero)
        val += ll
        grad += g
    return val / len(batch), grad / len(batch)


def blocked_predict(x, y, xt, t, k):
    nn = blocked_neighbours(x, xt, t, k, False)
    out = np.empty(len(xt))
    var = np.empty_like(out)
    rho, s2, noise, m = loo.parms(t)
    A = np.empty((k, k))
    rhs = np.empty((k, 2), order="F")
    for i, ix in enumerate(nn):
        Z = x[ix] / rho
        K = loo.cov(x[ix], t)[0]
        b = loo.kernel(loo.dist2(xt[i : i + 1] / rho, Z), s2)[0][0]
        rhs[:, 0] = y[ix] - m
        rhs[:, 1] = b
        z = loo.solve(K, np.arange(k), A, rhs)
        out[i] = m + b @ z[:, 0]
        var[i] = K[0, 0] - b @ z[:, 1]
    assert (var > 0).all()
    return out, var


def cv(d, seed):
    x, y = d["x"], d["y"]
    warm = np.arange(20.0).reshape(5, 4)
    start_t = loo.initial(4)
    loo.score(warm, np.arange(5.0), start_t, loo.neighbours(warm, warm, start_t, 4, True), np.arange(5))
    original = loo.score, loo.neighbours, loo.predict
    if len(x) > 2500:
        loo.score, loo.neighbours, loo.predict = blocked_score, blocked_neighbours, blocked_predict
    try:
        start = clock()
        candidates = []
        for k in loo.GRID:
            if k >= len(x):
                continue
            t, _ = loo.train(x, y, k, seed)
            m, v = loo.predict(x, y, d["xv"], t, k)
            score = -0.5 * np.mean(np.log(2 * np.pi * v) + (d["yv"] - m) ** 2 / v)
            if not np.isfinite(score):
                raise ArithmeticError(f"Invalid validation score for k={k}")
            candidates.append((score, k, t))
        _, k, t = max(candidates, key=lambda a: a[0])
        mu, v = loo.predict(x, y, d["xt"], t, k)
        stats = dict(total=clock() - start, k_train=k, k_pred=k)
        stats.update({f"cv_val_{size}": score for score, size, _ in candidates})
        fit = None
        if "truth" in d:
            fit = loo.predict(x, y, x, t, k)[0]
            stats["nll"] = gaussian_nll(d, mu, v)
        else:
            stats["size"] = x.shape[1]
        return mu, fit, None, stats
    finally:
        loo.score, loo.neighbours, loo.predict = original


def gaussian_nll(d, mu, v):
    sc = d["sc"]
    variance = v * sc.y_std**2
    return 0.5 * np.mean(np.log(2 * np.pi * variance) + (sc.inv_y(mu) - d["yt"]) ** 2 / variance)
