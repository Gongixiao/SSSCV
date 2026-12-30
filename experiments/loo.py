# -*- coding: utf-8 -*-
"""Gaussian regression, Jankowiak & Pleiss (arXiv 2105.11535v2) Eq. 9, Algorithm 1, A.10.
Exact CPU neighbour lookup. T, initialization, parametrization, nugget and seeds are local choices.
"""
import numpy as np
from scipy.linalg.lapack import dposv
from numba import njit
import time

STEPS = 400
BATCH = 128
REFRESH = 50
GRID = (32, 64, 128, 256)
JITTER = 1.0e-8
clock = time.perf_counter


@njit(cache=True)
def gather(K, ix, A):
    for i in range(len(ix)):
        for j in range(i + 1):
            A[i, j] = K[ix[i], ix[j]]


@njit(cache=True)
def scatter(G, i, ix, a, b, dm, dv):
    G[i, i] += dv
    for r in range(len(ix)):
        u = ix[r]
        G[i, u] += dm * a[r] - 2 * dv * b[r]
        G[u, u] += dv * b[r] * b[r] - dm * a[r] * b[r]
        left = 2 * dv * b[r] - dm * a[r]
        right = -dm * b[r]
        for s in range(r):
            G[u, ix[s]] += left * b[s] + right * a[s]


def parms(t):
    # log ARD length scales, log kernel/noise standard deviation, constant mean
    return np.exp(t[:-3]), np.exp(2 * t[-3]), np.exp(2 * t[-2]), t[-1]


def dist2(Z, W):
    a = (Z * Z).sum(1)[:, None] + (W * W).sum(1)[None, :] - 2 * (Z @ W.T)
    np.maximum(a, 0, out=a)
    return a


def neighbours(x, xt, t, k, exclude):
    rho = parms(t)[0]
    D = dist2(xt / rho, x / rho)
    if exclude:
        np.fill_diagonal(D, np.inf)
    ix = np.argpartition(D, k - 1, axis=1)[:, :k]
    return np.ascontiguousarray(np.sort(ix, axis=1))


def kernel(z2, s2):
    r = np.sqrt(5 * z2)
    e = s2 * np.exp(-r)
    return e * (1 + r + r * r / 3), e * (1 + r) * (5 / 3)


def cov(x, t):
    rho, s2, noise, m = parms(t)
    Z = x / rho
    D = dist2(Z, Z)
    np.fill_diagonal(D, 0.0)
    K, J = kernel(D, s2)
    K.flat[:: len(x) + 1] += noise + JITTER
    return K, J, Z, noise, m


def solve(K, ix, A, rhs):
    gather(K, ix, A)
    # Fortran upper triangle of A.T is filled. One solve for both RHS.
    _, res, info = dposv(A.T, rhs, lower=0, overwrite_a=1, overwrite_b=1)
    if info:
        raise ArithmeticError(("Cholesky failure", info))
    return res


def score(x, y, t, nn, batch):
    K, J, Z, noise, m = cov(x, t)
    G = np.zeros_like(K)
    ll = 0.0
    gm = 0.0
    k = nn.shape[1]
    A = np.empty((k, k))
    rhs = np.empty((k, 2), order="F")
    for i in batch:
        ix = nn[i]
        cross = K[i, ix]
        rhs[:, 0] = y[ix] - m
        rhs[:, 1] = cross
        res = solve(K, ix, A, rhs)
        a, b = res[:, 0], res[:, 1]
        err = y[i] - m - cross @ a
        var = K[i, i] - cross @ b
        if var <= 0:
            raise ArithmeticError("nonpositive variance")
        ll -= 0.5 * (np.log(2 * np.pi * var) + err**2 / var)
        dm = err / var
        dv = 0.5 * (dm * dm - 1 / var)
        gm += dm * (1 - b.sum())
        scatter(G, i, ix, a, b, dm, dv)
    # G contains the total adjoints of the covariance, including both
    # symmetric entries. Pull back through pairwise ARD distances.
    diagonal = np.trace(G)
    gs = 2 * ((G * K).sum() - diagonal * (noise + JITTER))
    gn = 2 * noise * diagonal
    W = G * J
    L = (W.sum(0) + W.sum(1))[:, None] * Z - 2 * (W @ Z)
    gr = (Z * L).sum(0)
    return ll / len(batch), np.r_[gr, gs, gn, gm] / len(batch)


def initial(p):
    return np.r_[np.full(p, np.log(np.sqrt(p))), 0.0, np.log(0.3), 0.0]


def train(x, y, k, seed):
    n, p = x.shape
    rng = np.random.RandomState(seed)
    t = initial(p)
    u = np.zeros_like(t)
    v = u.copy()
    trace = []
    for i in range(STEPS):
        if i % REFRESH == 0:
            nn = neighbours(x, x, t, k, True)
            assert not (nn == np.arange(n)[:, None]).any()
        batch = rng.choice(n, min(n, BATCH), replace=False)
        val, g = score(x, y, t, nn, batch)
        if not np.isfinite(g).all():
            raise ArithmeticError("nonfinite gradient")
        u = 0.9 * u + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        lr = 0.03 / 5 ** (i * 4 // STEPS)
        t += lr * (u / (1 - 0.9 ** (i + 1))) / (np.sqrt(v / (1 - 0.999 ** (i + 1))) + 1.0e-8)
        if i % REFRESH == 0 or i == STEPS - 1:
            trace.append([i + 1, val, lr])
    return t, trace


def predict(x, y, xt, t, k):
    nn = neighbours(x, xt, t, k, False)
    K, J, Z, noise, m = cov(x, t)
    cross = kernel(dist2(xt / parms(t)[0], Z), parms(t)[1])[0]
    A = np.empty((k, k))
    rhs = np.empty((k, 2), order="F")
    mu = np.empty(len(xt))
    var = mu.copy()
    for i, ix in enumerate(nn):
        b = cross[i, ix]
        rhs[:, 0] = y[ix] - m
        rhs[:, 1] = b
        z = solve(K, ix, A, rhs)
        mu[i] = m + b @ z[:, 0]
        var[i] = K[0, 0] - b @ z[:, 1]
    assert (var > 0).all()
    return mu, var
