"""Exact numerical parity: closed-form (Sherman-Morrison) REML and BLUP vs dense algebra."""

import numpy as np
import pytest

from yubival.hierarchy import HierFit, Predictor, reml_objective


def _problem(rng, n=40, p=5, G=9):
    X = rng.normal(size=(n, p))
    groups = rng.integers(0, G, n)
    groups[:G] = np.arange(G)
    z = np.linspace(-1, 1, G)[groups]
    V = rng.uniform(5, 50, n)
    y = rng.normal(100, 30, n)
    pen = np.diag(rng.uniform(1e-4, 1e-2, p))
    return X, y, V, groups, z, pen


def _dense_sigma(groups, z, V, theta):
    tu = np.exp(theta[0] + theta[2] * z)
    same = groups[:, None] == groups[None, :]
    return np.where(same, np.sqrt(np.outer(tu, tu)), 0.0) + np.diag(np.exp(theta[1]) + V)


def test_reml_matches_dense(rng):
    X, y, V, groups, z, pen = _problem(rng)
    theta = np.array([np.log(400.0), np.log(60.0), 0.4])
    uniq, gid = np.unique(groups, return_inverse=True)
    zg = np.zeros(uniq.size)
    zg[gid] = z
    fast = reml_objective(theta, X, y, V, gid, uniq.size, zg, pen)
    S = _dense_sigma(groups, z, V, theta)
    Si = np.linalg.inv(S)
    A = X.T @ Si @ X + pen
    beta = np.linalg.solve(A, X.T @ Si @ y)
    r = y - X @ beta
    dense = 0.5 * (np.linalg.slogdet(S)[1] + np.linalg.slogdet(A)[1] + r @ Si @ r + beta @ pen @ beta)
    assert fast == pytest.approx(dense, rel=1e-10)


def test_blup_and_mspe_match_dense(rng):
    X, y, V, groups, z, pen = _problem(rng)
    theta = np.array([np.log(400.0), np.log(60.0), 0.4])
    S = _dense_sigma(groups, z, V, theta)
    Si = np.linalg.inv(S)
    A = X.T @ Si @ X + pen
    beta = np.linalg.solve(A, X.T @ Si @ y)
    hf = HierFit(beta, theta[0], float(np.exp(theta[1])), theta[2], 0.0)
    pred = Predictor(hf, X, y, V, groups, z, pen)
    # targets: every observed bond, a new bond of an observed issuer, a bond of an unseen issuer
    Xn = rng.normal(size=(2, X.shape[1]))
    X_all = np.vstack([X, Xn])
    g_all = np.concatenate([groups, [groups[0], 999]])
    z_all = np.concatenate([z, [z[0], 0.7]])
    obs_index = np.concatenate([np.arange(len(y)), [-1, -1]])
    mean, var = pred.predict(X_all, g_all, obs_index, z_all)
    tu_all = hf.tau_u(z_all)
    tu_obs = hf.tau_u(z)
    for i in range(X_all.shape[0]):
        c = np.where(groups == g_all[i], np.sqrt(tu_all[i] * tu_obs), 0.0)
        if obs_index[i] >= 0:
            c[obs_index[i]] += hf.tau_e
        m_dense = X_all[i] @ beta + c @ Si @ (y - X @ beta)
        h = X_all[i] - X.T @ Si @ c
        v_dense = tu_all[i] + hf.tau_e - c @ Si @ c + h @ np.linalg.solve(A, h)
        assert mean[i] == pytest.approx(m_dense, rel=1e-9, abs=1e-9)
        assert var[i] == pytest.approx(v_dense, rel=1e-8)
