"""Unit tests for the PAC-Bayes machinery in pbselect.py.

Each test checks a closed-form quantity used in the report against an independent
computation (Monte Carlo sampling, numerical integration, or a direct definition)."""
import numpy as np
import pytest
from scipy.stats import norm
import pbselect as P


# ---------------------------------------------------------------- kl and its inverse
def test_kl_bern_basic_properties():
    q = np.linspace(0.01, 0.99, 25)
    assert np.allclose(P.kl_bern(q, q), 0, atol=1e-12)          # kl(q||q) = 0
    assert np.all(P.kl_bern(0.2, np.array([0.3, 0.5, 0.9])) > 0)  # positive otherwise
    # matches the textbook definition
    q, p = 0.15, 0.4
    direct = q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))
    assert P.kl_bern(q, p) == pytest.approx(direct)


@pytest.mark.parametrize("q,c", [(0.0, 0.05), (0.1, 0.02), (0.3, 0.2), (0.05, 1.0)])
def test_kl_inv_solves_the_equation(q, c):
    p = float(P.kl_inv(np.array([q]), np.array([c]))[0])
    assert p >= q
    if p < 1 - 1e-6:
        assert P.kl_bern(q, p) == pytest.approx(c, rel=1e-4, abs=1e-6)


def test_kl_inv_is_monotone_in_c():
    cs = np.linspace(0.001, 0.5, 30)
    ps = P.kl_inv(np.full_like(cs, 0.1), cs)
    assert np.all(np.diff(ps) >= -1e-12)


def test_kl_inv_never_below_pinsker():
    """kl(q||p) >= 2 (p-q)^2, so the inverse is at most q + sqrt(c/2)."""
    q, c = np.full(20, 0.2), np.linspace(0.001, 0.3, 20)
    assert np.all(P.kl_inv(q, c) <= q + np.sqrt(c / 2) + 1e-9)


# ---------------------------------------------------------------- Gaussian posterior quantities
def test_gibbs_risk_matches_monte_carlo():
    """Proposition 1: P_{w~N(mu, s^2 I)}[y <w,phi> <= 0] = Phi(-y<mu,phi> / (s ||phi||))."""
    rng = np.random.default_rng(0)
    d, n, sigma = 30, 50, 0.4
    F = rng.standard_normal((n, d)); y = rng.choice([-1.0, 1.0], n); mu = rng.standard_normal(d) * 0.3
    closed = norm.cdf(-y * (F @ mu) / (sigma * np.linalg.norm(F, axis=1))).mean()
    W = mu + sigma * rng.standard_normal((40000, d))
    mc = np.mean((y[None, :] * (W @ F.T)) <= 0)
    assert closed == pytest.approx(mc, abs=0.01)
    # and the helper used in the code agrees with the closed form
    mon = y * (F @ mu) / np.linalg.norm(F, axis=1)
    assert P.gibbs_emp(mon, np.array([sigma]))[0] == pytest.approx(closed)


def test_gaussian_kl_matches_definition():
    """KL(N(mu, s^2 I) || N(m0, s0^2 I)) against the general multivariate formula."""
    rng = np.random.default_rng(1)
    p = 7; mu = rng.standard_normal(p); m0 = rng.standard_normal(p); s, s0 = 0.3, 0.8
    S1, S0 = s ** 2 * np.eye(p), s0 ** 2 * np.eye(p)
    general = 0.5 * (np.trace(np.linalg.solve(S0, S1)) + (m0 - mu) @ np.linalg.solve(S0, m0 - mu)
                     - p + np.log(np.linalg.det(S0) / np.linalg.det(S1)))
    ours = P.kl_gauss(np.sum((mu - m0) ** 2), p, np.array([s]), np.array([s0]))[0, 0]
    assert ours == pytest.approx(general)


def test_gaussian_kl_zero_when_equal():
    assert P.kl_gauss(0.0, 50, np.array([0.5]), np.array([0.5]))[0, 0] == pytest.approx(0, abs=1e-12)


# ---------------------------------------------------------------- derandomisation (Proposition 3)
def test_margin_derandomisation_inequality_holds():
    """err(h_mu) <= E_Q P[y<w,x> <= g] + 2 Phi(-g/s), checked exactly on a finite 'population'."""
    rng = np.random.default_rng(2)
    d, n = 20, 2000
    X = rng.standard_normal((n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.sign(X[:, 0] + 0.3 * rng.standard_normal(n)); mu = rng.standard_normal(d)
    m = y * (X @ mu)
    det_err = np.mean(m <= 0)
    for s in [0.05, 0.2, 1.0]:
        for g in [0.01, 0.1, 0.5]:
            rhs = norm.cdf((g - m) / s).mean() + 2 * norm.cdf(-g / s)
            assert det_err <= rhs + 1e-12


# ---------------------------------------------------------------- end-to-end sanity
def test_ridge_path_matches_direct_solution():
    rng = np.random.default_rng(3)
    F = rng.standard_normal((40, 100)); y = rng.choice([-1.0, 1.0], 40)
    for lam, w in zip(P.LAMS, P.ridge_path(F, y)):
        assert np.allclose(w, P.ridge(F, y, lam), atol=1e-6)


def test_certificate_is_a_probability_and_above_training_gibbs_error():
    rng = np.random.default_rng(4)
    X, y = P.datasets()["Breast cancer"]
    r = P.one_run(X, y, 100, seed=7)
    for key in ["cvpb_bound", "pbs_bound", "ho_bound", "cvpb_det_bound"]:
        assert 0 <= r[key] <= 1
    assert r["cvpb_bound"] >= r["cvpb_emp"]          # a bound can never be below the empirical Gibbs risk
    assert r["vc_bound"] == np.inf                    # 501 > n: VC bound undefined
