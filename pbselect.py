"""
PB-Select: validation-free hyperparameter selection and certification
with closed-form PAC-Bayes bounds for random-feature linear classifiers.

Statistical Learning Theory final project -- all experiments.
Requires: numpy, scipy, scikit-learn, matplotlib.   Run: python pbselect.py
"""
import json, time, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.datasets import load_digits, load_breast_cancer, load_wine, make_classification

import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + os.sep
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
BLUE, LBLUE, GREY, RED, GREEN, ORANGE = "#2563eb", "#93c5fd", "#6b7280", "#dc2626", "#16a34a", "#d97706"

DELTA = 0.05
LAMS = np.logspace(-4, 2, 13)                 # ridge grid (posterior means: free choice)
SIG0 = np.logspace(-3, 1, 16)                 # prior-scale grid (union bound over these J values)
SIGS = np.logspace(-4, 0, 40)                 # posterior-scale grid (free choice)
GAMS = np.logspace(-3, -0.3, 16)              # margin grid for derandomisation (union bound over these G values)
N_FEAT = 500

# ------------------------------------------------------------------ PAC-Bayes machinery
def kl_bern(q, p):
    q = np.clip(q, 1e-12, 1 - 1e-12); p = np.clip(p, 1e-12, 1 - 1e-12)
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))

def kl_inv(q, c):
    """largest p >= q with kl(q||p) <= c (bisection; vectorised)."""
    q = np.asarray(q, float); c = np.asarray(c, float)
    lo, hi = q.copy(), np.ones_like(q)
    for _ in range(60):
        mid = (lo + hi) / 2
        bad = kl_bern(q, mid) > c
        hi = np.where(bad, mid, hi); lo = np.where(bad, lo, mid)
    return hi

def gibbs_emp(margins_over_norm, sigma):
    """empirical Gibbs risk of Q = N(mu, sigma^2 I): mean_i Phi(-y_i <mu,phi_i> / (sigma ||phi_i||))."""
    return norm.cdf(-np.outer(1.0 / sigma, margins_over_norm)).mean(1)

def kl_gauss(mu_sq, p, sigma, sigma0):
    """KL(N(mu, s^2 I) || N(0, s0^2 I)), broadcast over sigma (rows) and sigma0 (cols)."""
    s2, s02 = sigma[:, None] ** 2, sigma0[None, :] ** 2
    return 0.5 * (p * s2 / s02 + mu_sq / s02 - p + p * np.log(s02 / s2))

def pb_bound(F, y, mu, n, delta=DELTA, sig0=SIG0, sigs=SIGS):
    """Seeger/Maurer kl bound, minimised over posterior scale sigma and prior scale sigma0 (union over sig0)."""
    p = F.shape[1]
    mon = y * (F @ mu) / np.linalg.norm(F, axis=1)
    emp = gibbs_emp(mon, sigs)                               # (S,)
    KL = kl_gauss(mu @ mu, p, sigs, sig0)                    # (S, J)
    c = (KL + np.log(2 * np.sqrt(n) * len(sig0) / delta)) / n
    B = kl_inv(np.repeat(emp[:, None], len(sig0), 1), c)
    i, j = np.unravel_index(np.argmin(B), B.shape)
    return float(B[i, j]), float(sigs[i]), float(sig0[j]), float(emp[i]), float(KL[i, j])

# ------------------------------------------------------------------ baseline bounds
def rademacher_margin_bound(F, y, w, n, delta=DELTA):
    """min over a gamma grid (union bound) of ramp-loss Rademacher margin bound for ||w|| <= B."""
    B = np.linalg.norm(w); rad = B * np.sqrt((F ** 2).sum()) / n
    marg = y * (F @ w); gammas = np.quantile(np.abs(marg), np.linspace(0.05, 1, 20)) + 1e-12
    vals = [np.mean(np.clip(1 - marg / g, 0, 1)) + 2 * rad / g + 3 * np.sqrt(np.log(2 * len(gammas) / delta) / (2 * n))
            for g in gammas]
    return float(min(vals))

def vc_bound(d, n, delta=DELTA, emp=0.0):
    if d >= n: return np.inf
    return emp + np.sqrt((8 * d * np.log(2 * np.e * n / d) + 8 * np.log(4 / delta)) / n)

# ------------------------------------------------------------------ data and model
def datasets():
    d = load_digits(); bc = load_breast_cancer(); wi = load_wine()
    Xs, ys = make_classification(n_samples=3000, n_features=20, n_informative=5, n_redundant=5,
                                 flip_y=0.10, class_sep=1.0, random_state=0)
    return {"Breast cancer": (bc.data, np.where(bc.target == 1, 1.0, -1.0)),
            "Digits 0-4 vs 5-9": (d.data, np.where(d.target < 5, 1.0, -1.0)),
            "Wine (class 0 vs rest)": (wi.data, np.where(wi.target == 0, 1.0, -1.0)),
            "Synthetic, 10% label noise": (Xs, np.where(ys == 1, 1.0, -1.0))}

def features(Xtr, Xte, rng, N=N_FEAT):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    d = Xtr.shape[1]; W = rng.standard_normal((d, N)) / np.sqrt(d); b = 0.5 * rng.standard_normal(N)
    f = lambda X: np.maximum(X @ W + b, 0) * np.sqrt(2.0 / N)
    return f(Xtr), f(Xte)

def ridge(F, y, lam):
    n = F.shape[0]
    return F.T @ np.linalg.solve(F @ F.T + n * lam * np.eye(n), y)

def ridge_path(F, y, lams=LAMS):
    """all ridge solutions from one eigendecomposition of the n x n kernel."""
    n = F.shape[0]; K = F @ F.T; ev, U = np.linalg.eigh(K); Uy = U.T @ y
    return [F.T @ (U @ (Uy / (ev + n * l))) for l in lams]

err = lambda F, y, w: float(np.mean(np.sign(F @ w) != y))

def gibbs_test(F, y, mu, sigma):
    return float(norm.cdf(-y * (F @ mu) / (sigma * np.linalg.norm(F, axis=1))).mean())

# ------------------------------------------------------------------ certificates
def pb_bound_prior(F, y, mu, mu_prior, J, delta, sig0=SIG0, sigs=SIGS, gams=GAMS, stochastic=True):
    """Certificate for the DETERMINISTIC classifier x -> sign(<mu, phi(x)>), via PAC-Bayes + margin derandomisation.
       Rows of F are normalised to unit norm (the classifier is invariant to this).  For Q = N(mu, s^2 I):
         P_D[y<mu,x> <= 0] <= E_{w~Q} P_D[y<w,x> <= g] + sup_x P_Q[|<w-mu,x>| > g]
                           <= kl^{-1}( ehat_g(Q), (KL(Q||P) + ln(2 sqrt(n) J G / delta)) / n ) + 2 Phi(-g/s),
       with ehat_g(Q) = mean_i Phi((g - y_i<mu,x_i>)/s) in closed form.  Minimised over s (free), and over
       the prior scale s0 and margin g (finite grids, union bound).  stochastic=True gives the plain Gibbs bound."""
    n, p = F.shape
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    m = y * (Fn @ mu)
    KL = kl_gauss(np.sum((mu - mu_prior) ** 2), p, sigs, sig0)            # (S, J0)
    if stochastic:
        emp = norm.cdf(-np.outer(1 / sigs, m)).mean(1)                    # (S,)
        c = (KL + np.log(2 * np.sqrt(n) * J / delta)) / n
        B = kl_inv(np.repeat(emp[:, None], len(sig0), 1), c)
        i, j = np.unravel_index(np.argmin(B), B.shape)
        return float(B[i, j]), float(sigs[i]), float(emp[i]), float(KL[i, j])
    G = len(gams)
    emp = norm.cdf((gams[None, :, None] - m[None, None, :]) / sigs[:, None, None]).mean(2)   # (S, G)
    c = (KL + np.log(2 * np.sqrt(n) * J * G / delta)) / n                                    # (S, J0)
    B = kl_inv(np.broadcast_to(emp[:, :, None], (len(sigs), G, len(sig0))).copy(),
               np.broadcast_to(c[:, None, :], (len(sigs), G, len(sig0))).copy())
    B = B + 2 * norm.cdf(-gams[None, :, None] / sigs[:, None, None])
    i, g, j = np.unravel_index(np.argmin(B), B.shape)
    return float(min(B[i, g, j], 1.0)), float(sigs[i]), float(emp[i, g]), float(KL[i, j])

def certify(F, y, mu, prior_path, b_idx, delta=DELTA, stochastic=True):
    """PB certificate for ANY posterior mean mu (chosen by any rule, even CV on all data):
       min of (a) zero-mean prior, bound on all n points, and (b) data-dependent priors
       (ridge path fitted on S1), bound on S2 = b_idx.  delta split in half between (a) and (b)."""
    Ja = len(SIG0); Jb = len(SIG0) * len(prior_path)
    a = pb_bound_prior(F, y, mu, np.zeros_like(mu), Ja, delta / 2, stochastic=stochastic)
    best_b = min((pb_bound_prior(F[b_idx], y[b_idx], mu, mp, Jb, delta / 2, stochastic=stochastic) for mp in prior_path),
                 key=lambda t: t[0])
    return (a, "zero") if a[0] <= best_b[0] else (best_b, "data-dep")

# ------------------------------------------------------------------ one run
def cv_select(F, y, rng, k=5):
    n = len(y); folds = np.array_split(rng.permutation(n), k); cv = np.zeros(len(LAMS))
    for f in folds:
        m = np.ones(n, bool); m[f] = False
        for j, w in enumerate(ridge_path(F[m], y[m])): cv[j] += np.sum(np.sign(F[f] @ w) != y[f])
    return len(LAMS) - 1 - int(np.argmin(cv[::-1]))            # ties -> stronger regularisation

def one_run(X, y, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); tr, te = idx[:n], idx[n:]
    if len(np.unique(y[tr])) < 2: return None
    Ftr, Fte = features(X[tr], X[te], rng); ytr, yte = y[tr], y[te]
    h = rng.permutation(n); s1, s2 = h[: n // 2], h[n // 2:]
    r = {}
    t = time.perf_counter()
    path = ridge_path(Ftr, ytr)                        # posterior candidates: all n points
    ppath = ridge_path(Ftr[s1], ytr[s1])               # prior candidates: S1 only
    certs = [certify(Ftr, ytr, w, ppath, s2) for w in path]
    r["t_cert_path"] = time.perf_counter() - t
    test_errs = [err(Fte, yte, w) for w in path]
    r["test_errs"] = test_errs; r["bounds"] = [c[0][0] for c in certs]; r["oracle_err"] = float(min(test_errs))
    # ---- PB-Select: choose lambda that minimises the certificate
    k = int(np.argmin(r["bounds"]))
    (B, sig, emp, KL), kind = certs[k]
    r.update(pbs_lam=float(LAMS[k]), pbs_err=test_errs[k], pbs_bound=B, pbs_prior=kind,
             pbs_gibbs=gibbs_test(Fte, yte, path[k], sig))
    # ---- CV-PB (proposed default): choose lambda by 5-fold CV on all n, then certify the SAME model
    t = time.perf_counter()
    j = cv_select(Ftr, ytr, rng)
    r["t_cv"] = time.perf_counter() - t
    (B, sig, emp, KL), kind = certs[j]
    r.update(cvpb_lam=float(LAMS[j]), cvpb_err=test_errs[j], cvpb_bound=B, cvpb_prior=kind, cvpb_emp=emp, cvpb_kl=KL,
             cvpb_gibbs=gibbs_test(Fte, yte, path[j], sig))
    # certificate for the DETERMINISTIC classifier (margin derandomisation), CV-chosen model
    r["cvpb_det_bound"] = certify(Ftr, ytr, path[j], ppath, s2, stochastic=False)[0][0]
    # ---- Hold-out baseline: train on 80%, select on 20%, binomial test-set bound on the 20%
    hh = rng.permutation(n); a, v = hh[: int(0.8 * n)], hh[int(0.8 * n):]
    hp = ridge_path(Ftr[a], ytr[a]); hv = [err(Ftr[v], ytr[v], w) for w in hp]
    j2 = len(LAMS) - 1 - int(np.argmin(hv[::-1]))
    r["ho_err"] = err(Fte, yte, hp[j2])
    r["ho_bound"] = float(kl_inv(np.array([hv[j2]]), np.array([np.log(len(LAMS) / DELTA) / len(v)]))[0])
    # ---- classical certificates for the CV-chosen model
    r["rad_bound"] = rademacher_margin_bound(Ftr, ytr, path[j], n)
    r["vc_bound"] = vc_bound(Ftr.shape[1] + 1, n)
    r["vc_bound_input"] = vc_bound(X.shape[1] + 1, n)
    # ---- ablation: certificate of the CV model with zero prior only / data-dependent prior only
    Ja = len(SIG0); Jb = len(SIG0) * len(ppath)
    r["abl_zero"] = pb_bound_prior(Ftr, ytr, path[j], np.zeros(Ftr.shape[1]), Ja, DELTA)[0]
    r["abl_dd"] = min(pb_bound_prior(Ftr[s2], ytr[s2], path[j], mp, Jb, DELTA)[0] for mp in ppath)
    r["abl_fixed_sigma"] = pb_bound_prior(Ftr, ytr, path[j], np.zeros(Ftr.shape[1]), Ja, DELTA,
                                          sigs=np.array([np.linalg.norm(path[j]) / np.sqrt(Ftr.shape[1])]))[0]
    r["abl_gibbs_x2"] = min(1.0, 2 * B)                     # naive derandomisation: err(det) <= 2 * Gibbs risk
    return r

# ------------------------------------------------------------------ main experiment grid
def main(reps=20, sizes=(50, 100, 200, 400), only=None):
    """Run the experiment grid. `only` = list of dataset-name substrings to keep (default: all)."""
    D = datasets()
    if only:
        D = {k: v for k, v in D.items() if any(o.lower() in k.lower() for o in only)}
        if not D: raise SystemExit(f"no dataset matches {only}; choose from: {', '.join(datasets())}")
    allres = {}
    for name, (X, y) in D.items():
        allres[name] = {}
        for n in sizes:
            if len(y) - n < 70: continue
            runs = [r for s in range(reps) if (r := one_run(X, y, n, 1000 * s + n)) is not None]
            allres[name][n] = runs
            m = lambda k: np.mean([r[k] for r in runs])
            print(f"{name[:14]:14s} n={n:4d} | PBS {m('pbs_err'):.3f}/{m('pbs_bound'):.3f} | CVPB {m('cvpb_err'):.3f}/{m('cvpb_bound'):.3f}"
                  f" | HO {m('ho_err'):.3f}/{m('ho_bound'):.3f} | orc {m('oracle_err'):.3f} | rad {m('rad_bound'):.2f}"
                  f" | abl z {m('abl_zero'):.3f} dd {m('abl_dd'):.3f} fix {m('abl_fixed_sigma'):.3f} det {m('cvpb_det_bound'):.3f} gibbsTest {m('cvpb_gibbs'):.3f}", flush=True)
    return allres

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="CV-PB experiments: select by cross-validation, certify by PAC-Bayes.")
    ap.add_argument("--reps", type=int, default=20, help="repetitions per setting (default 20, as in the report)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400], help="training sizes n")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="subset of datasets by name, e.g. --datasets breast wine (default: all four)")
    ap.add_argument("--out", default="results.json", help="output file inside results/ (default results.json)")
    a = ap.parse_args()
    t0 = time.time(); res = main(reps=a.reps, sizes=a.sizes, only=a.datasets)
    json.dump(res, open(OUT + a.out, "w"), default=float)
    print("total %.1fs" % (time.time() - t0))
