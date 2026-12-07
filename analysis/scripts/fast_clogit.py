"""Fast exact conditional logit (same likelihood as statsmodels ConditionalLogit), for bootstraps.

Per problem g with k_g correct out of n_g: L_g = exp(sum_{y=1} x_i b) / e_k(exp(x b)), where e_k is the
elementary symmetric polynomial of degree k. e_k is computed with the recursion
e_j <- e_j + w_i e_{j-1} over items, vectorised across problems (padded to the max group size),
with an exact gradient carried alongside. Tricks:
  - X is centred within each problem (the likelihood is invariant to group-constant shifts);
  - groups with k > n/2 are flipped (y -> 1-y, x -> -x), which leaves L_g unchanged and caps k at n/2;
  - e and its gradient are rescaled after every item (log scale accumulated) to avoid overflow.
"""
import numpy as np
from scipy.optimize import minimize


class Packed:
    def __init__(self, X, y, groups):
        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        codes, uniq = np.unique(groups, return_inverse=True)[1], None
        order = np.argsort(codes, kind="stable")
        codes, X, y = codes[order], X[order], y[order]
        G = codes.max() + 1
        sizes = np.bincount(codes, minlength=G)
        N, p = sizes.max(), X.shape[1]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        pos = np.arange(len(codes)) - starts[codes]
        Xp = np.zeros((G, N, p))
        Yp = np.zeros((G, N))
        Xp[codes, pos] = X
        Yp[codes, pos] = y
        mask = np.zeros((G, N), bool)
        mask[codes, pos] = True
        # centre within group
        xbar = Xp.sum(1) / sizes[:, None]
        Xp = np.where(mask[..., None], Xp - xbar[:, None, :], 0.0)
        k = Yp.sum(1).astype(int)
        flip = k > sizes / 2
        Xp[flip] *= -1
        Yp[flip] = np.where(mask[flip], 1 - Yp[flip], 0)
        k = Yp.sum(1).astype(int)
        self.Xp, self.mask, self.k, self.sizes = Xp, mask, k, sizes
        self.spos = (Xp * Yp[..., None]).sum(1)  # (G, p)

    def take(self, idx):
        """Problem-bootstrap resample: a new Packed-like view with groups idx."""
        q = object.__new__(Packed)
        q.Xp, q.mask, q.k, q.sizes, q.spos = self.Xp[idx], self.mask[idx], self.k[idx], self.sizes[idx], self.spos[idx]
        return q


def negll_grad(beta, P):
    G, N, p = P.Xp.shape
    K = P.k.max()
    eta = P.Xp @ beta
    w = np.where(P.mask, np.exp(eta), 0.0)
    e = np.zeros((G, K + 1))
    e[:, 0] = 1.0
    de = np.zeros((G, K + 1, p))
    logscale = np.zeros(G)
    for i in range(N):
        wi = w[:, i][:, None]
        xi = P.Xp[:, i, :][:, None, :]
        de_new = de[:, 1:, :] + wi[..., None] * (de[:, :-1, :] + xi * e[:, :-1, None])
        e_new = e[:, 1:] + wi * e[:, :-1]
        e[:, 1:], de[:, 1:, :] = e_new, de_new
        s = e.max(1)
        e /= s[:, None]
        de /= s[:, None, None]
        logscale += np.log(s)
    gi = np.arange(G)
    ek = e[gi, P.k]
    ll = (P.spos @ beta).sum() - (np.log(ek) + logscale).sum()
    grad = P.spos.sum(0) - (de[gi, P.k] / ek[:, None]).sum(0)
    return -ll, -grad


class _Res:
    def __init__(self, x, jac, nit, success):
        self.x, self.jac, self.nit, self.success = x, jac, nit, success


def _guarded(beta, P):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f, g = negll_grad(beta, P)
    if not np.isfinite(f) or not np.all(np.isfinite(g)):
        return 1e300, np.zeros_like(beta)
    return f, g


def fit(P, beta0, tol=1e-7, maxiter=50):
    """BFGS (fast) with an overflow guard; if it does not reach |grad| < 1e-4, polish with damped
    Newton (the log-likelihood is concave, so Newton with step halving always converges)."""
    r = minimize(_guarded, beta0, args=(P,), jac=True, method="BFGS", options={"gtol": tol, "maxiter": 200})
    if np.all(np.isfinite(r.jac)) and np.max(np.abs(r.jac)) < 1e-4:
        return r.x, _Res(r.x, r.jac, r.nit, True)
    return newton(P, r.x if np.all(np.isfinite(r.x)) else beta0, tol, maxiter)


def newton(P, beta0, tol=1e-7, maxiter=50):
    """Damped Newton with step halving."""
    b = np.asarray(beta0, float).copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f, g = negll_grad(b, P)
        for it in range(maxiter):
            if np.max(np.abs(g)) < tol:
                return b, _Res(b, g, it, True)
            step = np.linalg.solve(hessian(P, b), g)
            t = 1.0
            while t > 1e-8:
                fn, gn = negll_grad(b - t * step, P)
                if np.isfinite(fn) and fn <= f:
                    break
                t /= 2
            b, f, g = b - t * step, fn, gn
    return b, _Res(b, g, maxiter, bool(np.max(np.abs(g)) < 1e-3))


def hessian(P, beta, h=1e-5):
    """Hessian of the negative log-likelihood by central differences of the exact gradient."""
    p = len(beta)
    H = np.zeros((p, p))
    for j in range(p):
        e = np.zeros(p)
        e[j] = h
        H[:, j] = (negll_grad(beta + e, P)[1] - negll_grad(beta - e, P)[1]) / (2 * h)
    return (H + H.T) / 2
