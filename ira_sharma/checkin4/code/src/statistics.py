import numpy as np

def sign_flip_p(d):
    """Exact two-sided sign-flip p for the mean of paired differences (meet in the middle)."""
    d = np.asarray(d, float)
    obs = abs(d.sum())
    tol = 1e-12 * max(1.0, np.abs(d).sum())
    if obs <= tol:
        return 1.0

    def sums(x):
        signs = 1 - 2 * ((np.arange(2 ** len(x))[:, None] >> np.arange(len(x))) & 1)
        return signs @ x

    a, b = sums(d[:len(d) // 2]), np.sort(sums(d[len(d) // 2:]))
    upper = len(b) - np.searchsorted(b, obs - tol - a, side='left')
    lower = np.searchsorted(b, -obs + tol - a, side='right')
    return float((upper.sum() + lower.sum()) / 2 ** len(d))

def holm(pvals):
    p = np.asarray(pvals, float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted
