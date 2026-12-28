"""Small, tile-local controls for spectral restoration. Requires only NumPy."""
import numpy as np


def _validate(values, mask):
    x, m = np.asarray(values), np.asarray(mask)
    if x.ndim != 2 or x.dtype.kind != 'f' or x.shape != m.shape or m.dtype != bool:
        raise ValueError("expected floating rows x channels and matching boolean mask")
    if not np.isfinite(x[m]).all():
        raise ValueError("nonfinite observation")
    return x, m


def shrink(values, mask, sigma):
    """Rectangular Frobenius shrinkage in one contiguous sensor segment.

    The plug-in threshold is approximate for non-white noise and missing data.
    Input must be one tile, never pooled across splits. Returns (output, applied).
    """
    x, m = _validate(values, mask)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("expected nonnegative scalar sigma")
    y, applied = x.copy(), np.zeros_like(m)
    rows, cols = m.any(1), m.any(0)
    if min(rows.sum(), cols.sum()) < 2 or sigma == 0:
        return y, applied
    ids = np.ix_(rows, cols)
    good, a = m[ids], x[ids].astype(np.float64)
    mu = np.where(good, a, 0).sum(0) / good.sum(0)
    u, s, vt = np.linalg.svd(np.where(good, a - mu, 0), full_matrices=False)
    n, p = a.shape
    keep = s > (np.sqrt(n) + np.sqrt(p)) * sigma
    z = s[keep]
    sh = np.sqrt(np.maximum((z*z - (n+p)*sigma**2)**2 - 4*n*p*sigma**4, 0)) / z
    pred = mu + (u[:, keep] * sh) @ vt[keep]
    block = y[ids]
    block[good] = pred[good]
    y[ids], applied[ids] = block, good
    if not np.isfinite(y[m]).all():
        raise FloatingPointError("nonfinite prediction")
    return y, applied


def blind_ridge(values, mask, radius=3, l2=1e-6):
    """Two-fold, center-excluded linear prediction on a single segment.

    Row parity fixes folds. The six context positions by default are shared
    across all bands. Only fully observed neighborhoods train or predict.
    No independence guarantee for correlated errors. Unsupported outputs copy.
    """
    x, m = _validate(values, mask)
    if not isinstance(radius, int) or radius < 1 or not np.isfinite(l2) or l2 <= 0:
        raise ValueError("invalid radius or ridge penalty")
    out, app = x.copy(), np.zeros_like(m)
    size = 2 * radius + 1
    if x.shape[1] < size:
        return out, app
    win = np.lib.stride_tricks.sliding_window_view
    ok = win(m, size, axis=1).all(-1)
    data = win(x, size, axis=1)
    ii, jj = np.nonzero(ok)
    pairs = data[ii, jj].astype(np.float64)
    X, target = np.delete(pairs, radius, axis=1), pairs[:, radius]
    for test in (ii % 2 == 0, ii % 2 == 1):
        train = ~test
        if train.sum() < size or not test.any():
            continue
        a, t = X[train], target[train]
        xm, tm = a.mean(0), t.mean()
        a = a - xm
        weights = np.linalg.solve(a.T @ a + len(a)*l2*np.eye(size-1), a.T @ (t-tm))
        pos = (ii[test], jj[test]+radius)
        out[pos] = (X[test]-xm) @ weights + tm
        app[pos] = True
    if not np.isfinite(out[m]).all():
        raise FloatingPointError("nonfinite prediction")
    return out, app
