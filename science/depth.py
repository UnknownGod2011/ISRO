"""Continuum-depth evaluation on an explicitly supplied wavelength grid."""
import numpy as np


def continuum_depth(wavelengths, spectra, left, probe, right, valid=None, eps=1e-8):
    """Return signed depth in percentage points; unusable samples become NaN.

    Spectra are (..., bands); indices refer to the supplied grid. All three
    required bands must be valid, finite, and nonnegative. No clipping or
    interpolation across missing anchors is performed.
    """
    w = np.asarray(wavelengths, dtype=float)
    x = np.asarray(spectra, dtype=float)
    if (w.ndim != 1 or not np.isfinite(w).all() or not np.all(np.diff(w) > 0)
            or x.ndim < 1 or x.shape[-1] != len(w)):
        raise ValueError("expected a finite ascending wavelength grid and matching spectra")
    if not (0 <= left < probe < right < len(w)) or not np.isfinite(eps) or eps <= 0:
        raise ValueError("invalid continuum indices or epsilon")
    m = np.ones(x.shape, dtype=bool) if valid is None else np.broadcast_to(
        np.asarray(valid, dtype=bool), x.shape)
    t = (w[probe] - w[left]) / (w[right] - w[left])
    a, p, b = x[..., left], x[..., probe], x[..., right]
    c = (1 - t) * a + t * b
    ok = (m[..., left] & m[..., probe] & m[..., right] & np.isfinite(a)
          & np.isfinite(p) & np.isfinite(b) & np.isfinite(c)
          & (a >= 0) & (b >= 0) & (p >= 0) & (c > eps))
    ratio = np.full(c.shape, np.nan, dtype=float)
    np.divide(p, c, out=ratio, where=ok)
    return 100 * (1 - ratio)


def paired_depth_mae(truth, candidate, reference):
    """Compare both methods on one frozen valid population; fail on missing outputs."""
    t, a, b = (np.asarray(v, dtype=float) for v in (truth, candidate, reference))
    if t.shape != a.shape or t.shape != b.shape or not t.size:
        raise ValueError("nonempty, matching arrays required")
    if not all(np.isfinite(v).all() for v in (t, a, b)):
        raise ValueError("freeze eligibility from inputs; account for invalid outputs separately")
    mae_a = float(np.mean(np.abs(a - t)))
    mae_b = float(np.mean(np.abs(b - t)))
    return {"n": t.size, "candidate_mae_pp": mae_a, "reference_mae_pp": mae_b,
            "added_science_mae_pp": mae_a - mae_b,
            "arithmetic_disagreement_pp": float(np.mean(np.abs(a - b)))}
