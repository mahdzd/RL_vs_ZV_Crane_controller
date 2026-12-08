"""Impulse / input-shaping analysis of a trolley acceleration signal (SI units, numpy/scipy only).

Independent of the RL stack: every function takes a uniformly sampled trolley acceleration and
plain numbers. Linearized pendulum with the trolley acceleration ``a(t)`` as input::

    th'' + 2 zeta w th' + w^2 th = -a(t)/L,   w = sqrt(g/L),   w_d = w sqrt(1 - zeta^2)

Phasor integral (continuous form of the input-shaping impulse vector sum)::

    P(t) = int_0^t a(tau) exp((zeta w - j w_d) tau) dtau

    th(t) = -exp(-zeta w t) Im(exp(j w_d t) P(t)) / (L w_d)
    A(t)  =  exp(-zeta w t) |P(t)| / (L w_d)            (sway envelope)
    zero residual vibration  <=>  P(T_end) = 0

Signal convention: ``a[k]`` [m/s^2] is constant on the bin ``[k dt, (k+1) dt)`` (so ``a[k] dt`` is
the exact velocity change of bin k), plus optional point impulses ``(t_i, J_i)`` [s, m/s] (the
trolley brake at the end of the move is ``J = -v_brake`` at ``T_move``). The phasor of such a
signal is integrated exactly, so ``theta_lin`` is the exact linear response.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

G = 9.81


# --------------------------------------------------------------------------- pendulum, shapers

@dataclass(frozen=True)
class Pendulum:
    """Linear pendulum: cable length ``L`` [m], damping ratio ``zeta`` [-], gravity ``g``."""

    L: float
    zeta: float = 0.0
    g: float = G

    @property
    def omega(self) -> float:
        """Natural frequency [rad/s]."""
        return math.sqrt(self.g / self.L)

    @property
    def omega_d(self) -> float:
        """Damped frequency [rad/s]."""
        return self.omega * math.sqrt(1.0 - self.zeta**2)

    @property
    def T_d(self) -> float:
        """Damped period [s]."""
        return 2.0 * math.pi / self.omega_d

    @property
    def K(self) -> float:
        """Shaper ratio ``exp(-zeta pi / sqrt(1 - zeta^2))``."""
        return math.exp(-self.zeta * math.pi / math.sqrt(1.0 - self.zeta**2))

    @property
    def s(self) -> complex:
        """Phasor exponent ``zeta w - j w_d`` [1/s]."""
        return complex(self.zeta * self.omega, -self.omega_d)


def zv_shaper(p: Pendulum) -> tuple[np.ndarray, np.ndarray]:
    """ZV shaper ``(A, t)``: ``[1, K]/(1+K)`` at ``[0, T_d/2]`` [-, s]."""
    K = p.K
    return np.array([1.0, K]) / (1.0 + K), np.array([0.0, p.T_d / 2.0])


def zvd_shaper(p: Pendulum) -> tuple[np.ndarray, np.ndarray]:
    """ZVD shaper ``(A, t)``: ``[1, 2K, K^2]/(1+K)^2`` at ``[0, T_d/2, T_d]`` [-, s]."""
    K = p.K
    return np.array([1.0, 2.0 * K, K * K]) / (1.0 + K) ** 2, np.array([0.0, p.T_d / 2, p.T_d])


def bang_coast_bang(D: float, v_peak: float, a_max: float, dt: float) -> np.ndarray:
    """Unshaped rest-to-rest acceleration bins [m/s^2]: +a_max, coast at v_peak, -a_max.

    Distance ``D`` [m], peak speed ``v_peak`` [m/s], acceleration ``a_max`` [m/s^2]; if
    ``v_peak^2 / a_max > D`` the peak speed is lowered to ``sqrt(D a_max)`` (no coast).
    Bins are integrated exactly (fractional edge bins carry partial values), so the move covers
    ``D`` and ends at rest up to round-off.
    """
    v = min(v_peak, math.sqrt(D * a_max))
    t_a = v / a_max
    t_c = D / v - t_a
    edges = [0.0, t_a, t_a + t_c, 2 * t_a + t_c]
    n = int(math.ceil(edges[-1] / dt)) + 1
    t0 = np.arange(n) * dt
    t1 = t0 + dt

    def overlap(lo: float, hi: float) -> np.ndarray:
        return np.clip(np.minimum(t1, hi) - np.maximum(t0, lo), 0.0, None) / dt

    return a_max * (overlap(edges[0], edges[1]) - overlap(edges[2], edges[3]))


def shape(a: np.ndarray, dt: float, A: np.ndarray, t: np.ndarray, n_out: int | None = None
          ) -> np.ndarray:
    """Convolve acceleration bins with an impulse sequence (delays with linear interpolation
    between bins, so sub-bin delays are honoured to first order)."""
    n = n_out or a.size + int(math.ceil(float(np.max(t)) / dt)) + 2
    out = np.zeros(n)
    for Ai, ti in zip(A, t, strict=True):
        k = ti / dt
        k0 = int(math.floor(k))
        f = k - k0
        for kk, w in ((k0, 1.0 - f), (k0 + 1, f)):
            if w == 0.0 or kk >= n:
                continue
            m = min(a.size, n - kk)
            out[kk:kk + m] += Ai * w * a[:m]
    return out


# --------------------------------------------------------------------------- phasor

def phasor(a: np.ndarray, dt: float, p: Pendulum,
           impulses: list[tuple[float, float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Phasor ``P`` at the bin edges ``t_k = k dt`` (k = 0..n), exact for piecewise-constant
    ``a``; point impulses ``(t_i, J_i)`` add ``J_i exp(s t_i)`` from the first edge >= t_i.

    Returns ``(t_edges, P)`` [s, m/s complex]."""
    s = p.s
    t_last = max([ti for ti, _ in impulses or []] + [0.0])
    if t_last > a.size * dt:
        a = np.pad(a, (0, int(math.ceil(t_last / dt - 1e-9)) - a.size))
    n = a.size
    te = np.arange(n + 1) * dt
    e = np.exp(s * te)
    inc = a * (e[1:] - e[:-1]) / s
    P = np.concatenate(([0.0 + 0.0j], np.cumsum(inc)))
    for ti, Ji in impulses or []:
        k = int(math.ceil(ti / dt - 1e-9))
        if k <= n:
            P[k:] += Ji * np.exp(s * ti)
    return te, P


def phasor_end(a: np.ndarray, dt: float, p: Pendulum,
               impulses: list[tuple[float, float]] | None = None) -> complex:
    """``P(T_end)`` [m/s] (all bins and impulses)."""
    s = p.s
    te = np.arange(a.size + 1) * dt
    e = np.exp(s * te)
    P = complex(np.sum(a * (e[1:] - e[:-1])) / s)
    for ti, Ji in impulses or []:
        P += Ji * np.exp(s * ti)
    return P


def theta_lin(t: np.ndarray, P: np.ndarray, p: Pendulum) -> np.ndarray:
    """Linear-model swing angle [rad] from the phasor at times ``t`` [s]."""
    return -np.exp(-p.zeta * p.omega * t) * np.imag(np.exp(1j * p.omega_d * t) * P) / (
        p.L * p.omega_d)


def envelope(t: np.ndarray, P: np.ndarray, p: Pendulum) -> np.ndarray:
    """Sway amplitude envelope [rad]."""
    return np.exp(-p.zeta * p.omega * t) * np.abs(P) / (p.L * p.omega_d)


def residual_deg(a: np.ndarray, dt: float, p: Pendulum,
                 impulses: list[tuple[float, float]] | None = None) -> float:
    """Residual sway amplitude right after the signal ends [deg] (linear model)."""
    T = a.size * dt
    for ti, _ in impulses or []:
        T = max(T, ti)
    P = phasor_end(a, dt, p, impulses)
    return math.degrees(math.exp(-p.zeta * p.omega * T) * abs(P) / (p.L * p.omega_d))


# --------------------------------------------------------------------------- lumps

def lumps(a: np.ndarray, dt: float, p: Pendulum, smooth_s: float = 0.03, thr_frac: float = 0.10,
          min_area_frac: float = 0.03) -> list[dict[str, float]]:
    """Split ``a`` into same-sign pulses (segmentation on a Gaussian-smoothed copy, sigma
    ``smooth_s`` [s]; samples with ``|a_s| >= thr_frac max|a_s|``); drop pulses with area below
    ``min_area_frac`` of the largest. Areas and centroids use the raw bins inside each segment.

    Each pulse: ``area`` [m/s] (equivalent impulse), ``t_c`` centroid [s], ``t_start``/``t_end``
    [s], ``width_Td``, ``phase_deg`` = ``w_d t_c mod 360``, ``sign``."""
    a_s = gaussian_filter1d(a, smooth_s / dt, mode="constant") if smooth_s > 0 else a
    thr = thr_frac * float(np.max(np.abs(a_s)))
    lab = np.where(a_s >= thr, 1, np.where(a_s <= -thr, -1, 0))
    out = []
    k = 0
    n = a.size
    tc = (np.arange(n) + 0.5) * dt
    while k < n:
        if lab[k] == 0:
            k += 1
            continue
        j = k
        while j < n and lab[j] == lab[k]:
            j += 1
        seg = slice(k, j)
        area = float(np.sum(a[seg]) * dt)
        w = a[seg] * dt
        t_c = float(np.sum(w * tc[seg]) / np.sum(w)) if np.sum(w) != 0 else float(tc[seg].mean())
        out.append({"sign": int(lab[k]), "area": area, "t_c": t_c, "t_start": k * dt,
                    "t_end": j * dt, "width_Td": (j - k) * dt / p.T_d,
                    "phase_deg": math.degrees(p.omega_d * t_c) % 360.0})
        k = j
    if not out:
        return out
    amax = max(abs(o["area"]) for o in out)
    return [o for o in out if abs(o["area"]) >= min_area_frac * amax]


def lump_spacings(ls: list[dict[str, float]], p: Pendulum) -> dict[str, list[float]]:
    """Centroid spacings in units of T_d: all consecutive pulses, and within each sign."""
    t = [o["t_c"] for o in ls]
    res = {"all": list(np.diff(t) / p.T_d)}
    for sg, key in ((1, "accel"), (-1, "decel")):
        ts = [o["t_c"] for o in ls if o["sign"] == sg]
        res[key] = list(np.diff(ts) / p.T_d)
    return res


def lump_phasor_sum(ls: list[dict[str, float]], p: Pendulum,
                    impulses: list[tuple[float, float]] | None = None) -> complex:
    """``sum area_i exp(s t_c,i)`` (+ point impulses): the lumps as an impulse train [m/s]."""
    z = sum(o["area"] * np.exp(p.s * o["t_c"]) for o in ls)
    for ti, Ji in impulses or []:
        z += Ji * np.exp(p.s * ti)
    return complex(z)


# --------------------------------------------------------------------------- deconvolution

def _rebin(a: np.ndarray, dt: float, h: float) -> np.ndarray:
    """Average bins of width dt into bins of width h (h a multiple of dt)."""
    m = max(1, int(round(h / dt)))
    n = int(math.ceil(a.size / m)) * m
    return np.pad(a, (0, n - a.size)).reshape(-1, m).mean(axis=1)


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """Coefficient of determination of ``yhat`` for ``y``."""
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else math.nan


def merge_impulses(c: np.ndarray, h: float, prune_frac: float = 0.02, gap_steps: int = 3
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Merge neighbouring nonzero NNLS coefficients (gap <= ``gap_steps`` grid steps) into
    impulses at their amplitude-weighted time; coefficients below ``prune_frac`` of the largest
    are dropped first. Returns ``(A, t)`` with ``sum A = 1``."""
    c = np.where(c >= prune_frac * c.max(), c, 0.0) if c.max() > 0 else c
    idx = np.flatnonzero(c > 0)
    A, T = [], []
    if idx.size:
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > gap_steps) + 1)
        for g in groups:
            A.append(float(c[g].sum()))
            T.append(float(np.sum(c[g] * g * h) / c[g].sum()))
    A_arr = np.array(A)
    return (A_arr / A_arr.sum() if A_arr.size else A_arr), np.array(T)


def deconvolve(a: np.ndarray, dt: float, a_ref: np.ndarray, p: Pendulum, h: float = 0.01,
               max_delay_Td: float = 1.5, smooth_s: float = 0.1) -> dict[str, object]:
    """Equivalent shaper: solve ``a ~= a_ref * s(t)`` with non-negative impulses on a grid of
    step ``h`` [s] from 0 to ``max_delay_Td`` T_d (scipy nnls; columns are shifted copies of the
    reference). Both the signal and the reference are smoothed with the same Gaussian (sigma
    ``smooth_s`` [s]) first: convolution commutes, so the shaper estimate is not biased, while
    the actuator lag (~0.3 s back-EMF time constant here) no longer dominates the misfit of the
    sharp-edged reference. Returns the merged, normalized impulses, the raw gain ``sum c``, R^2 of
    the fit (on the smoothed signal), and the fitted signal on the ``h`` grid."""
    pad = int(math.ceil(4 * smooth_s / dt)) if smooth_s > 0 else 0
    if smooth_s > 0:
        a = gaussian_filter1d(np.pad(a, (0, pad)), smooth_s / dt, mode="constant")
        a_ref = gaussian_filter1d(np.pad(a_ref, (0, pad)), smooth_s / dt, mode="constant")
    y = _rebin(a, dt, h)
    r = _rebin(a_ref, dt, h)
    nd = int(math.floor(max_delay_Td * p.T_d / h)) + 1
    n = max(y.size, r.size + nd)
    y = np.pad(y, (0, n - y.size))
    M = np.zeros((n, nd))
    for d in range(nd):
        m = min(r.size, n - d)
        M[d:d + m, d] = r[:m]
    c, _ = nnls(M, y, maxiter=50 * nd)
    yhat = M @ c
    A, T = merge_impulses(c, h)
    return {"A": A, "t": T, "t_Td": T / p.T_d, "scale": float(c.sum()), "R2": r2(y, yhat),
            "y": y, "yhat": yhat, "h": h, "coef": c}


def fixed_shaper_r2(a: np.ndarray, dt: float, a_ref: np.ndarray, A: np.ndarray, t: np.ndarray,
                    h: float = 0.01, smooth_s: float = 0.1) -> float:
    """R^2 of ``a_ref * shaper`` (no free parameters) as a model of ``a`` (same smoothing as
    :func:`deconvolve`)."""
    sh = shape(a_ref, dt, A, t)
    if smooth_s > 0:
        pad = int(math.ceil(4 * smooth_s / dt))
        a = gaussian_filter1d(np.pad(a, (0, pad)), smooth_s / dt, mode="constant")
        sh = gaussian_filter1d(np.pad(sh, (0, pad)), smooth_s / dt, mode="constant")
    y = _rebin(a, dt, h)
    sh = _rebin(sh, dt, h)
    n = max(y.size, sh.size)
    return r2(np.pad(y, (0, n - y.size)), np.pad(sh, (0, n - sh.size)))


def equivalent_shaper(a: np.ndarray, dt: float, p: Pendulum, D: float, v_peak: float,
                      a_max: float | None = None, h: float = 0.01, r2_tol: float = 0.01,
                      a_factors: tuple[float, ...] = tuple(np.arange(1.0, 5.01, 0.25)),
                      v_factors: tuple[float, ...] = tuple(np.arange(1.0, 2.001, 0.025)),
                      smooth_s: float = 0.1) -> dict[str, object]:
    """Equivalent shaper against a bang-coast-bang reference with the move's distance ``D``.

    The reference's acceleration limit and peak speed are not identifiable from a shaped move:
    a shaper with total gain 1 lowers the peak acceleration below the reference's, and when the
    shaped copies overlap the end of the coast (short moves, as the 8.5 s crane task) the move
    never reaches the reference's peak speed. Both are therefore searched on a grid
    (``a_factors`` x the peak of the lightly smoothed |a|, unless ``a_max`` is given;
    ``v_factors`` x the move's peak speed ``v_peak``; ``v_factors=(1.0,)`` is the plain matched
    reference of the task description), with a coarse 20 ms delay grid, and the chosen reference
    is refitted on the ``h`` grid.

    Parsimony rule (a narrow reference can mimic a wide pulse with several impulses, so R^2
    alone does not identify the reference): among candidates whose R^2 is within ``r2_tol`` of
    the best, take the most concentrated shaper, i.e. the smallest effective number of impulses
    ``n_eff = 1 / sum A_i^2`` (A normalized; 2 for ZV, 2.67 for ZVD; a shaper smeared over many
    small impulses scores high), then the highest R^2."""
    a_pk = float(np.max(np.abs(gaussian_filter1d(a, 0.03 / dt, mode="constant"))))
    cands = [a_max] if a_max else [f * a_pk for f in a_factors]
    fits = []
    for vf in v_factors:
        vr = v_peak * vf
        for am in cands:
            am = max(am, vr**2 / D * 1.0001)
            ref = bang_coast_bang(D, vr, am, dt)
            res = deconvolve(a, dt, ref, p, h=2 * h, smooth_s=smooth_s)
            n_eff = 1.0 / float(np.sum(res["A"] ** 2)) if res["A"].size else math.inf
            fits.append((vr, am, res["R2"], n_eff))
    r2_best = max(f[2] for f in fits)
    ok = [f for f in fits if f[2] >= r2_best - r2_tol]
    vr, am, _, _ = min(ok, key=lambda f: (round(f[3], 2), -f[2]))
    ref = bang_coast_bang(D, vr, am, dt)
    best = deconvolve(a, dt, ref, p, h=h, smooth_s=smooth_s)
    best.update({"a_max": am, "v_ref": vr, "ref": ref,
                 "n_major": int(np.sum(best["A"] >= 0.1)),
                 "n_eff": 1.0 / float(np.sum(best["A"] ** 2)), "candidates": fits})
    best["R2_zv"] = fixed_shaper_r2(a, dt, ref, *zv_shaper(p), h=h, smooth_s=smooth_s)
    best["R2_zvd"] = fixed_shaper_r2(a, dt, ref, *zvd_shaper(p), h=h, smooth_s=smooth_s)
    return best


# --------------------------------------------------------------------------- sensitivity

def sensitivity_curve(a: np.ndarray, dt: float, p: Pendulum, ratios: np.ndarray,
                      impulses: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Open-loop residual [deg] of the same acceleration signal for cable lengths
    ``ratio x L`` (same damping ratio)."""
    return np.array([residual_deg(a, dt, Pendulum(p.L * r, p.zeta, p.g), impulses)
                     for r in ratios])


def insensitivity_width(ratios: np.ndarray, res: np.ndarray, thr: float,
                        centre: float = 1.0) -> tuple[float, float, float]:
    """Contiguous range of ``ratios`` around ``centre`` with ``res <= thr``:
    ``(lo, hi, hi - lo)``; ``(nan, nan, 0)`` if the residual at the centre exceeds ``thr``."""
    ratios = np.asarray(ratios, float)
    res = np.asarray(res, float)
    k = int(np.argmin(np.abs(ratios - centre)))
    if not res[k] <= thr:
        return math.nan, math.nan, 0.0
    lo = hi = k
    while lo > 0 and res[lo - 1] <= thr:
        lo -= 1
    while hi < ratios.size - 1 and res[hi + 1] <= thr:
        hi += 1
    return float(ratios[lo]), float(ratios[hi]), float(ratios[hi] - ratios[lo])


# --------------------------------------------------------------------------- signal helpers

def accel_from_velocity(v: np.ndarray, dt: float, smooth_s: float = 0.0) -> np.ndarray:
    """Bin accelerations ``(v[k+1] - v[k]) / dt`` [m/s^2] (len(v) - 1 bins), optionally smoothed
    (Gaussian, sigma ``smooth_s`` [s])."""
    a = np.diff(v) / dt
    return gaussian_filter1d(a, smooth_s / dt, mode="nearest") if smooth_s > 0 else a


def accel_from_position(x: np.ndarray, dt: float, smooth_s: float = 0.02) -> np.ndarray:
    """Bin accelerations from positions: smoothed central-difference velocity at bin edges,
    then :func:`accel_from_velocity`."""
    xs = gaussian_filter1d(x, smooth_s / dt, mode="nearest") if smooth_s > 0 else x
    v = np.gradient(xs, dt)
    return accel_from_velocity(v, dt)
