"""Lyapunov exponents (finite-difference and tangent), partial Lyapunov spectrum, Kaplan-Yorke dimension and a
multi-criterion regime classifier.  A finite-time positive exponent is reported as such and is never taken as
proof of asymptotic chaos."""
import numpy as np


def _noise(model, seeds, shape=None):
    seeds = np.atleast_1d(seeds)
    xi = np.stack([np.random.default_rng(int(s)).standard_normal((model.N, model.N)) for s in seeds])
    w = model.to_hat(xi) * model.mask
    w[..., 0, 0] = 0.0
    w = model.project(w)
    return w / np.sqrt(model.mean2(w))[..., None, None]


def lyapunov_fd(model, v, seeds, T, tau=1.0, d0=1e-7, t0=0.0, hook=None):
    """Two-trajectory estimate with renormalisation every tau.  Returns (rates[n, B], v): rates are the
    per-interval growth rates ln(d/d0)/tau, so any window mean is a finite-time exponent."""
    w = v + d0 * _noise(model, 10_000 + np.atleast_1d(seeds))
    k = int(round(tau / model.dt)); rates = []
    for i in range(int(round(T / tau))):
        for j in range(k):
            t = t0 + i * tau + j * model.dt
            v = model.step(v, t); w = model.step(w, t)
        d = np.sqrt(model.mean2(w - v))
        rates.append(np.log(d / d0) / tau)
        w = v + (w - v) * (d0 / d)[..., None, None]
        if hook is not None:
            hook(i, t0 + (i + 1) * tau, v)
    return np.array(rates), v


def lyapunov_tangent(model, v, seeds, T, tau=1.0, hook=None, t0=0.0):
    """Largest exponent from the exact tangent map of the discrete scheme (one vector per trajectory)."""
    w = _noise(model, 10_000 + np.atleast_1d(seeds))
    k = int(round(tau / model.dt)); rates = []
    for i in range(int(round(T / tau))):
        for _ in range(k):
            v, w = model.step_tangent(v, w)
        d = np.sqrt(model.mean2(w))
        rates.append(np.log(d) / tau)
        w = w / d[..., None, None]
        if hook is not None:
            hook(i, t0 + (i + 1) * tau, v)
    return np.array(rates), v


def lyapunov_spectrum(model, v, k, T, tau=1.0, seed=0, t_discard=20.0):
    """First k exponents of one trajectory v (shape (N, N//2+1)) by QR re-orthonormalisation of k tangent
    vectors (Benettin et al.).  Returns (exponents, cumulative history every 10 tau, v)."""
    N = model.N
    W = _noise(model, 20_000 + seed * 1000 + np.arange(k))
    n = int(round(tau / model.dt)); sums = np.zeros(k); hist = []; m = 0

    def reorth(W):
        D = model.to_real(W).reshape(k, N * N).T
        Q, R = np.linalg.qr(D)
        return model.project(model.to_hat(Q.T.reshape(k, N, N) * N)), np.log(np.abs(np.diag(R)) / N)
    W, _ = reorth(W)
    n_int = int(round((T + t_discard) / tau))
    for i in range(n_int):
        for _ in range(n):
            v, W = model.step_tangent(v, W)
        W, lg = reorth(W)
        if (i + 1) * tau > t_discard:
            sums += lg; m += 1
            if m % 10 == 0:
                hist.append(sums / (m * tau))
    return sums / (m * tau), np.array(hist), v


def kaplan_yorke(spec):
    s = np.sort(np.asarray(spec))[::-1]; c = np.cumsum(s)
    j = int(np.sum(c >= 0))
    if j == 0:
        return 0.0
    if j >= len(s):
        return float('nan')                    # spectrum too short to bracket the dimension
    return float(j + c[j - 1] / abs(s[j]))


def block_se(x, block=20):
    """Standard error of the mean of a correlated series from non-overlapping block means."""
    x = np.asarray(x, float); nb = len(x) // block
    if nb < 2:
        return float('nan')
    b = x[:nb * block].reshape(nb, block).mean(1)
    return float(b.std(ddof=1) / np.sqrt(nb))


def sliding_exponent(rates, window=100):
    r = np.asarray(rates, float)
    c = np.cumsum(np.concatenate([[0.0], r]))
    return (c[window:] - c[:-window]) / window


def autocorrelation(snaps, max_lag):
    """Normalised temporal autocorrelation of the field, C(l) = <u(t) u(t + l)> / <u^2>, l in snapshots."""
    s = snaps - snaps.mean(axis=(1, 2), keepdims=True)
    den = np.mean(s * s)
    return np.array([np.mean(s[:len(s) - l] * s[l:]) / den for l in range(max_lag + 1)])


def recurrence_rate(snaps, min_sep, eps=0.1):
    """Share of snapshot pairs at least min_sep apart whose distance is below eps times the mean pair distance
    of an uncorrelated field with the same variance (sqrt(2) rms)."""
    s = snaps.reshape(len(snaps), -1); s = s - s.mean(1, keepdims=True)
    g = s @ s.T / s.shape[1]; d = np.sqrt(np.maximum(np.add.outer(np.diag(g), np.diag(g)) - 2 * g, 0.0))
    ref = np.sqrt(2 * np.mean(np.diag(g)))
    i, j = np.triu_indices(len(s), k=min_sep)
    return float(np.mean(d[i, j] < eps * ref))


RULE = {'rate_stationary': 1e-4, 'variation_stationary': 1e-3, 'exponent_floor': 0.01, 'autocorr_regular': 0.5,
        'recurrence_regular': 0.01, 'entropy_drop': 0.5, 'votes_needed': 4}


def classify(rates, rel_rate, snaps, dt_snap, spec_entropy, entropy_ref, highk, rule=RULE):
    """Regime of one window from seven indicators.  'stationary' and 'regular' need rule['votes_needed'] of the
    six dynamical indicators; the high-frequency energy share is recorded and never decides alone."""
    lam = float(np.mean(rates)); se = block_se(rates)
    lag10 = max(1, int(round(10.0 / dt_snap))); lag50 = max(1, int(round(50.0 / dt_snap)))
    s = snaps - snaps.mean(axis=(1, 2), keepdims=True)
    var = float(np.median(np.sqrt(np.mean((s[lag10:] - s[:-lag10]) ** 2, axis=(1, 2)) / np.mean(s[:-lag10] ** 2, axis=(1, 2)))))
    ac = autocorrelation(snaps, lag50)
    rr = recurrence_rate(snaps, max(1, int(round(20.0 / dt_snap))))
    ind = {'exponent': lam, 'exponent_se': se, 'rel_rate_median': float(np.median(rel_rate)), 'variation_10': var,
           'autocorr_50': float(ac[-1]), 'recurrence_rate': rr, 'spectral_entropy': float(np.mean(spec_entropy)),
           'highk_median': float(np.median(highk))}
    order = [ind['rel_rate_median'] < rule['rate_stationary'], var < rule['variation_stationary'],
             lam + 2 * (se if np.isfinite(se) else 0.0) < rule['exponent_floor'], abs(ind['autocorr_50']) > rule['autocorr_regular'],
             rr > rule['recurrence_regular'], ind['spectral_entropy'] < rule['entropy_drop'] * entropy_ref]
    ind['order_votes'] = int(sum(order))
    if not np.all(np.isfinite(snaps)):
        ind['regime'] = 'non-finite'
    elif order[0] and order[1] and ind['order_votes'] >= rule['votes_needed']:
        ind['regime'] = 'stationary'
    elif ind['order_votes'] >= rule['votes_needed']:
        ind['regime'] = 'regular'
    elif lam - 2 * (se if np.isfinite(se) else 0.0) > rule['exponent_floor'] and ind['order_votes'] <= 1:
        ind['regime'] = 'chaotic (finite-time)'
    else:
        ind['regime'] = 'undetermined'
    return ind


def absorbing_bound(a=1.0, b=1.0, lam=1.0, mu=0.0, eta=0.0):
    """Proposition 5: for eta > lam^2 / (64 b) the energy E = <u^2>/2 of a mean-free solution satisfies
    limsup E <= min over theta in (0, 1) of [a^2/(2 theta b) - 2 mu]_+ / (4 [eta - lam^2/(64 (1 - theta) b)]).
    Returns (threshold eta, bound or inf, minimising theta)."""
    thr = lam ** 2 / (64.0 * b)
    if eta <= thr:
        return thr, float('inf'), float('nan')
    th = np.linspace(1e-3, 1 - 1e-3, 20000)
    den = 4.0 * (eta - lam ** 2 / (64.0 * (1 - th) * b))
    val = np.where(den > 0, np.maximum(a ** 2 / (2 * th * b) - 2 * mu, 0.0) / np.where(den > 0, den, 1.0), np.inf)
    i = int(np.argmin(val))
    return thr, float(val[i]), float(th[i])
