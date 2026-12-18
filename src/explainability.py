"""Observables against a common observational reference, additive tensor decompositions, counterfactual
deletions with matched controls, and sensitivity designs.  The quantities are associations measured under
controlled interventions on the tensor; they are not claims about astrophysical causes."""
import numpy as np
from scipy import ndimage as ndi
import multiscale_tensor as mt
import motif_extractor as mx


# ------------------------------------------------------------------ common reference and observables
def reference(roi_grid):
    """Observational orientation reference shared by all models: structure-tensor orientation phi and
    coherence c of the observation on the simulation grid, and its unsmoothed gradient (gx, gy)."""
    phi, coh, _ = mx.structure_tensor(roi_grid)
    gy, gx = np.gradient(roi_grid)
    return {'phi': phi, 'coh': coh, 'gx': gx, 'gy': gy}


def q_obs(ux, uy, ref):
    """Q_obs = sum c [(n.grad u)^2 - (e.grad u)^2] / sum c |grad u|^2, in [-1, 1].
    e is the observed filament direction and n its normal; Q_obs > 0 when the iso-lines of u follow e, and
    Q_obs = 0 in expectation for a field that is statistically unrelated to the observation."""
    c, s = np.cos(ref['phi']), np.sin(ref['phi'])
    along = c * ux + s * uy; across = -s * ux + c * uy
    return (ref['coh'] * (across ** 2 - along ** 2)).sum(axis=(-2, -1)) / (ref['coh'] * (ux ** 2 + uy ** 2)).sum(axis=(-2, -1))


def q_raw(ux, uy, ref):
    """The same index against the unsmoothed observed gradient g (weight |g|^2): no structure-tensor
    smoothing enters the reference."""
    gx, gy = ref['gx'], ref['gy']
    par = gx * ux + gy * uy; perp = -gy * ux + gx * uy
    return (par ** 2 - perp ** 2).sum(axis=(-2, -1)) / ((gx ** 2 + gy ** 2) * (ux ** 2 + uy ** 2)).sum(axis=(-2, -1))


def r_own(ux, uy, A):
    """Own-tensor imprint ratio <grad u^T A grad u> / (<|grad u|^2> <tr A> / 2) (1 for an isotropic tensor)."""
    num = np.mean(A[0] * ux * ux + 2 * A[1] * ux * uy + A[2] * uy * uy, axis=(-2, -1))
    return num / (np.mean(ux ** 2 + uy ** 2, axis=(-2, -1)) * np.mean(A[0] + A[2], axis=(-2, -1)) / 2)


# ------------------------------------------------------------------ additive decompositions
def trace_share(parts):
    """Share of each part in the tensor trace at every pixel (contribution maps)."""
    tr = {k: A[0] + A[2] for k, A in parts.items()}; tot = sum(tr.values()) + 1e-12
    return {k: v / tot for k, v in tr.items()}


def quadratic_share(parts, ux, uy):
    """Share of each part in the tensor dissipation <grad u^T A grad u> for given gradients (exactly additive)."""
    q = {k: float(np.mean(A[0] * ux * ux + 2 * A[1] * ux * uy + A[2] * uy * uy)) for k, A in parts.items()}
    tot = sum(q.values()) + 1e-300
    return {k: v / tot for k, v in q.items()}


# ------------------------------------------------------------------ counterfactual deletions
def delete(A, region, sigma=1.0):
    """Switch the tensor off on a pixel set (smooth edge); the result stays PSD."""
    keep = 1.0 - np.clip(ndi.gaussian_filter(region.astype(float), sigma, mode='wrap'), 0, 1)
    return tuple(t * keep for t in A)


def _nearest_match(target_vals, pool_idx, pool_vals, rng, circular=None):
    """For every target value pick an unused pool pixel with the nearest attribute (random order)."""
    order = np.argsort(pool_vals); pv = pool_vals[order]; pi = pool_idx[order]; used = np.zeros(len(pv), bool); out = []
    for v in rng.permutation(target_vals):
        j = int(np.clip(np.searchsorted(pv, v), 0, len(pv) - 1)); lo, hi = j, j
        while True:
            cand = [k for k in (lo, hi) if 0 <= k < len(pv) and not used[k]]
            if cand:
                d = [abs(pv[k] - v) if circular is None else min(abs(pv[k] - v), circular - abs(pv[k] - v)) for k in cand]
                k = cand[int(np.argmin(d))]; used[k] = True; out.append(pi[k]); break
            lo -= 1; hi += 1
            if lo < 0 and hi >= len(pv):
                break
    return np.array(out, int)


def matched_control(region, kind, rng, A=None, ref=None, foreground=None):
    """Control pixel set of the same area outside `region`.
    area          uniform over the foreground
    energy        matched in tensor trace tr A(x)
    orientation   matched in principal tensor orientation (circular)
    coherence     matched in observed coherence
    connectivity  the whole region is moved by the periodic translation with the least overlap (of 200 draws);
                  overlapping pixels are dropped, so the control can be smaller than the region"""
    shape = region.shape; n = int(region.sum()); flat = region.ravel()
    pool = np.flatnonzero(~flat & (np.ones(flat.size, bool) if foreground is None else foreground.ravel()))
    if len(pool) < n:
        pool = np.flatnonzero(~flat)
    out = np.zeros(flat.size, bool)
    if kind == 'area':
        out[rng.choice(pool, n, replace=False)] = True
    elif kind == 'connectivity':
        best = None                                   # whole-mask periodic translation with the least overlap
        for _ in range(200):
            s = np.roll(region, (int(rng.integers(1, shape[0])), int(rng.integers(1, shape[1]))), axis=(0, 1))
            o = int((s & region).sum())
            if best is None or o < best[0]:
                best = (o, s)
        out = (best[1] & ~region).ravel()
    else:
        attr = {'energy': lambda: (A[0] + A[2]).ravel(), 'orientation': lambda: mt.principal(A)[0].ravel(), 'coherence': lambda: ref['coh'].ravel()}[kind]()
        out[_nearest_match(attr[flat], pool, attr[pool], rng, np.pi if kind == 'orientation' else None)] = True
    return out.reshape(shape)


CONTROL_KINDS = ['area', 'energy', 'orientation', 'coherence', 'connectivity']


# ------------------------------------------------------------------ sensitivity designs
def latin_hypercube(n, d, lo, hi, seed=0):
    rng = np.random.default_rng(seed)
    u = (np.stack([rng.permutation(n) for _ in range(d)], axis=1) + rng.random((n, d))) / n
    return lo + (hi - lo) * u
