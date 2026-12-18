"""Persistent homology of images and simulated fields (superlevel filtration: bright structures are born first).

Diagrams come from GUDHI cubical complexes when available; `superlevel_h0` is an independent union-find
implementation (8-connectivity, the connectivity of the top-cell construction) that also returns, for every
pixel, the persistence of the bright component it joined (pixel-wise topological persistence)."""
import numpy as np

try:
    import gudhi
except Exception:                                  # pragma: no cover
    gudhi = None


def superlevel_h0(img):
    """Returns (bars[n, 2] as (birth, death) with birth >= death, pixel persistence map)."""
    h, w = img.shape; f = img.ravel(); order = np.argsort(-f, kind='stable')
    parent = np.full(h * w, -1, np.int64); peak_of = np.full(h * w, -1, np.int64); death = {}

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r
    for p in order:
        y, x = divmod(int(p), w); parent[p] = p; roots = set()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if (dy or dx) and 0 <= yy < h and 0 <= xx < w and parent[yy * w + xx] >= 0:
                    roots.add(find(yy * w + xx))
        if not roots:
            peak_of[p] = p; continue
        roots = sorted(roots, key=lambda r: (-f[r], r)); best = roots[0]
        for r in roots[1:]:
            death[r] = f[p]; parent[r] = best
        parent[p] = best; peak_of[p] = best
    fmin = f.min(); peaks = np.unique(peak_of)
    pers = {int(r): float(f[r] - death.get(int(r), fmin)) for r in peaks}
    bars = np.array([[f[r], death.get(int(r), fmin)] for r in peaks])
    return bars, np.array([pers[int(r)] for r in peak_of]).reshape(h, w)


def diagrams(img):
    """{0: bars, 1: bars} of the superlevel filtration, each row (birth, death), birth >= death."""
    if gudhi is None:
        return {0: superlevel_h0(img)[0], 1: np.zeros((0, 2))}
    cc = gudhi.CubicalComplex(top_dimensional_cells=-np.asarray(img, float)); cc.persistence()
    out = {}
    for d in (0, 1):
        iv = np.asarray(cc.persistence_intervals_in_dimension(d), float).reshape(-1, 2)
        iv[~np.isfinite(iv)] = -float(np.min(img))
        out[d] = -iv
    return out


def lengths(bars):
    return np.abs(bars[:, 0] - bars[:, 1]) if len(bars) else np.zeros(0)


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def summary(img, floor=0.1):
    """Total persistence, normalised persistence entropy, Gini coefficient and count of bars longer than
    floor x intensity range, for H0 and H1."""
    dg = diagrams(img); rng = float(np.ptp(img)) + 1e-12; out = {}
    for d in (0, 1):
        l = lengths(dg[d]); l = l[l > 0]; p = l / l.sum() if l.size else l
        out[f'H{d}'] = {'n': int(l.size), 'total': float(l.sum() / rng), 'n_long': int((l > floor * rng).sum()), 'gini': gini(l),
                        'entropy': float(-(p * np.log(p)).sum() / np.log(l.size)) if l.size > 1 else 0.0}
    return out


def persistence_gini(img):
    """Gini coefficient of all H0 and H1 bar lengths: near 0 when all features are alike (noise), large when a
    few features dominate (organised structure)."""
    dg = diagrams(img)
    return gini(np.concatenate([lengths(dg[0]), lengths(dg[1])]))


def betti_curves(img, levels):
    """beta_0 and beta_1 of the superlevel sets {img >= c} for c in levels."""
    dg = diagrams(img); out = []
    for d in (0, 1):
        b, e = (dg[d][:, 0], dg[d][:, 1]) if len(dg[d]) else (np.zeros(0), np.zeros(0))
        out.append(np.array([np.sum((b >= c) & (e < c)) for c in levels]))
    return out[0], out[1]


def bottleneck(img_a, img_b, dim=1):
    """Bottleneck distance between diagrams of two images rescaled to [0, 1]."""
    if gudhi is None:
        return float('nan')
    nz = lambda q: (q - q.min()) / (np.ptp(q) + 1e-12)
    a, b = diagrams(nz(img_a))[dim], diagrams(nz(img_b))[dim]
    return float(gudhi.bottleneck_distance(a[:, ::-1], b[:, ::-1]))


def transition_diagram(frames, n_levels=21):
    """Betti curves of standardised frames over time: arrays beta0[t, level], beta1[t, level] and the levels
    (in units of the field standard deviation)."""
    levels = np.linspace(-2.5, 2.5, n_levels); b0, b1 = [], []
    for f in frames:
        z = (f - f.mean()) / (f.std() + 1e-12); a, b = betti_curves(z, levels); b0.append(a); b1.append(b)
    return np.array(b0), np.array(b1), levels
