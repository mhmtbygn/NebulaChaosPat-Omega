"""Cosmic Complexity Index CCI-Omega: disorder times structure beyond the power spectrum.

For a w x w window, nine components in [0, 1] are computed.

Disorder block D (mean of five):
  H_perm   2 x 2 ordinal-pattern (permutation) entropy
  H_ms     the same entropy averaged over coarse-graining factors 1, 2, 4 (multiscale entropy)
  H_graph  von Neumann entropy of the gradient-weighted 16 x 16 pixel graph (graph spectral entropy)
  H_mt     entropy rate of the spatial motif-transition matrix (motif transition complexity)
  F        box-counting dimension of the edge set / 2
Structure block S (mean of four):
  C        structure-tensor coherence over the upper half of gradient magnitudes
  K        share of skeleton pixels in components of at least 12 pixels (connectivity)
  G        Gini coefficient of H0 and H1 persistence (topological persistence concentration)
  Psi      multiscale orientation consistency

Every disorder term and, to a lesser degree, every structure term is non-zero for random fields.  The index is
therefore referred to IAAFT surrogates of the same image, which keep its amplitude distribution and power
spectrum and destroy everything else:

  Delta = max(0, (S - <S>_surr) / (1 - <S>_surr)),      CCI-Omega = D * Delta   in [0, 1].

A Gaussian random field of any spectrum is exchangeable with its surrogates, so its expected Delta is zero by
construction; CCI-Omega is large only when disorder and structure beyond the spectrum are both present.  A high
value marks spatial complexity of an image; it is not evidence of dynamical chaos.
"""
import itertools
import numpy as np
from scipy.linalg import eigvalsh
from scipy import ndimage as ndi
import motif_extractor as mx
import topology_analysis as ta

DISORDER = ['H_perm', 'H_ms', 'H_graph', 'H_mt', 'F']
STRUCTURE = ['C', 'K', 'G', 'Psi']
_PERMS = {p: i for i, p in enumerate(itertools.permutations(range(4)))}
_LUT = np.full(256, -1, int)
for _p, _i in _PERMS.items():
    _LUT[_p[0] * 64 + _p[1] * 16 + _p[2] * 4 + _p[3]] = _i


def entropy_bits(counts):
    p = np.asarray(counts, float); p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def h_perm(w):
    s = np.stack([w[:-1, :-1], w[:-1, 1:], w[1:, :-1], w[1:, 1:]], -1).reshape(-1, 4)
    r = np.argsort(s, axis=1, kind='stable')
    return entropy_bits(np.bincount(_LUT[r[:, 0] * 64 + r[:, 1] * 16 + r[:, 2] * 4 + r[:, 3]], minlength=24)) / np.log2(24)


def h_multiscale(w, factors=(1, 2, 4)):
    out = []
    for f in factors:
        n = w.shape[0] // f * f
        out.append(h_perm(w[:n, :n].reshape(n // f, f, n // f, f).mean(axis=(1, 3))))
    return float(np.mean(out))


def _grid_edges(m):
    idx = np.arange(m * m).reshape(m, m)
    return np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()]), np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])


_EI, _EJ = _grid_edges(16)


def h_graph(w, m=16):
    k = w.shape[0] // m
    d = w[:k * m, :k * m].reshape(m, k, m, k).mean(axis=(1, 3)).ravel()
    wt = np.abs(d[_EI] - d[_EJ])
    if wt.sum() < 1e-12:
        return 0.0
    Lp = np.zeros((m * m, m * m)); Lp[_EI, _EJ] = -wt; Lp[_EJ, _EI] = -wt
    Lp[np.diag_indices(m * m)] = -Lp.sum(1)
    mu = eigvalsh(Lp) / np.trace(Lp); mu = mu[mu > 1e-15]
    return float(-(mu * np.log(mu)).sum() / np.log(m * m - 1))


def h_transition(lab_w):
    """Entropy rate H(j | i) of the neighbour motif-transition matrix divided by log2(9)."""
    c = mx.spatial_transitions(lab_w); tot = c.sum()
    if tot == 0:
        return 0.0
    pi = c.sum(1) / tot; h = 0.0
    for i in range(len(c)):
        if pi[i] > 0:
            h += pi[i] * entropy_bits(c[i])
    return float(h / np.log2(mx.N_LABELS))


def f_box(edge_w):
    n = edge_w.shape[0]; sizes = [s for s in (1, 2, 4, 8) if s <= n // 4]; counts = []
    for s in sizes:
        m = n // s * s
        counts.append(edge_w[:m, :m].reshape(m // s, s, m // s, s).any(axis=(1, 3)).sum())
    counts = np.array(counts, float)
    if (counts == 0).any():
        return 0.0
    return float(np.clip(-np.polyfit(np.log(sizes), np.log(counts), 1)[0] / 2.0, 0.0, 1.0))


def prepare(x, scales=mx.SCALES):
    """Image-level maps needed by the window components."""
    ms = mx.extract(x, scales)
    _, _, g = mx.structure_tensor(x)
    thr = mx.thresholds(x)
    return {'lab': ms['labels'][0], 'coh': ms['coh'][0], 'grad': g, 'edge': g > thr['tau_grad'], 'psi': ms['consistency']}


def window_components(x, prep, y, z, w, min_len=12):
    sl = (slice(y, y + w), slice(z, z + w)); xw = x[sl]; lab = prep['lab'][sl]; g = prep['grad'][sl]
    sk = (lab >= 1) & (lab <= 6)
    if sk.sum():
        comp, n = ndi.label(sk, structure=np.ones((3, 3))); sizes = ndi.sum(sk, comp, index=np.arange(1, n + 1))
        K = float(sizes[sizes >= min_len].sum() / sizes.sum())
    else:
        K = 0.0
    return {'H_perm': h_perm(xw), 'H_ms': h_multiscale(xw), 'H_graph': h_graph(xw), 'H_mt': h_transition(lab), 'F': f_box(prep['edge'][sl]),
            'C': float(prep['coh'][sl][g >= np.median(g)].mean()), 'K': K, 'G': ta.persistence_gini(xw), 'Psi': float(prep['psi'][sl].mean())}


def component_table(x, w=64):
    """Components of all non-overlapping w x w windows: dict name -> array over windows."""
    prep = prepare(x); rows = [window_components(x, prep, y, z, w) for y in range(0, x.shape[0] - w + 1, w) for z in range(0, x.shape[1] - w + 1, w)]
    return {k: np.array([r[k] for r in rows]) for k in DISORDER + STRUCTURE}


def iaaft(x, seed, n_iter=50):
    """2D iterative amplitude-adjusted Fourier transform surrogate: same value distribution, matching power
    spectrum, randomised phases."""
    rng = np.random.default_rng(seed); amp = np.abs(np.fft.fft2(x)); srt = np.sort(x.ravel())
    s = rng.permutation(x.ravel()).reshape(x.shape)
    for _ in range(n_iter):
        f = np.fft.fft2(s); s = np.fft.ifft2(amp * np.exp(1j * np.angle(f))).real
        s = srt[np.argsort(np.argsort(s.ravel()))].reshape(x.shape)
    return s


def phase_randomised(x, seed):
    rng = np.random.default_rng(seed); f = np.fft.fft2(x - x.mean())
    ph = np.angle(np.fft.fft2(rng.standard_normal(x.shape)))
    return np.fft.ifft2(np.abs(f) * np.exp(1j * ph)).real + x.mean()


def cci_omega(x, w=64, n_surr=19, seed=0, structure=STRUCTURE):
    """Image-level CCI-Omega with its parts.  Returns a dict; `windows` holds the window-level index."""
    comp = component_table(x, w)
    surr = [component_table(iaaft(x, seed * 1000 + i), w) for i in range(n_surr)]
    D = np.mean([comp[k] for k in DISORDER], axis=0)
    S = np.mean([comp[k] for k in structure], axis=0)
    Ss = np.array([np.mean([c[k] for k in structure], axis=0) for c in surr])          # (n_surr, windows)
    base = Ss.mean(0)
    delta = np.maximum(0.0, (S - base) / np.maximum(1.0 - base, 1e-12))
    s_img, ss_img = S.mean(), Ss.mean(1)
    return {'cci_omega': float(np.mean(D * delta)), 'disorder': float(D.mean()), 'structure': float(s_img), 'structure_surrogate_mean': float(ss_img.mean()),
            'delta': float(delta.mean()), 'z': float((s_img - ss_img.mean()) / (ss_img.std(ddof=1) + 1e-12)),
            'rank_p': float((1 + np.sum(ss_img >= s_img)) / (n_surr + 1)), 'cci_product_no_surrogate': float(np.mean(D * S)),
            'components': {k: float(v.mean()) for k, v in comp.items()}, 'surrogate_components': {k: float(np.mean([c[k].mean() for c in surr])) for k in comp},
            'windows': (D * delta).tolist(), '_comp': comp, '_surr': surr}


def ablation(res, subsets):
    """CCI-Omega recomputed with alternative structure blocks from the stored window components."""
    comp, surr = res['_comp'], res['_surr']; D = np.mean([comp[k] for k in DISORDER], axis=0); out = {}
    for name, keys in subsets.items():
        S = np.mean([comp[k] for k in keys], axis=0); base = np.mean([np.mean([c[k] for k in keys], axis=0) for c in surr], axis=0)
        out[name] = float(np.mean(D * np.maximum(0.0, (S - base) / np.maximum(1.0 - base, 1e-12))))
    return out


# ------------------------------------------------------------------ control images
def spectral_noise(n, beta, seed):
    """Gaussian field with power spectrum 1 / k^beta (beta = 0 white, 1 pink, 2 Brownian), scaled to [0, 1]."""
    rng = np.random.default_rng(seed); k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))); k[0, 0] = 1.0
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) / k ** (beta / 2)).real
    return (x - x.min()) / np.ptp(x)


def gaussian_random_field(n, corr, seed):
    x = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), corr, mode='wrap')
    return (x - x.min()) / np.ptp(x)


def periodic_texture(n, seed):
    rng = np.random.default_rng(seed); y, x = np.mgrid[0:n, 0:n]; out = 0.0
    for _ in range(2):
        th = rng.uniform(0, np.pi); lam = rng.uniform(12, 24); out = out + np.cos(2 * np.pi * (x * np.cos(th) + y * np.sin(th)) / lam + rng.uniform(0, 2 * np.pi))
    return (out - out.min()) / np.ptp(out)


def filament_network(n, seed, n_fil=40):
    """Random curved filaments (persistent random walks) on a dark background with weak noise."""
    rng = np.random.default_rng(seed); img = np.zeros((n, n))
    for _ in range(n_fil):
        p = rng.uniform(0, n, 2); th = rng.uniform(0, 2 * np.pi); br = rng.uniform(0.4, 1.0)
        for _ in range(int(rng.uniform(n / 2, 1.5 * n))):
            th += rng.normal(0, 0.08); p = p + np.array([np.cos(th), np.sin(th)])
            if not (0 <= p[0] < n and 0 <= p[1] < n):
                break
            img[int(p[1]), int(p[0])] = max(img[int(p[1]), int(p[0])], br)
    img = ndi.gaussian_filter(img, 1.2) ; img = img / img.max() + 0.02 * rng.standard_normal((n, n))
    return np.clip((img - img.min()) / np.ptp(img), 0, 1)
