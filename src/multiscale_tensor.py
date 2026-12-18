"""Observation tensors on the simulation grid: structure tensor, single-scale motif tensor (M8), multiscale motif
tensor, and the control tensors.  A tensor is a tuple (Axx, Axy, Ayy) of N x N arrays.

Family operators (geometric statements, not plasma velocities), e = (cos phi, sin phi), n = (-sin phi, cos phi):
  filament, edge   e e^T      transport along the structure
  corner, loop, branch   I/2  multidirectional coupling
  break            0          transport switched off
  flow             c e e^T    coherence-weighted orientation of diffuse texture
  return-order     n n^T      transverse coupling where the intensity order reverses along e
Every operator is PSD; non-negative combinations and non-negative smoothing keep the tensor PSD.
"""
import numpy as np
import cv2
from scipy import ndimage as ndi
import motif_extractor as mx

FAMILIES = mx.FAMILIES


def resample(x, n):
    return cv2.resize(np.asarray(x, np.float32), (n, n), interpolation=cv2.INTER_AREA).astype(np.float64)


def operators(phi, coh):
    c, s = np.cos(phi), np.sin(phi)
    ee = (c * c, c * s, s * s); nn = (s * s, -c * s, c * c)
    iso = (0.5 * np.ones_like(phi), np.zeros_like(phi), 0.5 * np.ones_like(phi))
    zero = (np.zeros_like(phi),) * 3
    return {'filament': ee, 'edge': ee, 'corner': iso, 'loop': iso, 'branch': iso, 'break': zero,
            'flow': (coh * c * c, coh * c * s, coh * s * s), 'return-order': nn}


def smooth(A, sigma=1.0):
    return tuple(ndi.gaussian_filter(t, sigma, mode='wrap') for t in A)


def eigs(A):
    axx, axy, ayy = A
    r = np.sqrt(((axx - ayy) / 2) ** 2 + axy ** 2)
    return (axx + ayy) / 2 + r, (axx + ayy) / 2 - r


def norm_mean(A, kind='trace'):
    l1, l2 = eigs(A)
    return float(np.mean({'trace': l1 + l2, 'frobenius': np.sqrt(l1 ** 2 + l2 ** 2), 'spectral': l1}[kind]))


def rescale(A, target, kind='trace'):
    f = target / max(norm_mean(A, kind), 1e-12)
    return tuple(f * t for t in A)


def is_psd(A, tol=1e-12):
    return bool(eigs(A)[1].min() >= -tol)


def principal(A):
    """Orientation of the principal axis and anisotropy (l1 - l2) of a tensor field."""
    axx, axy, ayy = A
    return np.mod(0.5 * np.arctan2(2 * axy, axx - ayy), np.pi), 2 * np.sqrt(((axx - ayy) / 2) ** 2 + axy ** 2)


# ------------------------------------------------------------------ baseline tensors
def structure_tensor_A(roi_grid):
    phi, coh, _ = mx.structure_tensor(roi_grid)
    c, s = np.cos(phi), np.sin(phi)
    return smooth((coh * c * c, coh * c * s, coh * s * s)), phi, coh


def m8_tensor(roi_native, labels_native, N, weights=None, exclude=(), target=None):
    """Single-scale motif tensor: G_1 * sum_m w_m M_m T_m with labels subsampled to the N grid."""
    roi = resample(roi_native, N)
    phi, coh, _ = mx.structure_tensor(roi)
    step = labels_native.shape[0] // N
    lab = labels_native[::step, ::step][:N, :N]
    ops = operators(phi, coh)
    A = [np.zeros((N, N)) for _ in range(3)]
    for k, f in enumerate(FAMILIES, start=1):
        if f in exclude:
            continue
        w = 1.0 if weights is None else weights[f]
        for i in range(3):
            A[i] += w * (lab == k) * ops[f][i]
    A = smooth(tuple(A))
    return (rescale(A, target) if target is not None else A), lab


# ------------------------------------------------------------------ multiscale nodes
def build_nodes(roi_native, N, scales=mx.SCALES, signal=None):
    """Graph nodes i = (family m, scale s).  For each node, on the N grid:
    m[i]  soft membership (area average of the native indicator), T[i] operator field (area average of the
    native operator, PSD), and the explanatory maps used by the adaptive weights."""
    ms = mx.extract(roi_native, scales, signal)
    S = len(scales); n = S * 8
    m = np.zeros((n, N, N)); T = np.zeros((n, 3, N, N))
    coh = np.zeros((n, N, N)); kap = np.zeros((n, N, N)); pers = np.zeros((n, N, N))
    fam, sc = [], []
    for si in range(S):
        ops = operators(ms['phi'][si], ms['coh'][si])
        for k, f in enumerate(FAMILIES, start=1):
            i = si * 8 + k - 1
            m[i] = resample((ms['labels'][si] == k).astype(float), N)
            for j in range(3):
                T[i, j] = resample(ops[f][j], N)
            coh[i] = resample(ms['coh'][si], N); kap[i] = resample(ms['curvature'][si] * scales[si], N)
            pers[i] = resample(ms['persistence'][si, k], N)
            fam.append(f); sc.append(scales[si])
    g = lambda q: resample(q, N)
    return {'m': m, 'T': T, 'family': fam, 'scale': sc, 'coh': coh, 'curv': kap, 'persistence': pers,
            'consistency': g(ms['consistency']), 'dir_entropy': g(ms['dir_entropy']), 'fractal': g(ms['fractal']),
            'connectivity': g(ms['connectivity']), 'ms': ms}


def assemble(nodes, coeff=None, target=None, exclude=(), kind='trace', fam_w=None):
    """A = G_1 * (1/S) sum_i coeff_i(x) T_i(x); coeff defaults to the memberships m_i (multiscale tensor).
    `exclude` removes whole families (leave-one-motif-out); `fam_w` multiplies families by constant weights."""
    c = nodes['m'] if coeff is None else coeff
    keep = np.array([0.0 if f in exclude else (1.0 if fam_w is None else fam_w.get(f, 1.0)) for f in nodes['family']], float)
    S = len(set(nodes['scale']))
    A = tuple(np.einsum('i,ixy,ixy->xy', keep, c, nodes['T'][:, j]) / S for j in range(3))
    A = smooth(A)
    return rescale(A, target, kind) if target is not None else A


def node_contributions(nodes, coeff=None):
    """Smoothed per-family tensor fields A_m with sum_m A_m = assemble(...) before rescaling."""
    c = nodes['m'] if coeff is None else coeff
    S = len(set(nodes['scale'])); out = {}
    for f in FAMILIES:
        sel = np.array([g == f for g in nodes['family']], float)
        out[f] = smooth(tuple(np.einsum('i,ixy,ixy->xy', sel, c, nodes['T'][:, j]) / S for j in range(3)))
    return out


# ------------------------------------------------------------------ controls
def isotropic_A(N, target):
    return (np.full((N, N), target / 2), np.zeros((N, N)), np.full((N, N), target / 2))


def constant_A(A):
    """Spatial mean of a tensor: the constant anisotropic Kuramoto-Sivashinsky control."""
    return tuple(np.full_like(t, t.mean()) for t in A)


def random_A(N, target, seed):
    rng = np.random.default_rng(seed)
    phi = rng.random((N, N)) * np.pi; c = rng.random((N, N))
    return rescale(smooth((c * np.cos(phi) ** 2, c * np.cos(phi) * np.sin(phi), c * np.sin(phi) ** 2)), target)


def shuffled_A(A, seed, block=8):
    """Block permutation: local tensor statistics are kept, the spatial arrangement is destroyed."""
    N = A[0].shape[0]; nb = N // block
    perm = np.random.default_rng(seed).permutation(nb * nb)

    def sh(t):
        b = t.reshape(nb, block, nb, block).transpose(0, 2, 1, 3).reshape(nb * nb, block, block)[perm]
        return b.reshape(nb, nb, block, block).transpose(0, 2, 1, 3).reshape(N, N)
    return tuple(sh(t) for t in A)


def phase_randomised_A(A, seed, target=None):
    """Surrogate with the power spectra of the trace t and of the deviator q = (Axx - Ayy)/2 + i Axy but random
    Fourier phases (one phase field for t, one for q).  t is rank-remapped to its original values (so t >= 0)
    and |q| is clipped to t/2, which is exactly the PSD condition."""
    axx, axy, ayy = A; rng = np.random.default_rng(seed)
    t = axx + ayy; q = (axx - ayy) / 2 + 1j * axy
    ph = np.exp(2j * np.pi * rng.random(t.shape))
    ts = np.fft.ifft2(np.fft.fft2(t - t.mean()) * ph).real
    ts = np.sort(t.ravel())[np.argsort(np.argsort(ts.ravel()))].reshape(t.shape)
    qs = np.fft.ifft2(np.fft.fft2(q) * np.exp(2j * np.pi * rng.random(t.shape)))
    qs = qs * np.minimum(1.0, (ts / 2) / (np.abs(qs) + 1e-300))
    B = (ts / 2 + qs.real, qs.imag, ts / 2 - qs.real)
    return rescale(B, target) if target is not None else B
