"""Training-free multiscale motif coding of an intensity image.

Nine labels per pixel and scale: 0 background and eight motif families (1 filament, 2 edge, 3 corner, 4 loop,
5 branch, 6 break, 7 directional flow, 8 return-order).  Labels describe image geometry only; they are not
claimed to identify vortices, shocks or plasma flows.  At scale s the structure tensor uses (sigma, rho) =
(s, 2 s), the Hessian ridge filter uses 1.5 s and the return-order probe steps 2 s pixels along the local
orientation; s = 1 is the base scale.

Convention: array axis 0 is y, axis 1 is x; an orientation phi is measured from +x towards +y.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

MOTIFS = ['background', 'filament', 'edge', 'corner', 'loop', 'branch', 'break', 'flow', 'return-order']
FAMILIES = MOTIFS[1:]
N_LABELS = len(MOTIFS)
SCALES = (1.0, 2.0, 4.0)
RING = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def structure_tensor(x, sigma=1.0, rho=2.0):
    """Iso-intensity (filament) orientation phi in [0, pi), coherence in [0, 1], gradient magnitude."""
    xs = ndi.gaussian_filter(x, sigma)
    gy, gx = np.gradient(xs)
    jxx, jxy, jyy = (ndi.gaussian_filter(q, rho) for q in (gx * gx, gx * gy, gy * gy))
    root = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    l1, l2 = (jxx + jyy + root) / 2, (jxx + jyy - root) / 2
    phi = np.mod(0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2, np.pi)
    coh = ((l1 - l2) / (l1 + l2 + 1e-12)) ** 2
    return phi, coh, np.hypot(gx, gy)


def ridge_strength(x, s=1.5):
    hxx = ndi.gaussian_filter(x, s, order=(0, 2)); hyy = ndi.gaussian_filter(x, s, order=(2, 0))
    hxy = ndi.gaussian_filter(x, s, order=(1, 1))
    lmin = (hxx + hyy) / 2 - np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    return np.maximum(-lmin, 0.0) * s * s


def thresholds(x, signal=None, scale=1.0, q_ridge=85, q_grad=85):
    sig = np.ones_like(x, bool) if signal is None or signal.sum() < 16 else signal
    _, _, g = structure_tensor(x, scale, 2 * scale)
    r = ridge_strength(x, 1.5 * scale)
    return {'tau_ridge': float(np.percentile(r[sig], q_ridge)), 'tau_grad': float(np.percentile(g[sig], q_grad)),
            'tau_coh': 0.5, 'eps_return': 0.01, 'hole_area_max': 256 * scale ** 2}


def _shift(a, dy, dx):
    p = np.pad(a, 1, mode='constant')
    return p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]


def label_motifs(x, thr, signal=None, scale=1.0):
    """Pixel-wise motif labels, orientation and coherence at one scale."""
    sig = np.ones_like(x, bool) if signal is None else signal
    phi, coh, g = structure_tensor(x, scale, 2 * scale)
    skel = skeletonize((ridge_strength(x, 1.5 * scale) > thr['tau_ridge']) & sig)
    nb = np.stack([_shift(skel, dy, dx) for dy, dx in RING]).astype(np.int8)
    cn = 0.5 * np.abs(np.diff(np.concatenate([nb, nb[:1]]), axis=0)).sum(0)      # crossing number
    cnt = nb.sum(0)
    ux = np.array([dx for _, dx in RING], float)[:, None, None]; uy = np.array([dy for dy, _ in RING], float)[:, None, None]
    nrm = np.hypot(ux, uy)
    bend = np.hypot((nb * ux / nrm).sum(0), (nb * uy / nrm).sum(0)) / np.maximum(cnt, 1)
    lab = np.zeros(x.shape, np.uint8)
    lab[skel & (cn == 2) & (bend < 0.4)] = 1
    lab[skel & (cn == 2) & (bend >= 0.4)] = 3
    lab[skel & (cn <= 1)] = 6
    lab[skel & (cn >= 3)] = 5
    holes, n = ndi.label(~skel, structure=ndi.generate_binary_structure(2, 1))
    if n:
        area = ndi.sum(np.ones_like(holes), holes, index=np.arange(1, n + 1))
        border = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
        ok = (area <= thr['hole_area_max']) & (area >= 4)
        ok[border[border > 0] - 1] = False
        hole = ok[np.maximum(holes - 1, 0)] & (holes > 0)
        lab[skel & ndi.binary_dilation(hole, structure=np.ones((3, 3), bool)) & np.isin(lab, (1, 3))] = 4
    free = (~skel) & sig
    edge = free & (g > thr['tau_grad']); lab[edge] = 2; free &= ~edge
    flow = free & (coh > thr['tau_coh']); lab[flow] = 7; free &= ~flow
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]].astype(float)
    dx, dy = 2 * scale * np.cos(phi), 2 * scale * np.sin(phi)
    fwd = ndi.map_coordinates(x, [yy + dy, xx + dx], order=1, mode='reflect')
    bwd = ndi.map_coordinates(x, [yy - dy, xx - dx], order=1, mode='reflect')
    e = thr['eps_return']
    lab[free & (((x > fwd + e) & (x > bwd + e)) | ((x < fwd - e) & (x < bwd - e)))] = 8
    return lab, phi, coh


def curvature(phi):
    """|d phi / ds| along the orientation, from the double-angle field z = exp(2 i phi) (1 / pixel)."""
    z = np.exp(2j * phi)
    zy, zx = np.gradient(z)
    return np.abs(np.cos(phi) * zx + np.sin(phi) * zy) / 2.0


def directional_entropy(phi, radius=4, bins=8):
    """Entropy of the local orientation histogram divided by log(bins): 0 one direction, 1 all directions."""
    b = np.minimum((phi / np.pi * bins).astype(int), bins - 1)
    p = np.stack([ndi.uniform_filter((b == k).astype(float), 2 * radius + 1, mode='reflect') for k in range(bins)])
    p = np.clip(p, 1e-12, None); p /= p.sum(0)
    return -(p * np.log(p)).sum(0) / np.log(bins)


def local_fractal_dimension(mask, window=32, sizes=(1, 2, 4, 8)):
    """Local box-counting dimension of a binary set: slope of log N(b) against log(1 / b), where N(b) is the
    number of occupied b-boxes in a window centred on the pixel.  Values lie in [0, 2]."""
    h, w = mask.shape
    hh, ww = h // 8 * 8, w // 8 * 8
    m = mask[:hh, :ww]; logs = []
    for b in sizes:
        ob = m.reshape(hh // b, b, ww // b, b).any(axis=(1, 3)).astype(float)
        cnt = ndi.uniform_filter(ob, max(window // b, 1), mode='reflect') * max(window // b, 1) ** 2
        logs.append(np.log(np.repeat(np.repeat(cnt, b, 0), b, 1) + 1e-3))
    lx = np.log(1.0 / np.array(sizes)); lx = lx - lx.mean()
    d = sum(l * a for l, a in zip(logs, lx)) / (lx ** 2).sum()
    out = np.zeros(mask.shape); out[:hh, :ww] = np.clip(d, 0.0, 2.0)
    return out


def skeleton_connectivity(lab):
    """Size of the 8-connected skeleton component of each skeleton pixel divided by the largest component."""
    sk = (lab >= 1) & (lab <= 6)
    comp, n = ndi.label(sk, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(lab.shape), comp
    size = ndi.sum(sk, comp, index=np.arange(1, n + 1))
    return np.where(sk, size[np.maximum(comp - 1, 0)] / size.max(), 0.0), comp


def extract(x, scales=SCALES, signal=None):
    """Multiscale description of image x (values in [0, 1]).

    Returns a dict with per-scale labels, orientation, coherence and curvature, and the cross-scale maps:
    persistence[s, m]  share of scales at which family m is present within s' pixels (motif persistence),
    consistency        |sum_s c_s exp(2 i phi_s)| / sum_s c_s (multiscale orientation consistency),
    dir_entropy        local directional entropy at the base scale,
    fractal            local box-counting dimension of the union of skeleton and edge pixels,
    connectivity       skeleton component size (base scale), components (labels of those components)."""
    labs, phis, cohs, kaps = [], [], [], []
    for s in scales:
        lab, phi, coh = label_motifs(x, thresholds(x, signal, s), signal, s)
        labs.append(lab); phis.append(phi); cohs.append(coh); kaps.append(curvature(phi))
    labs, phis, cohs, kaps = map(np.array, (labs, phis, cohs, kaps))
    dil = np.zeros((len(scales), N_LABELS) + x.shape)
    for i, s in enumerate(scales):
        r = int(round(s))
        for m in range(1, N_LABELS):
            dil[i, m] = ndi.maximum_filter((labs[i] == m).astype(float), 2 * r + 1)
    pers = np.broadcast_to(dil.mean(0), dil.shape).copy()
    z = (cohs * np.exp(2j * phis)).sum(0)
    conn, comp = skeleton_connectivity(labs[0])
    return {'scales': tuple(scales), 'labels': labs, 'phi': phis, 'coh': cohs, 'curvature': kaps,
            'persistence': pers, 'consistency': np.abs(z) / (cohs.sum(0) + 1e-12),
            'dir_entropy': directional_entropy(phis[0]),
            'fractal': local_fractal_dimension(((labs[0] >= 1) & (labs[0] <= 6)) | (labs[0] == 2)),
            'connectivity': conn, 'components': comp}


def directional_symbols(lab, phi, sectors=4):
    """33 symbols: 0 background, 1 + 4 (label - 1) + orientation sector for motif pixels."""
    sec = np.minimum((phi / np.pi * sectors).astype(int), sectors - 1)
    return np.where(lab > 0, 1 + (lab.astype(int) - 1) * sectors + sec, 0)


def spatial_transitions(lab):
    """Counts C[i, j] of left-to-right and top-to-bottom neighbour pairs."""
    c = np.zeros((N_LABELS, N_LABELS))
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        np.add.at(c, (a.ravel(), b.ravel()), 1)
    return c


def directional_transitions(lab_from, phi, lab_to, step):
    """Counts C[i, j]: label i at x and label j at x + step e(x), e the local orientation (both senses)."""
    yy, xx = np.mgrid[0:lab_from.shape[0], 0:lab_from.shape[1]]
    c = np.zeros((N_LABELS, N_LABELS))
    for sgn in (1, -1):
        y2 = np.clip(np.rint(yy + sgn * step * np.sin(phi)).astype(int), 0, lab_from.shape[0] - 1)
        x2 = np.clip(np.rint(xx + sgn * step * np.cos(phi)).astype(int), 0, lab_from.shape[1] - 1)
        np.add.at(c, (lab_from.ravel(), lab_to[y2, x2].ravel()), 1)
    return c


def label_field(u, lo=1, hi=99, scale=1.0):
    """Motif labels of a simulated field after percentile normalisation to [0, 1]."""
    a, b = np.percentile(u, [lo, hi])
    x = np.clip((u - a) / max(b - a, 1e-12), 0, 1)
    return label_motifs(x, thresholds(x, None, scale), None, scale)
