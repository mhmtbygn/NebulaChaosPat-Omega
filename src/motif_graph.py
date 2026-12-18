"""Motif interaction graph.  Nodes are (family, scale) pairs; the symmetric weight matrix W is the mean of five
relations in [0, 1] measured on the observation:

  proximity      cosine similarity of Gaussian-blurred node masks
  orientation    alignment of the blurred double-angle orientation fields of the two nodes
  connectivity   histogram intersection of the node pixels over connected skeleton components
  transition     frequency of label i at x and label j at x + 2 s_i e(x) (directional motif transitions)
  consistency    Jaccard overlap of the dilated node masks (same family seen at another scale)

Lift to space.  With the column-stochastic generator G = W D^-1 - I, the heat kernel K_tau = exp(tau G) is
entrywise non-negative with unit column sums.  Memberships are diffused on the graph, m~(x) = K_tau m(x), so
m~_i >= 0 and sum_i m~_i = sum_i m_i; the tensor sum_i m~_i(x) T_i(x) is therefore PSD and the total membership
is conserved.  tau -> 0 returns the uncoupled multiscale tensor.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import expm
import motif_extractor as mx

RELATIONS = ['proximity', 'orientation', 'connectivity', 'transition', 'consistency']


def build(nodes, blur=4.0):
    ms = nodes['ms']; scales = ms['scales']; S = len(scales); n = S * 8
    labs, phis = ms['labels'], ms['phi']
    mask = np.array([(labs[i // 8] == (i % 8) + 1) for i in range(n)])
    cnt = mask.reshape(n, -1).sum(1).astype(float)
    bl = np.array([ndi.gaussian_filter(m.astype(float), blur) for m in mask]).reshape(n, -1)
    zf = np.array([ndi.gaussian_filter(m * np.cos(2 * phis[i // 8]), blur) + 1j * ndi.gaussian_filter(m * np.sin(2 * phis[i // 8]), blur)
                   for i, m in enumerate(mask)]).reshape(n, -1)
    nb = np.sqrt((bl ** 2).sum(1)) + 1e-12; nz = np.sqrt((np.abs(zf) ** 2).sum(1)) + 1e-12
    R = {'proximity': (bl @ bl.T) / np.outer(nb, nb), 'orientation': np.abs(zf @ zf.conj().T) / np.outer(nz, nz)}
    fg = np.zeros(labs[0].shape, bool)
    for l in labs:
        fg |= (l >= 1) & (l <= 6)
    comp, nc = ndi.label(ndi.binary_dilation(fg, structure=np.ones((3, 3), bool)), structure=np.ones((3, 3)))
    H = np.array([np.bincount(comp[m], minlength=nc + 1)[1:] / max(c, 1.0) for m, c in zip(mask, cnt)])
    R['connectivity'] = np.minimum(H[:, None, :], H[None, :, :]).sum(-1)
    T = np.zeros((n, n))
    for si in range(S):
        for sj in range(S):
            c = mx.directional_transitions(labs[si], phis[si], labs[sj], 2 * scales[si])[1:, 1:] / 2.0
            T[si * 8:si * 8 + 8, sj * 8:sj * 8 + 8] = c
    T = T / np.sqrt(np.outer(cnt, cnt) + 1e-12)
    R['transition'] = np.clip((T + T.T) / 2, 0, 1)
    dil = np.array([ndi.binary_dilation(m, structure=np.ones((3, 3), bool)) for m in mask]).reshape(n, -1).astype(float)
    inter = dil @ dil.T; union = dil.sum(1)[:, None] + dil.sum(1)[None, :] - inter
    R['consistency'] = inter / np.maximum(union, 1.0)
    present = cnt > 0
    for k in R:
        R[k] = np.where(np.outer(present, present), R[k], 0.0); np.fill_diagonal(R[k], 0.0)
    W = sum(R[k] for k in RELATIONS) / len(RELATIONS)
    return finish(W, R, cnt)


def finish(W, R=None, cnt=None):
    n = len(W); d = W.sum(1)
    L = np.diag(d) - W
    dm = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
    Lsym = np.eye(n) * (d > 0) - dm[:, None] * W * dm[None, :]
    G = W * np.where(d > 0, 1.0 / np.maximum(d, 1e-300), 0.0)[None, :] - np.diag((d > 0).astype(float))
    ev, vec = np.linalg.eigh(W)
    cen = np.abs(vec[:, -1]); cen = cen / max(cen.max(), 1e-300)
    mu = np.linalg.eigvalsh(L) / max(np.trace(L), 1e-300); mu = mu[mu > 1e-15]
    return {'W': W, 'relations': R, 'count': cnt, 'degree': d, 'L': L, 'L_sym': Lsym, 'generator': G,
            'centrality': cen, 'spectral_entropy': float(-(mu * np.log(mu)).sum() / np.log(max(n - 1, 2))),
            'L_sym_eigenvalues': np.linalg.eigvalsh(Lsym)}


def heat_kernel(graph, tau=1.0):
    return expm(tau * graph['generator'])


def lift(nodes, graph, tau=1.0):
    """Graph-diffused memberships m~ = K_tau m (non-negative, sum over nodes conserved at every pixel)."""
    return np.einsum('ij,jxy->ixy', heat_kernel(graph, tau), nodes['m'])


def family_matrix(graph, S=3):
    """8 x 8 family-level interaction matrix (mean of W over scale pairs)."""
    W = graph['W']; n = len(W)
    return W.reshape(S, 8, S, 8).mean(axis=(0, 2))
