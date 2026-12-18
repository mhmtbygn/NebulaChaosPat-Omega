"""Adaptive motif tensor and the full proposed tensor.

Node weight (fixed a priori, no fitted parameter):  w_i(x) = (1/6) sum_f F_f,i(x), with six factors in [0, 1]:
  persistence    share of scales at which the family is present at x
  coherence      structure-tensor coherence at the node scale
  centrality     eigenvector centrality of the node in the motif interaction graph
  straightness   1 / (1 + (kappa rho)^2), kappa the orientation curvature and rho = 2 s the integration scale
  consistency    multiscale orientation consistency
  order          1 - local directional entropy

  adaptive tensor   A_ad   = kappa G_1 * (1/S) sum_i w_i m_i  T_i
  full tensor       A_full = kappa G_1 * (1/S) sum_i w_i m~_i T_i ,   m~ = K_tau m  (motif_graph.lift)

w_i >= 0, m_i >= 0, m~_i >= 0 and T_i PSD, so both tensors are PSD at every pixel (Proposition 2).  Because w is
an average of factors, the tensor splits exactly into one additive part per factor and per family, which is
what the contribution maps of explainability.py display.
"""
import numpy as np
import multiscale_tensor as mt
import motif_graph as mg

FACTORS = ['persistence', 'coherence', 'centrality', 'straightness', 'consistency', 'order']


def factors(nodes, graph):
    n = len(nodes['m']); one = np.ones_like(nodes['m'])
    return {'persistence': np.clip(nodes['persistence'], 0, 1), 'coherence': np.clip(nodes['coh'], 0, 1),
            'centrality': graph['centrality'][:, None, None] * one,
            'straightness': 1.0 / (1.0 + 4.0 * nodes['curv'] ** 2),
            'consistency': np.clip(nodes['consistency'], 0, 1)[None] * one,
            'order': np.clip(1.0 - nodes['dir_entropy'], 0, 1)[None] * one}


def weights(nodes, graph, drop=(), mode='mean'):
    """mode 'mean': arithmetic mean of the factors (the pre-specified weight).  mode 'product': product of the
    factors, which concentrates the tensor on pixels where all factors are high (exploratory variant)."""
    f = factors(nodes, graph)
    use = [k for k in FACTORS if k not in drop]
    if mode == 'product':
        w = np.ones_like(nodes['m'])
        for k in use:
            w = w * f[k]
        return w
    return sum(f[k] for k in use) / len(use)


def adaptive_A(nodes, graph, target=None, exclude=(), drop=(), kind='trace'):
    return mt.assemble(nodes, weights(nodes, graph, drop) * nodes['m'], target, exclude, kind)


def graph_A(nodes, graph, tau=1.0, target=None, exclude=(), kind='trace'):
    return mt.assemble(nodes, mg.lift(nodes, graph, tau), target, exclude, kind)


def full_A(nodes, graph, tau=1.0, target=None, exclude=(), drop=(), kind='trace', fam_w=None, mode='mean'):
    return mt.assemble(nodes, weights(nodes, graph, drop, mode) * mg.lift(nodes, graph, tau), target, exclude, kind, fam_w)


def full_coeff(nodes, graph, tau=1.0):
    return weights(nodes, graph) * mg.lift(nodes, graph, tau)
