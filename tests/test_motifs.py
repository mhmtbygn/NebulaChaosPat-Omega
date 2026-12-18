"""Unit tests of the motif coding, the graph lift, the tensors, the topology and the statistics."""
import numpy as np
import motif_extractor as mx, multiscale_tensor as mt, motif_graph as mg, adaptive_tensor as at, topology_analysis as ta, statistical_analysis as sa, explainability as ex
import complexity_index as cc


def image(n=128, seed=0):
    return cc.filament_network(n, seed, 25)


def test_orientation_convention():
    y, x = np.mgrid[0:64, 0:64].astype(float)
    for ang in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        img = np.sin(0.5 * (-np.sin(ang) * x + np.cos(ang) * y))          # stripes running along angle `ang`
        phi, coh, _ = mx.structure_tensor(img)
        d = np.abs(np.angle(np.exp(2j * (phi[20:44, 20:44] - ang)))) / 2
        assert d.max() < 0.02 and coh[20:44, 20:44].min() > 0.95


def test_tensors_are_psd_and_trace_matched():
    roi = image(); nodes = mt.build_nodes(roi, 64); graph = mg.build(nodes); K = mg.heat_kernel(graph, 1.0)
    assert K.min() >= -1e-14 and np.abs(K.sum(0) - 1).max() < 1e-12
    assert np.abs(mg.lift(nodes, graph, 1.0).sum(0) - nodes['m'].sum(0)).max() < 1e-10
    for A in (mt.assemble(nodes, None, 0.3), at.graph_A(nodes, graph, 1.0, 0.3), at.adaptive_A(nodes, graph, 0.3), at.full_A(nodes, graph, 1.0, 0.3),
              mt.phase_randomised_A(at.full_A(nodes, graph, 1.0, 0.3), 1, 0.3), mt.shuffled_A(at.full_A(nodes, graph, 1.0, 0.3), 1)):
        assert mt.is_psd(A) and abs(mt.norm_mean(A) - 0.3) < 1e-10
    parts = mt.node_contributions(nodes, at.full_coeff(nodes, graph)); tot = mt.assemble(nodes, at.full_coeff(nodes, graph))
    assert np.abs(sum(p[0] for p in parts.values()) - tot[0]).max() < 1e-12


def test_union_find_matches_gudhi():
    img = image(48, 3); bars, pm = ta.superlevel_h0(img); d = ta.diagrams(img)[0]
    a = np.sort(ta.lengths(bars)); b = np.sort(ta.lengths(d)); n = min(len(a), len(b))
    assert np.abs(a[-n:] - b[-n:]).max() < 1e-12 and pm.shape == img.shape


def test_matched_controls_have_no_overlap():
    rng = np.random.default_rng(0); reg = np.zeros((64, 64), bool); reg[10:20, 10:30] = True; A = mt.random_A(64, 0.3, 1); ref = {'coh': rng.random((64, 64))}
    for kind in ex.CONTROL_KINDS:
        c = ex.matched_control(reg, kind, rng, A=A, ref=ref); assert not (c & reg).any() and c.sum() > 0


def test_statistics():
    assert np.allclose(sa.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert sa.rank_biserial([1, 2, 3]) == 1.0 and sa.rank_biserial([1, -1]) == 0.0 and sa.cliffs_delta([2, 3], [0, 1]) == 1.0


def test_cci_is_near_zero_for_noise():
    assert cc.cci_omega(cc.spectral_noise(128, 1, 4), 64, 5, 0)['cci_omega'] < 0.05


def test_aligned_anisotropy_bound():
    """Proposition 7: alpha <c> <= sqrt(<c^2>) sqrt(<||A||_F^2>) for PSD fields, with equality for A = c e e^T."""
    rng = np.random.default_rng(0); n = 32; phi = rng.uniform(0, np.pi, (n, n)); c = rng.uniform(0, 1, (n, n))
    def eff(A):
        al = np.sum(c * ((A[0] - A[2]) * np.cos(2 * phi) + 2 * A[1] * np.sin(2 * phi))) / np.sum(c)
        return al * c.mean() / np.sqrt(np.mean(c ** 2) * np.mean(A[0] ** 2 + 2 * A[1] ** 2 + A[2] ** 2))
    ex, ey = np.cos(phi), np.sin(phi); best = (c * ex * ex, c * ex * ey, c * ey * ey)
    assert abs(eff(best) - 1.0) < 1e-12
    for _ in range(200):
        th = rng.uniform(0, np.pi, (n, n)); l1 = rng.uniform(0, 2, (n, n)); l2 = rng.uniform(0, 1, (n, n)) * l1
        cx, sx = np.cos(th), np.sin(th); A = (l1 * cx * cx + l2 * sx * sx, (l1 - l2) * cx * sx, l1 * sx * sx + l2 * cx * cx)
        assert eff(A) <= 1.0 + 1e-12


def test_shapley_efficiency_and_interaction():
    """Exact Shapley values of an additive game with one pairwise term: efficiency, symmetry and the interaction index."""
    import analysis_extra as ax
    w = np.array([0.3, -0.1, 0.2, 0.05]); n = 4; vals = np.zeros((2 ** n, 3))
    for m in range(2 ** n):
        vals[m] = sum(w[i] for i in range(n) if m >> i & 1) + (0.08 if (m & 1 and m & 4) else 0.0)
    phi, I = ax.shapley(vals, n)
    assert np.allclose(phi.sum(0), vals[-1] - vals[0])
    assert np.allclose(phi[:, 0], w + np.array([0.04, 0.0, 0.04, 0.0]))
    assert np.isclose(I[0, 2, 0], 0.08) and np.allclose(I[0, 1], 0.0) and np.allclose(I[1, 3], 0.0)


def test_random_intercept_and_hierarchical_bootstrap():
    import analysis_extra as ax
    rng = np.random.default_rng(1); D = 0.03 + rng.normal(0, 0.02, (11, 1)) + rng.normal(0, 0.01, (11, 10))
    r = ax.random_intercept(D)
    assert abs(r['mean'] - D.mean()) < 1e-12 and r['ci_lo'] < r['mean'] < r['ci_hi'] and 0.5 < r['icc'] < 1.0
    h = ax.hierarchical_bootstrap({'a': list(D[:6]), 'b': list(D[6:9]), 'c': list(D[9:])}, n=500)
    assert h['ci_lo'] < h['mean'] < h['ci_hi']


def test_upsample_and_spectral_transfer():
    """Node-aligned bilinear upsampling keeps the coarse nodes; pad and truncate of half spectra are inverse to each other."""
    import experiments_extra as X, scipy.fft as sfft
    rng = np.random.default_rng(2); x = rng.random((64, 64)); u = X.upsample(x, 128)
    assert np.abs(u[::2, ::2] - x).max() < 1e-12 and u.min() >= x.min() - 1e-12 and u.max() <= x.max() + 1e-12
    v = sfft.rfft2(x); v[32, :] = 0; v[:, 32] = 0
    assert np.abs(X.truncate(X.pad(v, 128), 64) - v).max() < 1e-10
    assert np.abs(sfft.irfft2(X.pad(v, 128), s=(128, 128))[::2, ::2] - sfft.irfft2(v, s=(64, 64))).max() < 1e-12
