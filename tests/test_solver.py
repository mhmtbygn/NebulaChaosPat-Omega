"""Fast unit tests of the solvers (the full validation suite is src/validation_suite.py)."""
import numpy as np
from spectral_solver import NITE
from reference_solver import IMEXCNAB2, RealModeReference
import chaos_analysis as ca

L = 32.0


def smooth(N, seed, kmax=1.2):
    m = NITE(N, L); v = m.to_hat(np.random.default_rng(seed).standard_normal((N, N))) * (m.K2 <= kmax ** 2) * (m.K2 > 0)
    u = m.to_real(m.project(v)); return u / np.abs(u).max()


def tensor(N):
    x = np.arange(N) * 2 * np.pi / N; X, Y = np.meshgrid(x, x)
    return 0.4 + 0.2 * np.cos(X), 0.1 * np.sin(X + Y), 0.3 + 0.1 * np.sin(Y)


def test_hermitian_symmetry_is_exact():
    m = NITE(32, L, gamma=0.5, mu=0.1, eta=0.05, tensor=tensor(32)); v = m.project(m.to_hat(smooth(32, 1)))
    for _ in range(200):
        v = m.step(v)
    assert m.hermitian_defect(v) == 0.0 and max(m.stage_defects(v)) == 0.0
    assert abs(m.to_real(v).mean()) < 1e-13 and m.parseval_defect(v) < 1e-12


def test_unprotected_integration_grows_a_ghost():
    m = NITE(32, L, enforce_hermitian=False); v = m.to_hat(smooth(32, 1))
    v = m.advance(v, 150.0); c = v[:, 0]; g = np.abs(0.5 * (c - np.conj(c[m._neg]))).max()
    assert g > 1e-6 * np.abs(v).max() and np.isfinite(m.to_real(v)).all()


def test_three_integrators_agree():
    N = 16; A = tensor(N); u0 = smooth(N, 2); par = dict(gamma=0.5, mu=0.1, eta=0.05)
    m = NITE(N, L, tensor=A, dt=0.01, **par); v0 = m.project(m.to_hat(u0)); ue = m.to_real(m.advance(v0, 2.0))
    ref = RealModeReference(N, L, tensor=A, **par); ur = ref.to_field(ref.integrate(ref.from_half_spectrum(v0), 2.0)[0])
    cn = IMEXCNAB2(N, L, tensor=A, dt=0.002, **par); uc = cn.to_real(cn.advance(cn.from_real(m.to_real(v0)), 2.0))
    assert np.abs(ue - ur).max() < 1e-8 and np.abs(uc - ur).max() < 1e-4


def test_energy_identity():
    m = NITE(32, L, gamma=0.5, mu=0.1, eta=0.05, tensor=tensor(32)); v = m.advance(m.project(m.to_hat(3 * smooth(32, 3))), 5.0)
    b = m.energy_budget(v); s = sum(float(x) for x in b.values())
    assert abs(s - float(m.mean2(v, m.rhs(v)))) < 1e-12 * sum(abs(float(x)) for x in b.values())


def test_tangent_matches_finite_difference():
    m = NITE(32, L, gamma=0.5, tensor=tensor(32)); v = m.advance(m.initial(None, [1, 2], 0.0, 0.5), 30.0)
    a, _ = ca.lyapunov_tangent(m, v.copy(), [1, 2], 20.0); b, _ = ca.lyapunov_fd(m, v.copy(), [1, 2], 20.0)
    assert np.abs(a.mean(0) - b.mean(0)).max() < 1e-5


def test_absorbing_bound_threshold():
    thr, bound, _ = ca.absorbing_bound(eta=0.01); assert abs(thr - 1 / 64) < 1e-15 and not np.isfinite(bound)
    assert np.isfinite(ca.absorbing_bound(eta=0.0625)[1]) and ca.kaplan_yorke([0.2, 0.1, -0.1, -0.5]) == 3 + 0.2 / 0.5
