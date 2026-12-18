"""Numerical validation of the solvers.  Tolerances are read from config.yaml (fixed beforehand).  Every test
returns {'id', 'name', 'metrics', 'tolerance', 'pass'}; the experiments are run only if all mandatory tests pass.

    python src/validation_suite.py            # all tests
    python src/validation_suite.py quick      # skips the long runs V13 and V14b
"""
import sys, json, time, pathlib
import numpy as np, yaml
from scipy.sparse.linalg import LinearOperator, eigsh
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from spectral_solver import NITE
from reference_solver import IMEXCNAB2, RealModeReference
import chaos_analysis as ca, multiscale_tensor as mt, observation as ob, adaptive_tensor as at, motif_graph as mg

CFG = yaml.safe_load(open(ROOT / 'config.yaml'))
TOL = CFG['validation_tolerances']
L = 32.0
RES = []


def record(tid, name, metrics, tol, ok):
    RES.append({'id': tid, 'name': name, 'metrics': metrics, 'tolerance': tol, 'pass': bool(ok)})
    print(f"{tid} {'PASS' if ok else 'FAIL'}  {name}  {json.dumps(metrics, default=float)[:230]}", flush=True)


def band_field(N, seed, kmax=1.5, amp=1.0):
    """Smooth random real field with modes |k| <= kmax."""
    m = NITE(N, L)
    v = m.to_hat(np.random.default_rng(seed).standard_normal((N, N))) * (m.K2 <= kmax ** 2) * (m.K2 > 0)
    u = m.to_real(m.project(v)); return amp * u / np.abs(u).max()


def smooth_tensor(N):
    x = np.arange(N) * (2 * np.pi / N); X, Y = np.meshgrid(x, x)
    return 0.4 + 0.2 * np.cos(X), 0.1 * np.sin(X + Y), 0.3 + 0.1 * np.sin(Y)


def context():
    x, lab = ob.load_crab(); r, c = CFG['observation']['development_roi']
    roi = x[r:r + 128, c:c + 128]; roi64 = mt.resample(roi, 64)
    ST, _, _ = mt.structure_tensor_A(roi64); tr = mt.norm_mean(ST)
    M8, _ = mt.m8_tensor(roi, lab[r:r + 128, c:c + 128], 64, target=tr)
    nodes = mt.build_nodes(roi, 64); graph = mg.build(nodes)
    return {'roi': roi, 'roi64': roi64, 'ST': ST, 'M8': M8, 'trace': tr, 'nodes': nodes, 'graph': graph,
            'FULL': at.full_A(nodes, graph, 1.0, tr), 'MS': mt.assemble(nodes, None, tr),
            'GR': at.graph_A(nodes, graph, 1.0, tr), 'AD': at.adaptive_A(nodes, graph, tr)}


# ---------------------------------------------------------------------------------------------- tests
def v01_differentiation():
    N = 64; m = NITE(N, L); x = np.arange(N) * (L / N); X, Y = np.meshgrid(x, x); err = 0.0
    for nx, ny in ((1, 0), (0, 1), (3, -2), (7, 5), (21, 21), (0, 21)):
        kx, ky = 2 * np.pi * nx / L, 2 * np.pi * ny / L
        u = np.sin(kx * X + ky * Y + 0.3); ux, uy = m.grad(m.to_hat(u)); c = np.cos(kx * X + ky * Y + 0.3)
        err = max(err, np.abs(ux - kx * c).max() / max(abs(kx), 1), np.abs(uy - ky * c).max() / max(abs(ky), 1))
        lap = m.to_real(-m.K2 * m.to_hat(u)); err = max(err, np.abs(lap + (kx ** 2 + ky ** 2) * u).max() / (kx ** 2 + ky ** 2))
    record('V01', 'Fourier differentiation (both axes, Laplacian, band edge)', {'max_error': err}, TOL['V01_fourier_differentiation'], err < TOL['V01_fourier_differentiation'])


def v02_hermitian(ctx):
    m = NITE(64, L, gamma=0.5, mu=0.1, eta=0.05, tensor=ctx['ST'])
    v = m.initial(ctx['roi64'], [1]); d0 = m.hermitian_defect(v); worst = d0
    for i in range(2000):
        if i % 100 == 0:
            worst = max([worst] + m.stage_defects(v))
        v = m.step(v); worst = max(worst, m.hermitian_defect(v))
    mon = m.monitor(v)
    ok = worst <= TOL['V02_hermitian_defect'] and mon['nyquist_max'] == 0 and mon['out_of_band_max'] == 0
    record('V02', 'Hermitian symmetry at the initial state, the ETDRK4 stages and every step (2000 steps)',
           {'initial': d0, 'worst': worst, 'nyquist_max': mon['nyquist_max'], 'out_of_band_max': mon['out_of_band_max']}, TOL['V02_hermitian_defect'], ok)
    return v, m


def v03_parseval(v, m):
    d = m.parseval_defect(v)
    u = m.to_real(v); e1 = 0.5 * np.mean((u - u.mean()) ** 2); e2 = float(m.energy(v)[0])
    record('V03', 'Parseval identity and physical against Fourier energy', {'parseval_defect': d, 'energy_rel_diff': abs(e1 - e2) / e1},
           TOL['V03_parseval'], d < TOL['V03_parseval'] and abs(e1 - e2) / e1 < TOL['V03_parseval'])


def v04_mean(ctx):
    m = NITE(64, L, gamma=0.5, mu=0.1, eta=0.05, tensor=ctx['FULL']); v = m.initial(ctx['roi64'], [2]); worst = 0.0
    for i in range(4000):
        v = m.step(v)
        if i % 200 == 0:
            worst = max(worst, abs(m.to_real(v).mean()))
    c = IMEXCNAB2(64, L, gamma=0.5, mu=0.1, eta=0.05, tensor=ctx['FULL'], dt=0.01)
    w = c.advance(c.from_real(m.to_real(m.initial(ctx['roi64'], [2]))[0]), 20.0); mc = abs(c.to_real(w).mean())
    record('V04', 'Mean conservation (ETDRK4, T = 200; IMEX-CNAB2, T = 20)', {'etdrk4_max_mean': worst, 'cnab2_mean': mc, 'cnab2_max_imag_rel': c.max_imag},
           TOL['V04_mean_drift'], worst < TOL['V04_mean_drift'] and mc < TOL['V04_mean_drift'])


def v05_energy(ctx):
    h = 0.005; m = NITE(64, L, gamma=0.5, mu=0.1, eta=0.05, tensor=ctx['FULL'], dt=h)
    v = m.advance(m.initial(ctx['roi64'], [3]), 20.0); E = [float(m.energy(v)[0])]; mid = None
    for i in range(4):
        v = m.step(v); E.append(float(m.energy(v)[0]))
        if i == 1:
            mid = v
    b = {k: float(np.atleast_1d(x)[0]) for k, x in m.energy_budget(mid).items()}
    s = sum(b.values()); scale = sum(abs(x) for x in b.values())
    ident = abs(s - float(m.mean2(mid, m.rhs(mid))[0])) / scale
    fd = (-E[4] + 8 * E[3] - 8 * E[1] + E[0]) / (12 * h); dfd = abs(fd - s) / scale
    record('V05', 'Energy balance: budget terms against <u u_t> and against dE/dt', {'identity_rel': ident, 'time_derivative_rel': dfd, 'terms': b},
           [TOL['V05_energy_identity'], TOL['V05_energy_time_derivative']], ident < TOL['V05_energy_identity'] and dfd < TOL['V05_energy_time_derivative'])


def v06_diffusion():
    N = 64; A = (0.8, 0.3, 0.4); g = 1.0; x = np.arange(N) * (L / N); X, Y = np.meshgrid(x, x)
    T = tuple(np.full((N, N), a) for a in A)
    m = NITE(N, L, a=0.0, b=0.0, lam=0.0, gamma=g, tensor=T, dt=0.01)
    kx, ky = 2 * np.pi * 2 / L, 2 * np.pi * 3 / L
    v = m.advance(m.to_hat(np.cos(kx * X + ky * Y)), 5.0)
    exact = np.exp(-g * (A[0] * kx ** 2 + 2 * A[1] * kx * ky + A[2] * ky ** 2) * 5.0) * np.cos(kx * X + ky * Y)
    e1 = np.abs(m.to_real(v) - exact).max() / np.abs(exact).max()
    s0 = 1.5; G = np.exp(-((X - 16) ** 2 + (Y - 16) ** 2) / (2 * s0 ** 2))
    u = m.to_real(m.advance(m.project(m.to_hat(G)), 2.0)); w = u / u.sum()
    cx, cy = (w * X).sum(), (w * Y).sum()
    cov = np.array([(w * (X - cx) ** 2).sum(), (w * (X - cx) * (Y - cy)).sum(), (w * (Y - cy) ** 2).sum()])
    ex = np.array([s0 ** 2 + 2 * g * A[0] * 2, 2 * g * A[1] * 2, s0 ** 2 + 2 * g * A[2] * 2]); e2 = np.abs(cov - ex).max() / ex.max()
    record('V06', 'Anisotropic diffusion: mode decay and Gaussian covariance Sigma0 + 2 gamma A t', {'mode_rel_error': e1, 'covariance_rel_error': e2},
           [TOL['V06_anisotropic_diffusion_mode'], TOL['V06_anisotropic_diffusion_covariance']],
           e1 < TOL['V06_anisotropic_diffusion_mode'] and e2 < TOL['V06_anisotropic_diffusion_covariance'])


def v07_dispersion():
    N = 64; A = (0.5, 0.2, 0.3); g, mu = 0.5, 0.1; x = np.arange(N) * (L / N); X, Y = np.meshgrid(x, x)
    m = NITE(N, L, gamma=g, mu=mu, tensor=tuple(np.full((N, N), a) for a in A), dt=0.01); worst = 0.0; rows = []
    for nx, ny in ((3, 0), (0, 4), (2, 3), (5, -4)):
        kx, ky = 2 * np.pi * nx / L, 2 * np.pi * ny / L
        v0 = m.to_hat(1e-8 * np.cos(kx * X + ky * Y)); v1 = m.advance(v0, 5.0)
        fit = np.log(np.abs(v1[ny % N, nx]) / np.abs(v0[ny % N, nx])) / 5.0
        k2 = kx ** 2 + ky ** 2; ex = k2 - k2 ** 2 - g * (A[0] * kx ** 2 + 2 * A[1] * kx * ky + A[2] * ky ** 2) - mu
        worst = max(worst, abs(fit - ex)); rows.append([nx, ny, float(ex), float(fit)])
    record('V07', 'Constant-tensor dispersion relation at four modes', {'max_abs_error': worst, 'modes': rows}, TOL['V07_dispersion_relation'], worst < TOL['V07_dispersion_relation'])


def band_basis(m):
    """Orthonormal real Fourier basis of the mean-free Galerkin band: sqrt(2) cos(k.x), sqrt(2) sin(k.x)."""
    N = m.N; ny = np.fft.fftfreq(N, 1 / N).astype(int)
    idx = [(iy, ix) for ix in range(0, m.Kcut + 1) for iy in range(N) if abs(ny[iy]) <= m.Kcut and (ix > 0 or ny[iy] > 0)]
    V = np.zeros((2 * len(idx), N, N // 2 + 1), complex)
    for j, (iy, ix) in enumerate(idx):
        V[2 * j, iy, ix] = N * N / np.sqrt(2); V[2 * j + 1, iy, ix] = -1j * N * N / np.sqrt(2)
        if ix == 0:
            V[2 * j, (-iy) % N, 0] = N * N / np.sqrt(2); V[2 * j + 1, (-iy) % N, 0] = 1j * N * N / np.sqrt(2)
    return V


def operator_spectrum(A, gamma=0.5, mu=0.0, N=64):
    """All eigenvalues of the discrete linear operator from its dense matrix in the real Fourier basis."""
    m = NITE(N, L, gamma=gamma, mu=mu, tensor=A); V = band_basis(m); n = len(V)
    B = m.to_real(V).reshape(n, -1); LB = m.to_real(m.linear_operator(V)).reshape(n, -1)
    M = B @ LB.T / (N * N)
    sym = float(np.abs(M - M.T).max() / np.abs(M).max()); ev = np.linalg.eigvalsh((M + M.T) / 2)
    l1, l2 = mt.eigs(A); k2 = m.K2[(m.mask > 0) & (m.K2 > 0)]
    lo = float(np.max(k2 - k2 ** 2 - gamma * l1.max() * k2) - mu); hi = float(np.max(k2 - k2 ** 2 - gamma * max(l2.min(), 0.0) * k2) - mu)
    ux, uy = m.grad(V[: 64]); diss = -float(np.mean(A[0] * ux * ux + 2 * A[1] * ux * uy + A[2] * uy * uy, axis=(-2, -1)).max())
    return {'lambda_max': float(ev.max()), 'lower': lo, 'upper': hi, 'a_min': float(l2.min()), 'a_max': float(l1.max()), 'symmetry_defect': sym,
            'tensor_quadratic_form': diss, 'n_modes': n, 'n_unstable': int((ev > 0).sum()), 'orthonormality_defect': float(np.abs(B @ B.T / (N * N) - np.eye(n)).max())}


def v08_spectral_bound(ctx):
    out = {}; ok = True
    for name in ('ST', 'M8', 'MS', 'GR', 'AD', 'FULL'):
        r = operator_spectrum(ctx[name]); out[name] = r
        ok &= (r['lower'] - TOL['V08_bound_slack'] <= r['lambda_max'] <= r['upper'] + TOL['V08_bound_slack']) and r['symmetry_defect'] < TOL['V08_operator_symmetry'] and r['tensor_quadratic_form'] <= 0
    record('V08', 'Variable-tensor spectral bound, operator symmetry and dissipativity of the tensor term', out, [TOL['V08_bound_slack'], TOL['V08_operator_symmetry']], ok)


def manufactured(par):
    """Exact solution u* = 0.6 exp(cos(X - 0.3 t)) sin(Y + 0.2 t) of the full equation with forcing (sympy)."""
    import sympy as sp
    x, y, t = sp.symbols('x y t'); q = 2 * sp.pi / L; X, Y = q * x, q * y
    u = sp.Rational(6, 10) * sp.exp(sp.cos(X - sp.Rational(3, 10) * t)) * sp.sin(Y + sp.Rational(2, 10) * t)
    axx, axy, ayy = sp.Rational(4, 10) + sp.Rational(2, 10) * sp.cos(X), sp.Rational(1, 10) * sp.sin(X + Y), sp.Rational(3, 10) + sp.Rational(1, 10) * sp.sin(Y)
    ux, uy = sp.diff(u, x), sp.diff(u, y); lap = sp.diff(u, x, 2) + sp.diff(u, y, 2)
    rhs = (-lap - (sp.diff(lap, x, 2) + sp.diff(lap, y, 2)) - sp.Rational(1, 2) * (ux ** 2 + uy ** 2)
           + par['gamma'] * (sp.diff(axx * ux + axy * uy, x) + sp.diff(axy * ux + ayy * uy, y)) - par['mu'] * u - par['eta'] * u ** 3)
    return sp.lambdify((x, y, t), u, 'numpy'), sp.lambdify((x, y, t), sp.diff(u, t) - rhs, 'numpy')


def mms_error(us, fs, par, N, dt, T=1.0, solver='etdrk4'):
    x = np.arange(N) * (L / N); X, Y = np.meshgrid(x, x); A = smooth_tensor(N); f = lambda t: fs(X, Y, t)
    if solver == 'etdrk4':
        m = NITE(N, L, tensor=A, dt=dt, forcing=f, **par); u = m.to_real(m.advance(m.project(m.to_hat(us(X, Y, 0.0))), T))
    else:
        m = IMEXCNAB2(N, L, tensor=A, dt=dt, forcing=f, **par); u = m.to_real(m.advance(m.from_real(us(X, Y, 0.0)), T))
    ex = us(X, Y, T)
    return float(np.sqrt(np.mean((u - ex) ** 2) / np.mean(ex ** 2)))


def v09_v10_v11():
    # every step size of the order study divides T = 1, so that all runs end exactly at the comparison time
    par = {'gamma': 0.5, 'mu': 0.1, 'eta': 0.05}; us, fs = manufactured(par)
    e = mms_error(us, fs, par, 64, 0.01)
    record('V09', 'Manufactured solution of the full equation (variable tensor, damping, cubic term)', {'rel_L2_error': e}, TOL['V09_manufactured_solution'], e < TOL['V09_manufactured_solution'])
    grid = {N: mms_error(us, fs, par, N, 0.005) for N in (12, 16, 24, 32)}
    vals = list(grid.values())
    record('V10', 'Grid convergence (N = 12, 16, 24, 32; spectral decay)', {'errors': grid}, TOL['V10_grid_convergence_final'],
           all(vals[i + 1] < vals[i] for i in range(3)) and vals[-1] < TOL['V10_grid_convergence_final'])
    dts = [0.1, 0.05, 0.025, 0.0125]; ee = [mms_error(us, fs, par, 64, d) for d in dts]
    p4 = float(np.polyfit(np.log(dts), np.log(ee), 1)[0])
    dtc = [0.02, 0.01, 0.005, 0.0025]; ec = [mms_error(us, fs, par, 32, d, solver='cnab2') for d in dtc]
    p2 = float(np.polyfit(np.log(dtc), np.log(ec), 1)[0])
    record('V11', 'Time-step convergence: observed order of ETDRK4 and IMEX-CNAB2', {'etdrk4_errors': dict(zip(dts, ee)), 'etdrk4_order': p4, 'cnab2_errors': dict(zip(dtc, ec)), 'cnab2_order': p2},
           [TOL['V11_order_etdrk4'], TOL['V11_order_cnab2']], TOL['V11_order_etdrk4'][0] <= p4 <= TOL['V11_order_etdrk4'][1] and TOL['V11_order_cnab2'][0] <= p2 <= TOL['V11_order_cnab2'][1])


def v12_rotation(ctx):
    N = 64; A = ctx['FULL']; u0 = 0.5 * band_field(N, 5)
    flip = lambda f: np.roll(f[:, ::-1], 1, axis=1)
    def run(u, T):
        m = NITE(N, L, gamma=0.5, mu=0.05, eta=0.02, tensor=T, dt=0.05); return m.to_real(m.advance(m.project(m.to_hat(u)), 20.0))
    base = run(u0, A); sc = np.abs(base).max()
    tr = run(u0.T, (A[2].T, A[1].T, A[0].T)).T
    fl = flip(run(flip(u0), (flip(A[0]), -flip(A[1]), flip(A[2]))))
    rot = flip(run(flip(u0).T, (flip(A[2]).T, -flip(A[1]).T, flip(A[0]).T)).T)
    d = {'transpose': float(np.abs(tr - base).max() / sc), 'reflection': float(np.abs(fl - base).max() / sc), 'rotation_90': float(np.abs(rot - base).max() / sc)}
    record('V12', 'Rotational consistency: transposition, reflection and 90-degree rotation of field and tensor (T = 20)', d, TOL['V12_rotation'], max(d.values()) < TOL['V12_rotation'])


def v13_long(ctx):
    t13 = TOL['V13_long_run']; cps = CFG['checkpoints']
    g = np.array([0.0, 0.5, 0.5]); mu = np.array([0.0, 0.0, 0.1])
    T = tuple(np.stack([np.zeros((64, 64)), ctx['ST'][j], ctx['M8'][j]]) for j in range(3))
    m = NITE(64, L, gamma=g, mu=mu, tensor=T); v = m.initial(ctx['roi64'], [1, 1, 1]); log = {}; E = []
    for t in range(1, int(t13['T']) + 1):
        v = m.advance(v, 1.0)
        if t % 5 == 0:
            E.append(m.energy(v))
        if t in cps:
            log[t] = m.monitor(v)
    E = np.array(E); ratio = (E.max(0) / np.median(E, 0)).tolist()
    ok = all(c['finite'] and c['hermitian_defect'] <= t13['hermitian'] and c['parseval_defect'] < t13['parseval'] and c['mean_abs_max'] < t13['mean'] for c in log.values()) and max(ratio) < t13['energy_max_over_median']
    record('V13', 'Long-term numerical stability to t = 5000 (KS, NITE with structure tensor, NITE-Omega with M8 and mu = 0.1; seed 1)',
           {'checkpoints': log, 'energy_max_over_median': ratio, 'energy_median': np.median(E, 0).tolist()}, t13, ok)


def v14a_reference(ctx):
    N = 24; A = mt.rescale(mt.structure_tensor_A(mt.resample(ctx['roi'], N))[0], ctx['trace']); u0 = 1.5 * band_field(N, 7, kmax=1.2); out = {}; ok = True
    for name, par in (('KS', {}), ('full', {'gamma': 0.5, 'mu': 0.1, 'eta': 0.05})):
        ten = A if par else None
        m = NITE(N, L, tensor=ten, dt=0.01, **par); v0 = m.project(m.to_hat(u0))
        ref = RealModeReference(N, L, tensor=ten, **par); c, nfev = ref.integrate(ref.from_half_spectrum(v0), 10.0); ur = ref.to_field(c)
        ue = m.to_real(m.advance(v0, 10.0))
        cn = IMEXCNAB2(N, L, tensor=ten, dt=0.002, **par); uc = cn.to_real(cn.advance(cn.from_real(m.to_real(v0)), 10.0))
        nr = np.sqrt(np.mean(ur ** 2)); e1 = float(np.sqrt(np.mean((ue - ur) ** 2)) / nr); e2 = float(np.sqrt(np.mean((uc - ur) ** 2)) / nr)
        out[name] = {'etdrk4_vs_reference': e1, 'cnab2_vs_reference': e2, 'reference_rhs_evaluations': int(nfev), 'cnab2_max_imag_rel': cn.max_imag}
        ok &= e1 < TOL['V14_etdrk4_vs_reference'] and e2 < TOL['V14_cnab2_vs_reference']
    record('V14a', 'Independent solver agreement, trajectories (T = 10): ETDRK4, IMEX-CNAB2 and the FFT-free DOP853 reference', out,
           [TOL['V14_etdrk4_vs_reference'], TOL['V14_cnab2_vs_reference']], ok)


def v14b_statistics(ctx):
    seeds = [11, 12, 13, 14]; out = {}; ok = True; ts = TOL['V14_statistical']
    for name, par, ten in (('KS', {}, None), ('NITE-ST', {'gamma': 0.5}, ctx['ST'])):
        m = NITE(64, L, tensor=ten, dt=0.05, **par); v = m.advance(m.initial(ctx['roi64'], seeds), 100.0)
        c = IMEXCNAB2(64, L, tensor=ten, dt=0.02, **par); w = c.advance(c.from_real(m.to_real(m.initial(ctx['roi64'], seeds))), 100.0)
        shell = np.rint(np.sqrt(m.K2) / (2 * np.pi / L)).astype(int); Ee, Ec, Se, Sc = [], [], 0.0, 0.0
        for _ in range(200):
            v = m.advance(v, 5.0); w = c.advance(w, 5.0); wh = m.to_hat(c.to_real(w))
            Ee.append(m.energy(v)); Ec.append(m.energy(wh))
            for acc, z in ((0, v), (1, wh)):
                p = (m.pw * np.abs(z) ** 2).mean(0); s = np.bincount(shell.ravel(), p.ravel(), minlength=40)[1:8]
                if acc == 0: Se = Se + s
                else: Sc = Sc + s
        Ee, Ec = np.array(Ee), np.array(Ec)
        r = {'mean_energy_etdrk4': float(Ee.mean()), 'mean_energy_cnab2': float(Ec.mean()), 'mean_energy_rel_diff': float(abs(Ee.mean() - Ec.mean()) / Ee.mean()),
             'energy_std_rel_diff': float(abs(Ee.std() - Ec.std()) / Ee.std()), 'spectrum_max_dex': float(np.abs(np.log10(Se / Sc)).max()), 'cnab2_max_imag_rel': c.max_imag}
        out[name] = r; ok &= r['mean_energy_rel_diff'] < ts['mean_energy_rel'] and r['energy_std_rel_diff'] < ts['energy_std_rel'] and r['spectrum_max_dex'] < ts['spectrum_dex']
    record('V14b', 'Independent solver agreement, statistics over t = 100-1100 (four seeds): energy and shell spectrum (|k| <= 1.4)', out, ts, ok)


def v15_aliasing():
    N = 64; m = NITE(N, L, eta=1.0); v = m.project(m.to_hat(np.random.default_rng(3).standard_normal((N, N)))); v[0, 0] = 0
    F = 4 * N; n = np.fft.fftfreq(N, 1 / N).astype(int)
    full = np.zeros((N, N), complex); full[:, :N // 2 + 1] = v; full[1:, N // 2 + 1:] = np.conj(v[1:, 1:N // 2][::-1, ::-1]); full[0, N // 2 + 1:] = np.conj(v[0, 1:N // 2][::-1])
    big = np.zeros((F, F), complex); big[np.ix_(n % F, n % F)] = full
    kf = 2 * np.pi / L * np.fft.fftfreq(F, 1 / F); u = np.fft.ifft2(big).real * (F / N) ** 2
    ux = np.fft.ifft2(1j * kf[None, :] * big).real * (F / N) ** 2; uy = np.fft.ifft2(1j * kf[:, None] * big).real * (F / N) ** 2
    back = lambda f: (np.fft.fft2(f) * (N / F) ** 2)[np.ix_(n % F, n % F)][:, :N // 2 + 1] * m.mask
    q_ref = back(-0.5 * (ux ** 2 + uy ** 2)); q_ref[0, 0] = 0; c_ref = back(u ** 3)
    m0 = NITE(N, L); q = m0.nonlinear(v); eq = float(np.abs(q - q_ref).max() / np.abs(q_ref).max())
    ec = float(np.abs(m.cube_hat(v) * m.mask - c_ref).max() / np.abs(c_ref).max())
    mu_ = NITE(N, L, eta=1.0, cubic_pad=False); eu = float(np.abs(mu_.cube_hat(v) * m.mask - c_ref).max() / np.abs(c_ref).max())
    record('V15', 'Nonlinear aliasing: quadratic term (2/3 rule) and cubic term (3N/2 padding) against a 4N grid', {'quadratic_rel_error': eq, 'cubic_padded_rel_error': ec, 'cubic_unpadded_rel_error_negative_control': eu},
           TOL['V15_aliasing'], eq < TOL['V15_aliasing'] and ec < TOL['V15_aliasing'] and eu > 1e-8)


def v16_coefficients(ctx):
    import mpmath as mp
    mp.mp.dps = 40; m = NITE(64, L, gamma=0.5, mu=0.1, tensor=ctx['ST']); h = m.dt
    idx = np.random.default_rng(0).choice(m.Lin.size, 300, replace=False); worst = 0.0
    for i in idx:
        z = mp.mpf(float(h * m.Lin.flat[i])); ez = mp.e ** z
        ex = [h * (mp.e ** (z / 2) - 1) / z, h * (-4 - z + ez * (4 - 3 * z + z ** 2)) / z ** 3, h * (2 + z + ez * (z - 2)) / z ** 3, h * (-4 - 3 * z - z ** 2 + ez * (4 - z)) / z ** 3] if z != 0 else [h / 2, h / 6, h / 6, h / 6]
        for a, e in zip((m.Q, m.f1, m.f2, m.f3), ex):
            worst = max(worst, float(abs(mp.mpf(float(a.flat[i])) - e) / max(abs(e), mp.mpf(h) * mp.mpf('1e-3'))))
    real = all(np.isrealobj(a) for a in (m.E, m.E2, m.Q, m.f1, m.f2, m.f3)); stab = float(np.abs(m.E).max())
    record('V16', 'ETDRK4 coefficients: real, accurate against 40-digit evaluation, bounded propagator', {'max_rel_error': worst, 'all_real': real, 'max_exp_L_dt': stab, 'expected_max': float(np.exp(h * m.Lin.max()))},
           TOL['V16_etdrk4_coefficients'], worst < TOL['V16_etdrk4_coefficients'] and real)


def v17_unprotected(ctx):
    out = {}; ok = True
    for name, par, ten in (('KS', {}, None), ('NITE-ST', {'gamma': 0.5}, ctx['ST']), ('NITE-ST mu=0.1', {'gamma': 0.5, 'mu': 0.1}, ctx['ST'])):
        m = NITE(64, L, tensor=ten, enforce_hermitian=False, **par); v = m.initial(ctx['roi64'], [1])[0]; sig = float(m.Lin[:, 0].max())
        ts, gh, first, last = [], [], None, None
        for t in range(10, 1001, 10):
            v = m.advance(v, 10.0); u = m.to_real(v)
            if not np.isfinite(u).all():
                break
            last = t; c = v[:, 0]; g = float(np.abs(0.5 * (c - np.conj(c[m._neg]))).max()); ts.append(t); gh.append(g)
            e = np.abs(v) ** 2; hk_fourier = e[m.K2 > 4].sum() / e.sum(); hk_phys = float(m.highk_fraction(m.to_hat(u)))
            if first is None and t > 40 and hk_fourier < 1e-8:
                first = {'t': t, 'highk_unweighted_fourier': float(hk_fourier), 'highk_physical': hk_phys, 'energy_physical': float(m.energy(m.to_hat(u)))}
        ts, gh = np.array(ts), np.array(gh); sel = (gh > 1e2) & (gh < 1e10)          # asymptotic regime: the fastest mode dominates
        rate = float(np.polyfit(ts[sel], np.log(gh[sel]), 1)[0])
        out[name] = {'largest_linear_rate_kx0': sig, 'fitted_ghost_rate': rate, 'spurious_collapse_flag': first, 'last_finite_t': last}
        ok &= abs(rate - sig) / sig < TOL['V17_ghost_rate_rel'] and first is not None and first['highk_physical'] > 1e-6
    record('V17', 'Unprotected half-spectrum integration: anti-Hermitian ghost grows at the linear rate and triggers a spurious collapse flag', out, TOL['V17_ghost_rate_rel'], ok)


def v19_tangent(ctx):
    m = NITE(64, L, gamma=0.5, eta=0.02, tensor=ctx['FULL']); v = m.advance(m.initial(ctx['roi64'], [1, 2]), 60.0)
    a, _ = ca.lyapunov_tangent(m, v.copy(), [1, 2], 100.0); b, _ = ca.lyapunov_fd(m, v.copy(), [1, 2], 100.0)
    d = float(np.abs(a.mean(0) - b.mean(0)).max())
    record('V19', 'Largest exponent: tangent map against finite differences', {'tangent': a.mean(0).tolist(), 'finite_difference': b.mean(0).tolist(), 'max_abs_diff': d}, TOL['V19_tangent_vs_finite_difference'], d < TOL['V19_tangent_vs_finite_difference'])


def v20_psd(ctx):
    out = {}; ok = True
    ten = {k: ctx[k] for k in ('ST', 'M8', 'MS', 'GR', 'AD', 'FULL')}
    ten['random'] = mt.random_A(64, ctx['trace'], 1); ten['shuffled'] = mt.shuffled_A(ctx['FULL'], 1); ten['phase-randomised'] = mt.phase_randomised_A(ctx['FULL'], 1, ctx['trace'])
    for k, A in ten.items():
        l1, l2 = mt.eigs(A); out[k] = {'min_eigenvalue': float(l2.min()), 'mean_trace': mt.norm_mean(A)}
        ok &= l2.min() >= -TOL['V20_psd'] and abs(mt.norm_mean(A) - ctx['trace']) < 1e-10
    K = mg.heat_kernel(ctx['graph'], 1.0); out['heat_kernel'] = {'min_entry': float(K.min()), 'max_column_sum_error': float(np.abs(K.sum(0) - 1).max())}
    m = NITE(64, L, gamma=0.5, beta=0.5, fb_trace=ctx['trace'], tensor=ctx['FULL']); ux, uy = m.grad(m.project(m.to_hat(band_field(64, 9, 3.0))))
    D = m.dynamic_tensor(ux, uy); out['dynamic'] = {'min_eigenvalue': float(mt.eigs(D)[1].min()), 'max_trace': float((D[0] + D[2]).max())}
    ok &= K.min() >= -1e-14 and out['heat_kernel']['max_column_sum_error'] < 1e-12 and out['dynamic']['min_eigenvalue'] >= -TOL['V20_psd']
    record('V20', 'Positive semidefinite tensors, trace matching, non-negative mass-conserving graph kernel, dynamic tensor', out, TOL['V20_psd'], ok)


MANDATORY = ['V01', 'V02', 'V03', 'V04', 'V05', 'V06', 'V07', 'V08', 'V09', 'V10', 'V11', 'V12', 'V13', 'V14a', 'V14b', 'V15']


def main(quick=False):
    t0 = time.time(); ctx = context()
    v01_differentiation(); v, m = v02_hermitian(ctx); v03_parseval(v, m); v04_mean(ctx); v05_energy(ctx); v06_diffusion(); v07_dispersion()
    v08_spectral_bound(ctx); v09_v10_v11(); v12_rotation(ctx); v14a_reference(ctx); v15_aliasing(); v16_coefficients(ctx); v17_unprotected(ctx); v19_tangent(ctx); v20_psd(ctx)
    if not quick:
        v13_long(ctx); v14b_statistics(ctx)
    done = {r['id'] for r in RES}; passed = {r['id'] for r in RES if r['pass']}
    summary = {'all_mandatory_run': set(MANDATORY) <= done, 'all_mandatory_pass': set(MANDATORY) <= passed, 'failed': sorted(done - passed),
               'not_run': sorted(set(MANDATORY) - done), 'seconds': time.time() - t0}
    out = ROOT / 'results' / ('validation_quick.json' if quick else 'validation.json')
    json.dump({'summary': summary, 'tests': RES}, open(out, 'w'), indent=1, default=float)
    print('SUMMARY', json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    s = main(quick=len(sys.argv) > 1 and sys.argv[1] == 'quick')
    sys.exit(0 if (s['all_mandatory_pass'] or not s['all_mandatory_run']) and not s['failed'] else 1)
