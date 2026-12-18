"""Revision experiments (added after an internal review; exploratory controls, not pre-specified).

R1  resolution-matched controls and the orientation x weight decomposition of the alignment index, in the
    eleven held-out regions, the development region and the sixteen AllWISE fields (random initial states,
    seeds 1-10, t = 60-300, the window and seeds of the archived region and field studies)
R2  spectrum-matched (iterative amplitude-adjusted) surrogate of the full tensor, development region
R3  time-step dependence of Q_obs and Q_raw for the motif-gated tensors
R4  grid dependence of Q_obs and Q_raw for the motif-gated tensors
R5  exact Shapley game with 20 seeds per region
R6  finite-time tensor response (Proposition 8) with a real motif tensor at production settings
R7  unprotected half-spectrum runs checked every time unit (last finite and first non-finite time)
R1M R1 repeated with Q3 and Q6 also computed on the pixels of non-zero observed gradient only (the same mask in
    numerator and denominator), and with the number of zero-gradient pixels of each location

Every run writes one JSON file into results/revision/ so that an interrupted stage resumes.
Usage: python src/experiments_revision.py R1 [R2 ...] [--procs 4]
       python src/experiments_revision.py ALL   (every stage in the order R1 R1M R2 R3 R4 R5 R6 R7)
"""
import sys, json, time, pathlib, itertools, multiprocessing as mp
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import experiments as E
import experiments_extra as X
import multiscale_tensor as mt, motif_extractor as mx, motif_graph as mg, adaptive_tensor as at
from spectral_solver import NITE

OUT = ROOT / 'results' / 'revision'; OUT.mkdir(parents=True, exist_ok=True)
N, L, TAU = E.N, E.L, E.TAU
QLAB = ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6')
QDEF = {'Q1': ('smoothed', 'coherence'), 'Q2': ('smoothed', '|g|^2'), 'Q3': ('raw', 'coherence'),
        'Q4': ('raw', '|g|^2'), 'Q5': ('smoothed', 'uniform'), 'Q6': ('raw', 'uniform')}


def jdump(name, obj):
    json.dump(obj, open(OUT / name, 'w'), indent=1, default=float)


# ------------------------------------------------------------------ orientation x weight decomposition
def six_q(ux, uy, ref):
    """Alignment index for two reference orientations and three pixel weights.
    smoothed: e, n from the structure tensor of the observation (sigma, rho) = (1, 2) on the simulation grid;
    raw: n = g/|g| and e = g_perp/|g| from the unsmoothed gradient g of the observation.
    Q = sum w [(n.grad u)^2 - (e.grad u)^2] / sum w |grad u|^2 with w = coherence, |g|^2 or 1.
    Q1 equals Q_obs and Q4 equals Q_raw of explainability.py."""
    c, s = np.cos(ref['phi']), np.sin(ref['phi'])
    num_s = (-s * ux + c * uy) ** 2 - (c * ux + s * uy) ** 2
    gx, gy = ref['gx'], ref['gy']; g2 = gx * gx + gy * gy; gn = np.sqrt(g2); inv = np.where(gn > 0, 1.0 / np.where(gn > 0, gn, 1.0), 0.0)
    num_r = ((gx * ux + gy * uy) * inv) ** 2 - ((-gy * ux + gx * uy) * inv) ** 2
    den = ux * ux + uy * uy; coh = ref['coh']; S = lambda q: q.sum(axis=(-2, -1))
    return np.stack([S(coh * num_s) / S(coh * den), S(g2 * num_s) / S(g2 * den), S(coh * num_r) / S(coh * den),
                     S(g2 * num_r) / S(g2 * den), S(num_s) / S(den), S(num_r) / S(den)])


def six_q_masked(ux, uy, ref):
    """Q3 and Q6 restricted to pixels with a non-zero observed gradient (|g| > 0): the raw orientation g/|g| is
    undefined where g = 0, so these pixels are removed from numerator and denominator alike.  In six_q they add
    |grad u|^2 to the denominator and nothing to the numerator.  Q4 needs no mask because its weight |g|^2 is zero there."""
    gx, gy = ref['gx'], ref['gy']; gn = np.sqrt(gx * gx + gy * gy); ok = (gn > 0).astype(float); inv = ok / np.where(gn > 0, gn, 1.0)
    num_r = ((gx * ux + gy * uy) * inv) ** 2 - ((-gy * ux + gx * uy) * inv) ** 2
    den = (ux * ux + uy * uy) * ok; coh = ref['coh']; S = lambda q: q.sum(axis=(-2, -1))
    return np.stack([S(coh * num_r) / S(coh * den), S(num_r) / S(den)])


def simulate_rev(specs, T0=60.0, T1=300.0, dt=None, sample=5, masked=False):
    m, v, ten = E.build_model(specs, dt)
    ref = {k: np.stack([s['ref'][k] for s in specs]) for k in ('phi', 'coh', 'gx', 'gy')}
    v = m.advance(v, T0); acc = []; en = []
    for i in range(int(round(T1 - T0))):
        v = m.advance(v, 1.0)
        if (i + 1) % sample == 0:
            ux, uy = m.grad(v); q = six_q(ux, uy, ref)
            acc.append(np.concatenate([q, six_q_masked(ux, uy, ref)]) if masked else q); en.append(m.energy(v))
    acc = np.mean(acc, axis=0); en = np.mean(en, axis=0); fin = np.isfinite(m.to_real(v)).all(axis=(-2, -1))
    lab = QLAB + (('Q3m', 'Q6m') if masked else ())
    return [dict({'name': s['name'], 'seed': s['seed'], 'tag': s['tag'], 'finite': bool(fin[b]), 'E': float(en[b]), 'dt': m.dt if hasattr(m, 'dt') else dt},
                 **{q: float(acc[k, b]) for k, q in enumerate(lab)}) for b, s in enumerate(specs)]


# ------------------------------------------------------------------ tensors
def native_st(c, sigma=1.0, rho=2.0, power=1.0, weight_power=0.0):
    """Structure tensor extracted on the native 128 x 128 region (scales in native pixels), area-averaged to the
    simulation grid, smoothed by G_1 and trace-matched.  power: exponent of the coherence (1 = standard);
    weight_power adds a further coherence factor (1 = coherence-weighted)."""
    phi, coh, _ = mx.structure_tensor(c['roi'], sigma, rho); cs, sn = np.cos(phi), np.sin(phi); w = coh ** (power + weight_power)
    A = tuple(mt.resample(t, N) for t in (w * cs * cs, w * cs * sn, w * sn * sn))
    return mt.rescale(mt.smooth(A), c['trace'])


def native_multiscale_st(c, scales=mx.SCALES):
    """Mean of the native structure tensors at the three motif scales, (sigma, rho) = (s, 2 s)."""
    acc = [np.zeros((N, N)) for _ in range(3)]
    for s in scales:
        phi, coh, _ = mx.structure_tensor(c['roi'], s, 2 * s); cs, sn = np.cos(phi), np.sin(phi)
        for j, t in enumerate((coh * cs * cs, coh * cs * sn, coh * sn * sn)):
            acc[j] += mt.resample(t, N) / len(scales)
    return mt.rescale(mt.smooth(tuple(acc)), c['trace'])


def native_concentrated_st(c, rho_target):
    make = lambda p: native_st(c, power=p)
    lo, hi = 0.05, 12.0
    if X.concentration(make(hi)) < rho_target:
        return make(hi), hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if X.concentration(make(mid)) < rho_target else (lo, mid)
    p = 0.5 * (lo + hi)
    return make(p), p


def grid_motif(c):
    """Motif nodes and graph extracted on the 64 x 64 simulation grid instead of the native 128 x 128 region
    (same scales in grid pixels, so the finest motif scale equals the derivative scale of the structure tensor)."""
    nodes = mt.build_nodes(c['roi64'], N, mx.SCALES); graph = mg.build(nodes)
    AM = at.full_A(nodes, graph, TAU, c['trace'], exclude=[f for f in mx.FAMILIES if f not in X.ALIGNED], mode='product')
    FU = at.full_A(nodes, graph, TAU, c['trace'])
    return AM, FU


def r1_tensors(c):
    ST = c['T']['Structure tensor']; coh = c['ref']['coh']; P = E.product_tensor(c); AM = X.aligned_motif(c)
    CST, p = X.concentrated_st(c, X.concentration(AM))
    CO = mt.rescale(tuple(coh * t for t in ST), c['trace']); w = coh * (P[0] + P[2]); HY = mt.rescale(tuple(w * t for t in ST), c['trace'])
    NCST, pn = native_concentrated_st(c, X.concentration(AM)); AM64, FU64 = grid_motif(c)
    T = {'No tensor': None, 'Structure tensor': ST, 'Concentrated ST': CST, 'Coherence-weighted ST': CO, 'Hybrid': HY, 'Aligned motif': AM,
         'Full proposed': c['T']['Full proposed'], 'Full, product weights': P, 'Fine-scale ST (rho = 1)': X.fine_st(c, 1.0),
         'Native ST': native_st(c), 'Native multiscale ST': native_multiscale_st(c), 'Native coherence-weighted ST': native_st(c, weight_power=1.0),
         'Native concentrated ST': NCST, 'Aligned motif (grid extraction)': AM64, 'Full proposed (grid extraction)': FU64}
    info = {'p_concentrated': float(p), 'p_native_concentrated': float(pn),
            'alpha': {n: X.aligned(A, c['ref']) for n, A in T.items()}, 'alpha_raw': {n: X.aligned_raw(A, c['ref']) for n, A in T.items()},
            'rho': {n: (X.concentration(A) if A is not None else None) for n, A in T.items()},
            'trace': {n: (mt.norm_mean(A) if A is not None else None) for n, A in T.items()},
            'psd': bool(all(mt.is_psd(A) for A in T.values() if A is not None))}
    return T, info


# ------------------------------------------------------------------ locations
def locations():
    import analysis as an
    out = [(f'{o}|{l}', c) for o, l, c in an.region_contexts(write=False)]
    man = json.load(open(ROOT / 'data' / 'allwise' / 'fields.json'))['fields']
    for f in man:
        x, missing = X.load_field(ROOT / f['file']); c = E.make_context(x, (64, 64)); c['missing'] = missing
        out.append((f"AllWISE W3|{f['name']}", c))
    return out


def _r1_job(args):
    tag, c, seeds = args
    fn = OUT / f"R1_{tag.replace('|', '__').replace(' ', '_')}.json"
    if fn.exists():
        return tag, 'cached'
    T, info = r1_tensors(c); info['missing'] = float(c.get('missing', 0.0))
    specs = [E.spec(c, n, s, tensor=A, ic='rand', tag=tag) for n, A in T.items() for s in seeds]
    res = simulate_rev(specs)
    json.dump({'tag': tag, 'info': info, 'runs': res}, open(fn, 'w'), indent=1, default=float)
    return tag, len(res)


def _r1m_job(args):
    tag, c, seeds = args
    fn = OUT / f"R1M_{tag.replace('|', '__').replace(' ', '_')}.json"
    if fn.exists():
        return tag, 'cached'
    T, info = r1_tensors(c); g = np.hypot(c['ref']['gx'], c['ref']['gy'])
    zero = {'n_zero_gradient': int((g == 0).sum()), 'n_below_1e-6_median': int((g < 1e-6 * np.median(g)).sum()), 'n_pixels': int(g.size)}
    specs = [E.spec(c, n, s, tensor=A, ic='rand', tag=tag) for n, A in T.items() for s in seeds]
    res = simulate_rev(specs, masked=True)
    json.dump({'tag': tag, 'zero_gradient': zero, 'runs': res}, open(fn, 'w'), indent=1, default=float)
    return tag, len(res)


def r1m(procs=4):
    jobs = [(t, c, list(range(1, 11))) for t, c in locations()]
    jobs = [j for j in jobs if not (OUT / f"R1M_{j[0].replace('|', '__').replace(' ', '_')}.json").exists()]
    print(f'R1M: {len(jobs)} locations to run', flush=True)
    with mp.get_context('fork').Pool(procs) as pool:
        for tag, n in pool.imap_unordered(_r1m_job, jobs):
            print('  R1M', tag, n, time.strftime('%H:%M:%S'), flush=True)


def r1(procs=4):
    jobs = [(t, c, list(range(1, 11))) for t, c in locations()]
    jobs = [j for j in jobs if not (OUT / f"R1_{j[0].replace('|', '__').replace(' ', '_')}.json").exists()]
    print(f'R1: {len(jobs)} locations to run', flush=True)
    with mp.get_context('fork').Pool(procs) as pool:
        for tag, n in pool.imap_unordered(_r1_job, jobs):
            print('  R1', tag, n, time.strftime('%H:%M:%S'), flush=True)


# ------------------------------------------------------------------ R2 spectrum-matched surrogate
def power(t):
    P = np.abs(np.fft.fft2(t - t.mean())) ** 2; P.flat[0] = 0.0
    return P


def spectral_error(a, b):
    return float(np.linalg.norm(power(a) - power(b)) / np.linalg.norm(power(b)))


def iaaft_tensor(A, seed, target, n_iter=500):
    """Spectrum- and distribution-matched surrogate of a PSD tensor field.
    trace t: iterative amplitude-adjusted Fourier transform (IAAFT): alternately impose the Fourier amplitudes of t
    (real, Hermitian-symmetric) and the sorted values of t; the last step is the rank remapping, so t >= 0.
    deviator q = (Axx - Ayy)/2 + i Axy: alternately impose the Fourier amplitudes of q, the sorted values of |q| and
    the PSD condition |q| <= t/2.  The PSD step is the last step, so every surrogate is PSD."""
    axx, axy, ayy = A; rng = np.random.default_rng(seed)
    t = axx + ayy; q = (axx - ayy) / 2 + 1j * axy
    At = np.abs(np.fft.fft2(t)); ts_sorted = np.sort(t.ravel())
    s = rng.permutation(t.ravel()).reshape(t.shape)
    for _ in range(n_iter):
        Z = np.fft.fft2(s); s = np.fft.ifft2(At * np.exp(1j * np.angle(Z))).real
        s = ts_sorted[np.argsort(np.argsort(s.ravel()))].reshape(t.shape)
    Aq = np.abs(np.fft.fft2(q)); mag_sorted = np.sort(np.abs(q).ravel())
    z = np.fft.ifft2(Aq * np.exp(2j * np.pi * rng.random(t.shape)))
    for _ in range(n_iter):
        Z = np.fft.fft2(z); z = np.fft.ifft2(Aq * np.exp(1j * np.angle(Z)))
        z = mag_sorted[np.argsort(np.argsort(np.abs(z).ravel()))].reshape(t.shape) * np.exp(1j * np.angle(z))
        z = z * np.minimum(1.0, (s / 2) / (np.abs(z) + 1e-300))
    B = (s / 2 + z.real, z.imag, s / 2 - z.real)
    return mt.rescale(B, target) if target is not None else B


def surrogate_stats(A, B):
    t = A[0] + A[2]; q = (A[0] - A[2]) / 2 + 1j * A[1]; ts = B[0] + B[2]; qs = (B[0] - B[2]) / 2 + 1j * B[1]
    Pq = lambda z: np.abs(np.fft.fft2(z)) ** 2
    return {'E_trace': spectral_error(ts, t), 'E_deviator': float(np.linalg.norm(Pq(qs) - Pq(q)) / np.linalg.norm(Pq(q))),
            'min_eigenvalue': float(mt.eigs(B)[1].min()), 'mean_trace': float(mt.norm_mean(B))}


def r2():
    x, lab = E.ob.load_crab(); c = E.make_context(x, E.CFG['observation']['development_roi'], lab); FULL = c['T']['Full proposed']
    seeds = list(range(1, 31)); stats = {'phase_randomised': [], 'iaaft': [], 'shuffled': []}; specs = []
    for s in seeds:
        PR = mt.phase_randomised_A(FULL, 1300 + s, c['trace']); IA = iaaft_tensor(FULL, 1700 + s, c['trace']); SH = mt.shuffled_A(FULL, 900 + s)
        stats['phase_randomised'].append(surrogate_stats(FULL, PR)); stats['iaaft'].append(surrogate_stats(FULL, IA)); stats['shuffled'].append(surrogate_stats(FULL, SH))
        stats.setdefault('alpha', []).append({'phase_randomised': X.aligned(PR, c['ref']), 'iaaft': X.aligned(IA, c['ref']), 'shuffled': X.aligned(SH, c['ref'])})
        specs += [E.spec(c, n, s, tensor=A, ic='obs', tag='dev') for n, A in (('Phase-randomised full', PR), ('IAAFT full', IA), ('Shuffled full', SH))]
    specs += [E.spec(c, n, s, tensor=c['T'][n], ic='obs', tag='dev') for n in ('No tensor', 'Full proposed', 'Structure tensor') for s in seeds]
    chunks = [specs[i::4] for i in range(4)]
    with mp.get_context('fork').Pool(4) as pool:
        res = [r for part in pool.starmap(simulate_rev, [(ch, 100.0, 400.0) for ch in chunks]) for r in part]
    jdump('R2_surrogates.json', {'stats': stats, 'alpha_full': X.aligned(FULL, c['ref']), 'runs': res})


# ------------------------------------------------------------------ R3 time step, R4 grid
R34_MODELS = ('No tensor', 'Structure tensor', 'Concentrated ST', 'Aligned motif', 'Hybrid', 'Full proposed')


def _r3_job(args):
    tag, c, dt, seeds = args
    T, _ = r1_tensors(c); specs = [E.spec(c, n, s, tensor=T[n], ic='rand', tag=tag) for n in R34_MODELS for s in seeds]
    return simulate_rev(specs, dt=dt)


def r3():
    import analysis as an
    pick = {('Crab', 'development'), ('Crab', 'test 1'), ('Horsehead', 'test 1'), ('W5', 'test 1')}
    ctxs = [(f'{o}|{l}', c) for o, l, c in an.region_contexts(write=False) if any(o.startswith(k) and l == lab for k, lab in pick)]
    jobs = [(t, c, dt, list(range(1, 11))) for t, c in ctxs for dt in (0.05, 0.1, 0.2)]
    jobs.sort(key=lambda j: j[2])
    with mp.get_context('fork').Pool(4) as pool:
        res = [r for part in pool.map(_r3_job, jobs, chunksize=1) for r in part]
    jdump('R3_timestep.json', {'runs': res})


def _r4_job(job):
    """One model on an Ng-point grid (tensor interpolated bilinearly), Q indices on the 64-point grid after truncation."""
    Ng, dt, A, ref, seeds, name, T0, T1 = job
    if A is not None:
        A = tuple(np.repeat(X.upsample(t, Ng)[None], len(seeds), 0) for t in A)
    m = NITE(Ng, L, gamma=E.GAMMA if A is not None else 0.0, tensor=A, dt=dt, workers=1)
    v = m.initial(None, seeds, 0.0, 0.1); v = m.advance(v, T0); m64 = NITE(N, L, workers=1); acc = []
    rf = {k: np.stack([ref[k]] * len(seeds)) for k in ('phi', 'coh', 'gx', 'gy')}
    for i in range(int(round(T1 - T0))):
        v = m.advance(v, 1.0)
        if (i + 1) % 5 == 0:
            vv = v if Ng == N else X.truncate(v, N); ux, uy = m64.grad(vv); acc.append(six_q(ux, uy, rf))
    acc = np.mean(acc, axis=0); fin = np.isfinite(m.to_real(v)).all(axis=(-2, -1))
    return [dict({'name': name, 'seed': int(s), 'N': Ng, 'dt': dt, 'finite': bool(fin[b])}, **{q: float(acc[k, b]) for k, q in enumerate(QLAB)}) for b, s in enumerate(seeds)]


def r4():
    x, lab = E.ob.load_crab(); c = E.make_context(x, E.CFG['observation']['development_roi'], lab); T, _ = r1_tensors(c)
    jobs = []
    for Ng, dt, seeds, T1 in ((64, 0.2, range(1, 11), 400.0), (128, 0.1, range(1, 11), 400.0), (256, 0.05, range(1, 5), 300.0)):
        for n in R34_MODELS:
            for part in (np.array_split(np.array(list(seeds)), 2) if Ng > 64 else [np.array(list(seeds))]):
                jobs.append((Ng, dt, T[n], c['ref'], part.tolist(), n, 100.0, T1))
    jobs.sort(key=lambda j: -(j[0] ** 2) * len(j[4]) / j[1])
    with mp.get_context('fork').Pool(4) as pool:
        res = [r for part in pool.map(_r4_job, jobs, chunksize=1) for r in part]
    jdump('R4_resolution.json', {'runs': res})


# ------------------------------------------------------------------ R5 Shapley with 20 seeds
def _r5_job(args):
    tag, mask, A, c, seeds = args
    return [dict(r, mask=mask) for r in simulate_rev([E.spec(c, str(mask), s, tensor=A, ic='rand', tag=tag) for s in seeds])]


def r5(seeds=range(1, 21), procs=4):
    import analysis as an
    pick = {('Crab', 'development'), ('Crab', 'test 1'), ('Horsehead', 'test 1'), ('W5', 'test 1')}
    for o, l, c in an.region_contexts(write=False):
        if not any(o.startswith(k) and l == lab for k, lab in pick):
            continue
        tag = f'{o}|{l}'; fn = OUT / f"R5_{tag.replace('|', '__').replace(' ', '_')}.json"
        if fn.exists():
            continue
        parts = X.family_parts(c); share = {f: mt.norm_mean(parts[f]) / c['trace'] for f in mx.FAMILIES}
        players = [f for f in mx.FAMILIES if share[f] > 1e-6]; n = len(players); jobs = []
        for mask in range(2 ** n):
            S = [players[i] for i in range(n) if mask >> i & 1]
            A = tuple(sum(parts[f][j] for f in S) for j in range(3)) if S else None
            jobs.append((tag, mask, A, c, list(seeds)))
        with mp.get_context('fork').Pool(procs) as pool:
            res = [r for part in pool.map(_r5_job, jobs, chunksize=2) for r in part]
        vals = np.zeros((2 ** n, len(seeds)))
        for r in res:
            vals[r['mask'], list(seeds).index(r['seed'])] = r['Q1']
        jdump(fn.name, {'tag': tag, 'players': players, 'seeds': list(seeds), 'trace_share': {f: float(share[f]) for f in players},
                        'alpha': {f: X.aligned(parts[f], c['ref']) for f in players}, 'values': vals.tolist(), 'runs': res})
        print('  R5', tag, n, 'players', time.strftime('%H:%M:%S'), flush=True)


# ------------------------------------------------------------------ R6 finite-time response with a real motif tensor
def r6(seeds=(1, 2, 3), horizons=(1.0, 5.0, 10.0), hs=(1e-3, 1e-4, 1e-5)):
    from finite_response import step_tensor_response, alignment_response
    import explainability as ex
    x, lab = E.ob.load_crab(); c = E.make_context(x, E.CFG['observation']['development_roi'], lab)
    parts = X.family_parts(c); A = c['T']['Full proposed']
    k = mt.norm_mean(parts['edge']) / mt.norm_mean(parts['return-order'])
    B = tuple(parts['edge'][j] - k * parts['return-order'][j] for j in range(3))      # shifts trace from return-order to edge, mean trace kept
    dt = E.production_dt(); out = {'alpha_B': X.aligned(B, c['ref']), 'dt': dt, 'runs': []}
    for s in seeds:
        m0 = NITE(N, L, gamma=E.GAMMA, tensor=A, dt=dt, workers=1); v0 = m0.advance(m0.initial(None, [s], 0.0, 0.1), 60.0)
        for Tm in horizons:
            v = v0.copy(); w = np.zeros_like(v)
            for _ in range(int(round(Tm / dt))):
                v, w = step_tensor_response(m0, v, w, B)
            ux, uy = m0.grad(v); dx, dy = m0.grad(w); exact = float(alignment_response(ux, uy, dx, dy, c['ref']['coh'], c['ref']['phi']).item())
            errs = []
            for h in hs:
                sol = [NITE(N, L, gamma=E.GAMMA, tensor=tuple(a + sg * h * b for a, b in zip(A, B)), dt=dt, workers=1) for sg in (1, -1)]
                vp, vm = [t.advance(v0.copy(), Tm) for t in sol]
                qfd = float(((ex.q_obs(*m0.grad(vp), c['ref']) - ex.q_obs(*m0.grad(vm), c['ref'])) / (2 * h)).item())
                errs.append({'h': h, 'fd': qfd, 'abs_error': abs(qfd - exact), 'state_rel_error': float(np.linalg.norm((vp - vm) / (2 * h) - w) / np.linalg.norm(w))})
            out['runs'].append({'seed': s, 'T': Tm, 'analytic': exact, 'checks': errs})
            print('  R6', s, Tm, exact, errs[1]['fd'], flush=True)
    jdump('R6_response.json', out)


# ------------------------------------------------------------------ R7 unprotected runs, checked every time unit
def r7():
    x, lab = E.ob.load_crab(); c = E.make_context(x, E.CFG['observation']['development_roi'], lab); ST = c['T']['Structure tensor']; out = {}
    for name, par, ten in (('KS', {}, None), ('NITE-ST', {'gamma': 0.5}, ST), ('NITE-ST mu=0.1', {'gamma': 0.5, 'mu': 0.1}, ST)):
        m = NITE(64, L, tensor=ten, enforce_hermitian=False, **par); v = m.initial(c['roi64'], [1])[0]; last = None; first_nf = None
        for t in range(1, 1201):
            v = m.advance(v, 1.0)
            if not np.isfinite(m.to_real(v)).all():
                first_nf = t; break
            last = t
        out[name] = {'last_finite_t': last, 'first_nonfinite_t': first_nf, 'check_interval': 1.0, 'dt': float(m.dt) if hasattr(m, 'dt') else None}
        print('  R7', name, out[name], flush=True)
    jdump('R7_unprotected.json', out)


if __name__ == '__main__':
    stages = [a for a in sys.argv[1:] if not a.startswith('--')]
    if stages == ['ALL']:
        stages = ['R1', 'R1M', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7']
    for st in stages:
        t0 = time.time(); print('===', st, time.strftime('%H:%M:%S'), flush=True)
        {'R1': r1, 'R1M': r1m, 'R2': r2, 'R3': r3, 'R4': r4, 'R5': r5, 'R6': r6, 'R7': r7}[st]()
        print('===', st, 'done in', round(time.time() - t0), 's', flush=True)
