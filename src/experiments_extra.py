"""Robustness, attribution and the pre-specified test of motif gating (rules in config.yaml, written before the runs).

E10  resolution, domain size and equation parameters
E11  exact Shapley game over the motif families (all coalitions)
E12  local contribution maps: local alignment against the local aligned anisotropy of the tensor
E13  aligned motif tensor against a concentration-matched structure tensor
"""
import multiprocessing as mp
import numpy as np
from scipy import ndimage as ndi
import experiments as E
from experiments import N, L, GAMMA, TAU, save
from spectral_solver import NITE
import multiscale_tensor as mt, adaptive_tensor as at, motif_extractor as mx, explainability as ex, chaos_analysis as ca

MODELS = ('No tensor', 'Structure tensor', 'Full proposed')


# ------------------------------------------------------------------ helpers
def upsample(x, n):
    """Periodic bilinear interpolation of a field to the nodes i L / n of an n x n grid (convex weights, so PSD
    tensors stay PSD; the nodes of the coarse grid keep their values)."""
    if x.shape[-1] == n:
        return x
    g = np.arange(n) * x.shape[-1] / n; yy, xx = np.meshgrid(g, g, indexing='ij')
    return ndi.map_coordinates(x, [yy, xx], order=1, mode='grid-wrap')


def pad(v, n):
    """Half spectrum of an m-point field embedded in the layout of an n-point grid (n > m)."""
    m = v.shape[-2]; h = m // 2; w = np.zeros(v.shape[:-2] + (n, n // 2 + 1), complex)
    w[..., :h, :h] = v[..., :h, :h]; w[..., n - h + 1:, :h] = v[..., h + 1:, :h]
    return w * (n / m) ** 2


def truncate(v, n):
    """Half spectrum of an N-point field restricted to the modes of an n-point grid (n < N), in the layout of rfft2."""
    Nn = v.shape[-2]; h = n // 2
    w = np.concatenate([v[..., :h, :h + 1], v[..., Nn - h:, :h + 1]], axis=-2) * (n / Nn) ** 2
    w[..., :, h] = 0.0
    return w


def aligned(A, ref):
    """Aligned anisotropy alpha of a tensor against the reference (Eq. alpha of the manuscript)."""
    if A is None:
        return 0.0
    return float(np.sum(ref['coh'] * ((A[0] - A[2]) * np.cos(2 * ref['phi']) + 2 * A[1] * np.sin(2 * ref['phi']))) / np.sum(ref['coh']))


def rms_norm(A):
    return float(np.sqrt(np.mean(A[0] ** 2 + 2 * A[1] ** 2 + A[2] ** 2)))


def concentration(A):
    """rho = sqrt(<||A||_F^2>) / <tr A>: 1/sqrt(2) for a uniform isotropic field, larger for concentrated rank-one fields."""
    return rms_norm(A) / mt.norm_mean(A, 'trace')


def efficiency(A, ref):
    return aligned(A, ref) * ref['coh'].mean() / np.sqrt(np.mean(ref['coh'] ** 2)) / rms_norm(A)


# ------------------------------------------------------------------ E10 resolution, domain, parameters
def general_job(job):
    """One batch of seeds for one model on an arbitrary grid, domain and parameter set (random initial states)."""
    Ng, Ld, dt, seeds = job['N'], job['L'], job['dt'], list(job['seeds']); A, ref = job['tensor'], job['ref']
    rep = int(round(Ld / L))                                   # the observation tensor covers [0, 32)^2; larger domains tile it
    if A is not None:
        A = tuple(np.tile(upsample(t, Ng // rep), (rep, rep)) for t in A)
        A = tuple(np.repeat(t[None], len(seeds), 0) for t in A)
    m = NITE(Ng, Ld, a=job['a'], b=job['b'], lam=job['lam'], gamma=GAMMA if A is not None else 0.0, tensor=A, dt=dt, workers=1)
    v = m.initial(None, seeds, 0.0, 0.1); v = m.advance(v, job['T0'])
    same_grid = (Ng // rep == N)
    m64 = None if same_grid else NITE(N, L, workers=1)
    rf = {k: np.tile(ref[k], (rep, rep)) for k in ('phi', 'coh')} if same_grid else ref
    acc = {'Q': [], 'E': [], 'hk': []}

    def hook(i, t, v):
        if (i + 1) % 5:
            return
        ux, uy = m.grad(v) if same_grid else m64.grad(truncate(v, N))
        acc['Q'].append(ex.q_obs(ux, uy, rf)); acc['E'].append(m.energy(v)); acc['hk'].append(m.highk_fraction(v))
    if job['lyap']:
        rates, v = ca.lyapunov_tangent(m, v, seeds, job['T1'] - job['T0'], hook=hook)
    else:
        rates = None
        for i in range(int(round(job['T1'] - job['T0']))):
            v = m.advance(v, 1.0); hook(i, 0.0, v)
    fin = np.isfinite(m.to_real(v)).all(axis=(-2, -1)); out = []
    for b, s in enumerate(seeds):
        r = {'config': job['config'], 'name': job['name'], 'seed': int(s), 'N': Ng, 'L': Ld, 'dt': dt, 'a': job['a'], 'b': job['b'], 'lam': job['lam'], 'finite': bool(fin[b]),
             'Qobs': float(np.mean([q[b] for q in acc['Q']])), 'E': float(np.mean([e[b] for e in acc['E']])), 'E_sd': float(np.std([e[b] for e in acc['E']])),
             'highk': float(np.mean([h[b] for h in acc['hk']])), 'hermitian_defect': float(m.hermitian_defect(v))}
        if rates is not None:
            r['lam1'] = float(rates[:, b].mean()); r['lam1_se'] = ca.block_se(rates[:, b])
        out.append(r)
    return out


def e10_resolution(ctx):
    cfg = E.CFG['robustness']; jobs = []
    def add(config, Ng, Ld, dt, seeds, T1, lyap, a=1.0, b=1.0, lam=1.0, split=1):
        for nm in MODELS:
            for part in np.array_split(np.array(list(seeds)), split):
                jobs.append({'config': config, 'name': nm, 'tensor': ctx['T'][nm], 'ref': ctx['ref'], 'N': Ng, 'L': Ld, 'dt': dt, 'seeds': part.tolist(), 'T0': 100.0, 'T1': T1, 'lyap': lyap, 'a': a, 'b': b, 'lam': lam})
    for Ng, Ld, dt in cfg['resolution']['grids']:
        big = Ng == 256
        add(f'N = {Ng}, L = {Ld:g}', Ng, Ld, dt, range(1, 5) if big else range(1, 11), 300.0 if big else 400.0, not big, split=2 if Ng > 64 else 1)
    for par, fac in cfg['parameters']['factors'].items():
        for f in fac:
            kw = {'a': 1.0, 'b': 1.0, 'lam': 1.0}; kw['lam' if par == 'lambda' else par] = f
            add(f'{par} × {f:g}', N, L, E.production_dt(), range(1, 11), 400.0, False, **kw)
    jobs.sort(key=lambda j: -(j['N'] ** 2) * len(j['seeds']) / j['dt'] * (2 if j['lyap'] else 1))          # largest jobs first
    with mp.get_context('fork').Pool(2) as pool:
        res = [r for part in pool.map(general_job, jobs, chunksize=1) for r in part]
    save('resolution_study.json', {'runs': res, 'refinement': refinement(ctx)})
    return res


def refinement(ctx, T=2.0, dt=0.0125, grids=(64, 96, 128, 192, 256)):
    """Deterministic short-time refinement: one smooth initial state (modes |n| <= 6) and the full proposed tensor
    as a fixed continuous field (its trigonometric interpolant without the Nyquist modes, so that every grid samples
    the same smooth function), integrated to T on finer grids; error on the modes of the 64-point grid against the
    finest grid."""
    import scipy.fft as sfft
    def trig(x, n):
        h = sfft.rfft2(x); h[N // 2, :] = 0.0; h[:, N // 2] = 0.0
        return sfft.irfft2(pad(h, n) if n > N else h, s=(n, n))
    rng = np.random.default_rng(7); m0 = NITE(N, L, workers=1)
    v0 = m0.to_hat(rng.standard_normal((N, N))); n1 = np.rint(m0.KX * L / (2 * np.pi)); n2 = np.rint(m0.KY * L / (2 * np.pi))
    v0 = m0.project(v0 * ((np.abs(n1) <= 6) & (np.abs(n2) <= 6))); v0 = v0 / np.sqrt(m0.mean2(v0)) * 2.0; v0[0, 0] = 0.0
    A = ctx['T']['Full proposed']; out = []; sol = {}
    for n in grids:
        An = tuple(trig(t, n) for t in A); m = NITE(n, L, gamma=GAMMA, tensor=An, dt=dt, workers=1)
        v = m.project(pad(v0, n)) if n > N else v0.copy()
        v = m.advance(v, T); w = truncate(v, N) if n > N else v
        sol[n] = m0.to_real(w * m0.mask); out.append({'N': n, 'energy': float(m.energy(v)), 'hermitian_defect': float(m.hermitian_defect(v)), 'tensor_min_eigenvalue': float(mt.eigs(An)[1].min())})
    refu = sol[grids[-1]]
    for r in out:
        r['rel_L2_error'] = float(np.sqrt(np.mean((sol[r['N']] - refu) ** 2) / np.mean(refu ** 2)))
    for a, b in zip(out[:-2], out[1:-1]):
        b['observed_order'] = float(np.log(a['rel_L2_error'] / b['rel_L2_error']) / np.log(b['N'] / a['N']))
    return out


# ------------------------------------------------------------------ E11 Shapley game over the families
def family_parts(c):
    """Additive parts of the full proposed tensor, one per family, with the common factor kappa_0 of the full tensor."""
    coeff = at.full_coeff(c['nodes'], c['graph'], TAU); full = mt.assemble(c['nodes'], coeff, None)
    k0 = c['trace'] / mt.norm_mean(full)
    parts = {f: tuple(k0 * t for t in mt.assemble(c['nodes'], coeff, None, exclude=[g for g in mx.FAMILIES if g != f])) for f in mx.FAMILIES}
    tot = tuple(sum(parts[f][j] for f in mx.FAMILIES) for j in range(3))
    assert max(np.abs(tot[j] - c['T']['Full proposed'][j]).max() for j in range(3)) < 1e-10, 'family parts do not add up to the full tensor'
    return parts


def e11_shapley(contexts):
    """contexts: list of (observation, region label, context, seeds).  All coalitions of the active families."""
    out = []
    for obs, lab, c, seeds in contexts:
        parts = family_parts(c); share = {f: mt.norm_mean(parts[f]) / c['trace'] for f in mx.FAMILIES}
        players = [f for f in mx.FAMILIES if share[f] > 1e-6]; n = len(players); specs = []
        for mask in range(2 ** n):
            S = [players[i] for i in range(n) if mask >> i & 1]
            A = tuple(sum(parts[f][j] for f in S) for j in range(3)) if S else None
            specs += [E.spec(c, f'{mask}', s, tensor=A, ic='rand', tag=f'{obs}|{lab}') for s in seeds]
        res = E.parallel(E.simulate, specs, chunk=96, T0=60.0, T1=300.0, lyap=False)
        vals = {}
        for r in res:
            vals.setdefault(r['name'], {})[r['seed']] = r['Qobs']
        out.append({'obs': obs, 'region': lab, 'players': players, 'seeds': list(map(int, seeds)), 'trace_share': {f: float(share[f]) for f in players},
                    'alpha': {f: aligned(parts[f], c['ref']) for f in players}, 'alpha_full': aligned(c['T']['Full proposed'], c['ref']),
                    'values': {k: [v[s] for s in seeds] for k, v in vals.items()}})
        save('shapley_study.json', out)
        print(f'  shapley {obs[:12]} {lab}: {n} players, {len(specs)} runs', flush=True)
    return out


# ------------------------------------------------------------------ E12 local contribution maps
def _local_job(args):
    c, name, A, seeds = args
    specs = [E.spec(c, name, s, tensor=A, ic='rand') for s in seeds]; m, v, _ = E.build_model(specs)
    v = m.advance(v, 100.0); S = np.zeros((3, len(seeds), N, N)); k = 0
    for i in range(300):
        v = m.advance(v, 1.0)
        if (i + 1) % 5 == 0:
            ux, uy = m.grad(v); S[0] += ux * ux; S[1] += ux * uy; S[2] += uy * uy; k += 1
    return name, S / k


def e12_local(ctx, seeds=range(1, 31)):
    ref = ctx['ref']; c2, s2 = np.cos(2 * ref['phi']), np.sin(2 * ref['phi']); coh = ref['coh']; seeds = list(seeds); h = len(seeds) // 2
    jobs = [(ctx, nm, ctx['T'][nm], part) for nm in MODELS for part in (seeds[:h], seeds[h:])]
    with mp.get_context('fork').Pool(2) as pool:
        res = pool.map(_local_job, jobs, chunksize=1)
    G = {nm: np.concatenate([S for n2, S in res if n2 == nm], axis=1) for nm in MODELS}                 # (3, seeds, N, N)
    out = {'maps': {}, 'stats': {}}; rng = np.random.default_rng(0)
    for nm in MODELS:
        gxx, gxy, gyy = G[nm]
        # local alignment density: c [(n.grad u)^2 - (e.grad u)^2] = -c [(gxx - gyy) cos 2phi + 2 gxy sin 2phi], normalised so that its mean is Q_obs
        q = -coh * ((gxx - gyy) * c2 + 2 * gxy * s2) / np.mean(coh * (gxx + gyy), axis=(-2, -1), keepdims=True)
        out['maps'][nm] = q.mean(0)
        if ctx['T'][nm] is None:
            continue
        A = ctx['T'][nm]; a = coh * ((A[0] - A[2]) * c2 + 2 * A[1] * s2) / coh.mean()                      # local aligned anisotropy, mean = alpha
        st = {'alpha': float(a.mean()), 'Q': float(q.mean()), 'by_sigma': {}}
        for sg in (0.0, 1.0, 2.0, 4.0, 8.0):
            ab = ndi.gaussian_filter(a, sg, mode='wrap') if sg else a
            r_seed = [float(np.corrcoef(ab.ravel(), q[i].ravel())[0, 1]) for i in range(q.shape[0])]
            r_mean = float(np.corrcoef(ab.ravel(), q.mean(0).ravel())[0, 1])
            null = [float(np.corrcoef(np.roll(ab, (int(dy), int(dx)), (0, 1)).ravel(), q.mean(0).ravel())[0, 1]) for dy, dx in rng.integers(8, N - 8, (200, 2))]
            st['by_sigma'][f'{sg:g}'] = {'r_mean_map': r_mean, 'r_per_seed': r_seed, 'null_abs_95': float(np.quantile(np.abs(null), 0.95)), 'p_shift': float((1 + np.sum(np.abs(null) >= abs(r_mean))) / 201)}
        out['maps'][nm + ' | tensor'] = a
        # the control: the same tensor map against the field simulated without a tensor
        q0 = -coh * ((G['No tensor'][0] - G['No tensor'][2]) * c2 + 2 * G['No tensor'][1] * s2) / np.mean(coh * (G['No tensor'][0] + G['No tensor'][2]), axis=(-2, -1), keepdims=True)
        st['r_no_tensor_field'] = float(np.corrcoef(ndi.gaussian_filter(a, 2.0, mode='wrap').ravel(), q0.mean(0).ravel())[0, 1])
        lab = ctx['lab64']; st['by_family'] = {f: {'pixels': int((lab == k + 1).sum()), 'q': float(q.mean(0)[lab == k + 1].mean()) if (lab == k + 1).any() else float('nan'),
                                                  'a': float(a[lab == k + 1].mean()) if (lab == k + 1).any() else float('nan')} for k, f in enumerate(mx.FAMILIES)}
        out['stats'][nm] = st
    np.savez_compressed(E.RES / 'local_maps.npz', **{k.replace(' | ', '__').replace(' ', '_'): v.astype(np.float32) for k, v in out['maps'].items()})
    save('local_maps.json', out['stats'])
    return out['stats']


# ------------------------------------------------------------------ E13 aligned motif tensor against a concentration-matched structure tensor
ALIGNED = ('filament', 'edge', 'flow')


def aligned_motif(c, kind='trace'):
    return at.full_A(c['nodes'], c['graph'], TAU, mt.norm_mean(c['T']['Structure tensor'], kind), exclude=[f for f in mx.FAMILIES if f not in ALIGNED], kind=kind, mode='product')


def concentrated_st(c, rho):
    """G_1 * (c^p e e^T), trace-matched, with p found by bisection so that its concentration equals rho."""
    phi, coh, _ = mx.structure_tensor(c['roi64']); cs, sn = np.cos(phi), np.sin(phi)
    make = lambda p: mt.rescale(mt.smooth((coh ** p * cs * cs, coh ** p * cs * sn, coh ** p * sn * sn)), c['trace'])
    lo, hi = 0.05, 12.0
    if concentration(make(hi)) < rho:
        return make(hi), hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if concentration(make(mid)) < rho else (lo, mid)
    p = 0.5 * (lo + hi)
    return make(p), p


def e13_aligned(ctx, contexts, seeds=range(1, 31), region_seeds=range(1, 11)):
    """Aligned motif tensor, its concentration-matched control and the coherence-weighted and hybrid tensors
    (S: smoothed structure tensor, c: reference coherence, P: product-weight motif tensor):
    coherence-weighted c S, hybrid c tr(P) S, both trace-matched; RMS-matched versions use the root-mean-square
    Frobenius norm of S instead of its mean trace."""
    def tensors(c):
        ST = c['T']['Structure tensor']; coh = c['ref']['coh']; P = E.product_tensor(c)
        AM = aligned_motif(c); CST, p = concentrated_st(c, concentration(AM))
        CO = mt.rescale(tuple(coh * t for t in ST), c['trace']); w = coh * (P[0] + P[2]); HY = mt.rescale(tuple(w * t for t in ST), c['trace'])
        rms = lambda A: tuple(t * rms_norm(ST) / rms_norm(A) for t in A)
        T = {'Aligned motif': AM, 'Concentrated ST': CST, 'Coherence-weighted ST': CO, 'Hybrid': HY, 'Aligned motif (RMS-matched)': rms(AM), 'Hybrid (RMS-matched)': rms(HY)}
        d = {n: {'alpha': aligned(A, c['ref']), 'efficiency': efficiency(A, c['ref']), 'rho': concentration(A), 'rms': rms_norm(A), 'trace': mt.norm_mean(A), 'psd': bool(mt.is_psd(A))}
             for n, A in list(T.items()) + [('Structure tensor', ST), ('Full proposed', c['T']['Full proposed']), ('Full, product weights', P)]}
        d['p'] = float(p)
        return T, d
    T, d = tensors(ctx)
    dev = E.parallel(E.simulate, [E.spec(ctx, n, s, tensor=A, ic=ic) for n, A in T.items() for ic in ('obs', 'rand') for s in seeds], chunk=90, lyap=False)
    info = []; reg = []
    for obs, lab, c in contexts:
        Tr, dd = tensors(c); dd.update({'obs': obs, 'region': lab}); info.append(dd)
        reg += [E.spec(c, n, s, tensor=A, ic='rand', tag=f'{obs}|{lab}') for n, A in Tr.items() for s in region_seeds]
    reg = E.parallel(E.simulate, reg, chunk=90, T0=60.0, T1=300.0, lyap=False)
    save('aligned_study.json', {'development': dev, 'regions': reg, 'tensors_development': d, 'tensors_regions': info})
    return d


# ------------------------------------------------------------------ E14 fine-scale structure tensors and the raw-gradient reference
def aligned_raw(A, ref):
    """Aligned anisotropy against the unsmoothed gradient g of the observation (the reference of Q_raw):
    <g_perp^T A g_perp - g^T A g> / <|g|^2>."""
    if A is None:
        return 0.0
    gx, gy = ref['gx'], ref['gy']
    return float(np.mean((A[0] - A[2]) * (gy * gy - gx * gx) - 4 * A[1] * gx * gy) / np.mean(gx * gx + gy * gy))


def fine_st(c, rho):
    phi, coh, _ = mx.structure_tensor(c['roi64'], 1.0, rho); cs, sn = np.cos(phi), np.sin(phi)
    return mt.rescale(mt.smooth((coh * cs * cs, coh * cs * sn, coh * sn * sn)), c['trace'])


def e14_finescale(contexts, region_seeds=range(1, 11)):
    """Structure tensors with a smaller integration scale (rho = 1 and 0.5 instead of 2), trace-matched: a control for the
    question whether a gain of the motif tensors on Q_raw is an effect of spatial scale alone.  Also stores the aligned
    anisotropy of every tensor against both references in every region."""
    reg = []; info = []
    for obs, lab, c in contexts:
        F1, F2 = fine_st(c, 1.0), fine_st(c, 0.5); ST = c['T']['Structure tensor']; coh = c['ref']['coh']; P = E.product_tensor(c); AM = aligned_motif(c); CST, _ = concentrated_st(c, concentration(AM))
        CO = mt.rescale(tuple(coh * t for t in ST), c['trace']); w = coh * (P[0] + P[2]); HY = mt.rescale(tuple(w * t for t in ST), c['trace'])
        T = {'Structure tensor': ST, 'Original M8': c['T']['Original M8'], 'Full proposed': c['T']['Full proposed'], 'Full, product weights': P, 'Aligned motif': AM, 'Concentrated ST': CST, 'Coherence-weighted ST': CO, 'Hybrid': HY,
             'Fine-scale ST (rho = 1)': F1, 'Fine-scale ST (rho = 0.5)': F2}
        info.append({'obs': obs, 'region': lab, 'alpha': {n: aligned(A, c['ref']) for n, A in T.items()}, 'alpha_raw': {n: aligned_raw(A, c['ref']) for n, A in T.items()}, 'rho': {n: concentration(A) for n, A in T.items()}})
        reg += [E.spec(c, n, s, tensor=A, ic='rand', tag=f'{obs}|{lab}') for n, A in (('Fine-scale ST (rho = 1)', F1), ('Fine-scale ST (rho = 0.5)', F2)) for s in region_seeds]
    reg = E.parallel(E.simulate, reg, chunk=120, T0=60.0, T1=300.0, lyap=False)
    save('finescale_study.json', {'regions': reg, 'tensors_regions': info})
    return info


# ------------------------------------------------------------------ E15 confirmation on 16 independent AllWISE fields
def load_field(path):
    """256 x 256 cutout: invalid pixels replaced by the nearest finite value, percentile clipping, rescaling to [0, 1]."""
    from astropy.io import fits
    import observation as ob
    x = np.asarray(fits.getdata(path), float); x = np.squeeze(x); bad = ~np.isfinite(x)
    if bad.any():
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True); x = x[tuple(idx)]
    lo, hi = np.percentile(x, [0.5, 99.5])
    return np.clip((x - lo) / max(hi - lo, 1e-300), 0.0, 1.0), float(bad[64:192, 64:192].mean())


def e15_fields(seeds=range(1, 11)):
    import json
    man = json.load(open(E.ROOT / 'data' / 'allwise' / 'fields.json'))['fields']; res = []; info = []
    part = E.RES / 'fields_partial.json'                                   # one checkpoint per field: an interrupted stage resumes with the next field
    if part.exists():
        done = json.load(open(part)); res, info = done['runs'], done['fields']
    for f in man:
        if any(i['field'] == f['name'] for i in info):
            continue
        specs = []
        x, missing = load_field(E.ROOT / f['file']); c = E.make_context(x, (64, 64)); tag = f"AllWISE W3|{f['name']}"
        ST = c['T']['Structure tensor']; coh = c['ref']['coh']; P = E.product_tensor(c); AM = aligned_motif(c); CST, p = concentrated_st(c, concentration(AM))
        CO = mt.rescale(tuple(coh * t for t in ST), c['trace']); w = coh * (P[0] + P[2]); HY = mt.rescale(tuple(w * t for t in ST), c['trace']); rms = lambda A: tuple(t * rms_norm(ST) / rms_norm(A) for t in A)
        T = {'No tensor': None, 'Structure tensor': ST, 'Original M8': c['T']['Original M8'], 'Full proposed': c['T']['Full proposed'], 'Full, product weights': P, 'Aligned motif': AM, 'Concentrated ST': CST,
             'Coherence-weighted ST': CO, 'Hybrid': HY, 'Aligned motif (RMS-matched)': rms(AM), 'Hybrid (RMS-matched)': rms(HY), 'Fine-scale ST (rho = 1)': fine_st(c, 1.0)}
        info.append({'field': f['name'], 'RA': f['RA'], 'Dec': f['Dec'], 'sha256': f['sha256'], 'missing_in_crop': missing, 'p': float(p), 'coherence_mean': float(coh.mean()),
                     'alpha': {n: aligned(A, c['ref']) for n, A in T.items()}, 'alpha_raw': {n: aligned_raw(A, c['ref']) for n, A in T.items()}, 'psd': bool(all(mt.is_psd(A) for A in T.values() if A is not None))})
        specs += [E.spec(c, n, s, tensor=A, ic='rand', tag=tag) for n, A in T.items() for s in seeds]
        res += E.parallel(E.simulate, specs, chunk=120, T0=60.0, T1=300.0, lyap=False)
        save('fields_partial.json', {'runs': res, 'fields': info}); print(f"  field {f['name']}: {len(specs)} runs", flush=True)
    save('fields_study.json', {'runs': res, 'fields': info}); part.unlink(missing_ok=True)
    return info
