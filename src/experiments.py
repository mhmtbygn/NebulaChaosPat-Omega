"""Experiment drivers.  Each function writes raw results to results/*.json (and *.npz for series); tables and
figures are built from those files only.  Trajectories are batched; chunks run in two processes."""
import sys, json, time, pathlib, functools, multiprocessing as mp
import numpy as np, yaml
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from spectral_solver import NITE
import chaos_analysis as ca, multiscale_tensor as mt, motif_graph as mg, adaptive_tensor as at, observation as ob
import explainability as ex, motif_extractor as mx

CFG = yaml.safe_load(open(ROOT / 'config.yaml'))
N, L, GAMMA, TAU = CFG['model']['N'], CFG['model']['L'], CFG['model']['gamma'], CFG['motif']['graph_tau']
RES = ROOT / 'results'
STATIC = ['No tensor', 'Isotropic', 'Constant anisotropic', 'Structure tensor', 'Original M8', 'Multiscale motif', 'Graph-based motif', 'Adaptive motif', 'Full proposed']
SEEDED = ['Random tensor', 'Shuffled full', 'Phase-randomised full']


def production_dt():
    """Time step of production runs: selected by the time-step study (V21), else the configured value."""
    f = RES / 'timestep_study.json'
    return float(json.load(open(f))['production_dt']) if f.exists() else float(CFG['model']['dt'])


def save(name, obj):
    json.dump(obj, open(RES / name, 'w'), indent=1, default=float)


def make_context(image, rc, labels=None, scales=mx.SCALES):
    """Everything derived from one 128 x 128 region: reference, nodes, graph and the trace-matched tensors."""
    roi = ob.crop(image, rc); roi64 = mt.resample(roi, N)
    ST, _, _ = mt.structure_tensor_A(roi64); tr = mt.norm_mean(ST)
    nodes = mt.build_nodes(roi, N, scales); graph = mg.build(nodes)
    lab = ob.crop(labels, rc) if labels is not None else nodes['ms']['labels'][0]
    T = {'No tensor': None, 'Isotropic': mt.isotropic_A(N, tr), 'Constant anisotropic': mt.constant_A(ST), 'Structure tensor': ST, 'Original M8': mt.m8_tensor(roi, lab, N, target=tr)[0],
         'Multiscale motif': mt.assemble(nodes, None, tr), 'Graph-based motif': at.graph_A(nodes, graph, TAU, tr),
         'Adaptive motif': at.adaptive_A(nodes, graph, tr), 'Full proposed': at.full_A(nodes, graph, TAU, tr)}
    return {'roi': roi, 'roi64': roi64, 'ref': ex.reference(roi64), 'trace': tr, 'nodes': nodes, 'graph': graph, 'T': T, 'rc': list(rc),
            'lab64': nodes['ms']['labels'][0][::2, ::2]}


def seeded_tensor(ctx, name, seed):
    full = ctx['T']['Full proposed']
    return {'Random tensor': lambda: mt.random_A(N, ctx['trace'], 500 + seed), 'Shuffled full': lambda: mt.shuffled_A(full, 900 + seed),
            'Phase-randomised full': lambda: mt.phase_randomised_A(full, 1300 + seed, ctx['trace'])}[name]()


def spec(ctx, name, seed, tensor='auto', ic='obs', gamma=GAMMA, mu=0.0, eta=0.0, tag=None):
    if isinstance(tensor, str):
        tensor = ctx['T'][name] if name in ctx['T'] else seeded_tensor(ctx, name, seed)
    return {'name': name, 'seed': int(seed), 'tensor': tensor, 'ic': ic, 'gamma': gamma if tensor is not None else 0.0, 'mu': mu, 'eta': eta,
            'roi64': ctx['roi64'], 'ref': ctx['ref'], 'tag': tag}


def build_model(specs, dt=None, beta=0.0, fb_trace=0.0, **kw):
    dt = production_dt() if dt is None else dt
    Z = np.zeros((N, N))
    ten = tuple(np.stack([Z if s['tensor'] is None else s['tensor'][j] for s in specs]) for j in range(3))
    g = np.array([s['gamma'] if (s['tensor'] is not None or beta) else 0.0 for s in specs])
    m = NITE(N, L, gamma=g, mu=np.array([s['mu'] for s in specs]), eta=np.array([s['eta'] for s in specs]), tensor=ten, dt=dt,
             beta=beta, fb_trace=fb_trace, fb_rho=CFG['feedback']['rho'], fb_eps=CFG['feedback']['eps'], workers=1, **kw)
    v = np.concatenate([m.initial(s['roi64'], [s['seed']], 0.1, 0.01) if s['ic'] == 'obs' else m.initial(None, [s['seed']], 0.0, 0.1) for s in specs])
    return m, v, ten


def simulate(specs, T0=100.0, T1=400.0, sample=5.0, lyap=True, beta=0.0, fb_trace=0.0, dt=None):
    """Spin-up to T0, then measurement on [T0, T1]: time-averaged observables and (optionally) the largest
    Lyapunov exponent (tangent map; finite differences for the feedback model)."""
    m, v, ten = build_model(specs, dt, beta, fb_trace)
    ref = {k: np.stack([s['ref'][k] for s in specs]) for k in ('phi', 'coh', 'gx', 'gy')}
    v = m.advance(v, T0); acc = {k: [] for k in ('Qobs', 'Qraw', 'Rown', 'E', 'prod', 'diss')}
    every = int(round(sample))

    def hook(i, t, v):
        if (i + 1) % every:
            return
        ux, uy = m.grad(v); A = m.tensor_now(ux, uy)
        acc['Qobs'].append(ex.q_obs(ux, uy, ref)); acc['Qraw'].append(ex.q_raw(ux, uy, ref)); acc['E'].append(m.energy(v))
        g2 = np.mean(ux ** 2 + uy ** 2, axis=(-2, -1)); acc['prod'].append(g2)
        q = np.mean(A[0] * ux * ux + 2 * A[1] * ux * uy + A[2] * uy * uy, axis=(-2, -1)); acc['diss'].append(q)
        with np.errstate(invalid='ignore', divide='ignore'):
            acc['Rown'].append(q / (g2 * np.mean(A[0] + A[2], axis=(-2, -1)) / 2))
    seeds = [s['seed'] for s in specs]
    if lyap:
        f = ca.lyapunov_fd if beta else ca.lyapunov_tangent
        rates, v = f(m, v, seeds, T1 - T0, hook=hook)
    else:
        rates = None
        for i in range(int(round(T1 - T0))):
            v = m.advance(v, 1.0); hook(i, 0.0, v)
    fin = np.isfinite(m.to_real(v)).all(axis=(-2, -1)); out = []
    for b, s in enumerate(specs):
        r = {'name': s['name'], 'seed': s['seed'], 'ic': s['ic'], 'tag': s['tag'], 'finite': bool(fin[b])}
        for k in acc:
            r[k] = float(np.mean([a[b] for a in acc[k]]))
        r['diss_share'] = float(np.mean([s['gamma'] * d[b] for d in acc['diss']]) / max(np.mean([p[b] for p in acc['prod']]), 1e-300))
        if rates is not None:
            r['lam'] = float(rates[:, b].mean()); r['lam_se'] = ca.block_se(rates[:, b])
        out.append(r)
    return out


def _call(args):
    f, chunk, kw = args
    return f(chunk, **kw)


def parallel(f, specs, chunk=200, procs=2, **kw):
    chunks = [specs[i:i + chunk] for i in range(0, len(specs), chunk)]
    if len(chunks) == 1 and procs > 1 and len(specs) > 8:
        h = (len(specs) + 1) // 2; chunks = [specs[:h], specs[h:]]
    with mp.get_context('fork').Pool(min(procs, len(chunks))) as pool:
        res = pool.map(_call, [(f, c, kw) for c in chunks], chunksize=1)
    return [r for part in res for r in part]


# ------------------------------------------------------------------ E1 long runs
def long_chunk(specs, T=5000, beta=0.0, fb_trace=0.0, snap_every=5, sub=2):
    m, v, ten = build_model(specs, None, beta, fb_trace); B = len(specs); seeds = [s['seed'] for s in specs]
    cps = set(CFG['checkpoints']); mon = {}
    ser = {k: np.zeros((T, B), np.float32) for k in ('E', 'highk', 'rate', 'entropy', 'lam')}
    snaps = np.zeros((B, T // snap_every, N // sub, N // sub), np.float32); bud = {}
    d0 = 1e-7; w = v + d0 * ca._noise(m, 10_000 + np.array(seeds)); n = int(round(1.0 / m.dt)); t0 = time.time()
    for t in range(1, T + 1):
        for _ in range(n):
            v = m.step(v); w = m.step(w)
        d = np.sqrt(m.mean2(w - v)); ser['lam'][t - 1] = np.log(d / d0); w = v + (w - v) * (d0 / d)[..., None, None]
        ser['E'][t - 1] = m.energy(v); ser['highk'][t - 1] = m.highk_fraction(v); ser['rate'][t - 1] = m.rel_rate(v); ser['entropy'][t - 1] = m.spectral_entropy(v)
        if t % snap_every == 0:
            snaps[:, t // snap_every - 1] = m.to_real(v)[:, ::sub, ::sub]
            if t > 100:
                b = m.energy_budget(v)
                for k, x in b.items():
                    bud.setdefault(k, []).append(np.broadcast_to(x, (B,)).copy())
        if t in cps:
            mon[t] = m.monitor(v)
        if t % 500 == 0:
            print(f'  long chunk beta={beta} t={t} {time.time() - t0:.0f}s', flush=True)
    return [{'name': s['name'], 'seed': s['seed'], 'tag': s['tag'], 'series': {k: x[:, b] for k, x in ser.items()}, 'snaps': snaps[b],
             'budget': {k: float(np.mean([x[b] for x in a])) for k, a in bud.items()},
             'monitor': {t: {k: (x[b] if isinstance(x, list) else x) for k, x in c.items()} for t, c in mon.items()}} for b, s in enumerate(specs)]


def classify_long(r, window=500, snap_every=5):
    s = r['series']; T = len(s['E']); out = []; ref_ent = float(np.mean(s['entropy'][100:window]))
    for a in range(0, T, window):
        sl = slice(max(a, 100) if a == 0 else a, a + window)
        ind = ca.classify(s['lam'][sl], s['rate'][sl], r['snaps'][sl.start // snap_every:sl.stop // snap_every], float(snap_every), s['entropy'][sl], ref_ent, s['highk'][sl])
        ind['window'] = [sl.start, sl.stop]; ind['E_mean'] = float(np.mean(s['E'][sl])); ind['E_max'] = float(np.max(s['E'][sl])); out.append(ind)
    return out


def e1_long(ctx, seeds=(1, 2, 3), T=5000, beta=0.5):
    cT = ctx['T']
    models = [('KS', None, 0.0, 0.0), ('Anisotropic KS (constant tensor)', mt.constant_A(cT['Structure tensor']), 0.0, 0.0),
              ('NITE (structure tensor)', cT['Structure tensor'], 0.0, 0.0), ('NITE-Omega (M8, mu = 0.1)', cT['Original M8'], 0.1, 0.0),
              ('Multiscale motif NITE', cT['Multiscale motif'], 0.0, 0.0), ('Graph-coupled motif NITE', cT['Graph-based motif'], 0.0, 0.0),
              ('Adaptive motif NITE', cT['Adaptive motif'], 0.0, 0.0), ('Full proposed NITE', cT['Full proposed'], 0.0, 0.0),
              ('NITE + cubic saturation (eta = 0.1)', cT['Structure tensor'], 0.0, 0.1)]
    specs = [spec(ctx, n, s, tensor=A, mu=mu, eta=eta) for n, A, mu, eta in models for s in seeds]
    fb = [spec(ctx, 'Dynamic feedback NITE (beta = %.2f)' % beta, s, tensor=cT['Full proposed']) for s in seeds]
    plain = [q for q in specs if q['eta'] == 0]; cubic = [q for q in specs if q['eta'] != 0]; h = (len(plain) + 1) // 2      # the cubic model has its own batch (padded transforms)
    jobs = [(long_chunk, plain[:h], {'T': T}), (long_chunk, plain[h:], {'T': T}), (long_chunk, cubic, {'T': T}), (long_chunk, fb, {'T': T, 'beta': beta, 'fb_trace': ctx['trace']})]
    with mp.get_context('fork').Pool(2) as pool:
        res = [r for p in pool.map(_call, jobs, chunksize=1) for r in p]
    summ = []
    for r in res:
        w = classify_long(r); s = r['series']; lam = s['lam'][500:]
        summ.append({'name': r['name'], 'seed': r['seed'], 'windows': w, 'lam_500_5000': float(lam.mean()), 'lam_se': ca.block_se(lam, 50),
                     'E_median': float(np.median(s['E'][100:])), 'E_max': float(s['E'].max()), 'E_min_after_100': float(s['E'][100:].min()),
                     'budget': r['budget'], 'budget_residual_rel': float(abs(sum(r['budget'].values())) / sum(abs(x) for x in r['budget'].values())),
                     'monitor': r['monitor'], 'regimes': [x['regime'] for x in w]})
    save('long_runs.json', summ)
    np.savez_compressed(RES / 'long_runs_series.npz', names=np.array([r['name'] for r in res]), seeds=np.array([r['seed'] for r in res]),
                        **{k: np.stack([r['series'][k] for r in res]) for k in ('E', 'highk', 'rate', 'entropy', 'lam')},
                        snaps=np.stack([r['snaps'][:, ::1, ::1] for r in res])[:, ::2].astype(np.float16))
    return summ


# ------------------------------------------------------------------ E2 stabilisers
def stab_chunk(specs, T=1000, lowk=(0.0, 0.0), efb=(0.0, 1.0)):
    m, v, ten = build_model(specs, None, lowk=lowk, efb=efb); B = len(specs); seeds = [s['seed'] for s in specs]
    d0 = 1e-7; w = v + d0 * ca._noise(m, 10_000 + np.array(seeds)); n = int(round(1.0 / m.dt))
    ser = {k: np.zeros((T, B), np.float32) for k in ('E', 'highk', 'rate', 'entropy', 'lam')}; snaps = np.zeros((B, 80, N // 2, N // 2), np.float32)
    for t in range(1, T + 1):
        for _ in range(n):
            v = m.step(v); w = m.step(w)
        d = np.sqrt(m.mean2(w - v)); ser['lam'][t - 1] = np.log(d / d0); w = v + (w - v) * (d0 / d)[..., None, None]
        ser['E'][t - 1] = m.energy(v); ser['highk'][t - 1] = m.highk_fraction(v); ser['rate'][t - 1] = m.rel_rate(v); ser['entropy'][t - 1] = m.spectral_entropy(v)
        if t > T - 400 and t % 5 == 0:
            snaps[:, (t - (T - 400)) // 5 - 1] = m.to_real(v)[:, ::2, ::2]
    out = []
    for b, s in enumerate(specs):
        sl = slice(T - 400, T); ent_ref = float(np.mean(ser['entropy'][100:300, b]))
        ind = ca.classify(ser['lam'][sl, b], ser['rate'][sl, b], snaps[b], 5.0, ser['entropy'][sl, b], ent_ref, ser['highk'][sl, b])
        E = ser['E'][100:, b]
        out.append({'name': s['name'], 'seed': s['seed'], 'lam_100_1000': float(ser['lam'][100:, b].mean()), 'lam_se': ca.block_se(ser['lam'][100:, b], 50),
                    'lam_last400': ind['exponent'], 'regime': ind['regime'], 'indicators': ind, 'E_mean': float(E.mean()), 'E_max_over_median': float(E.max() / np.median(E)),
                    'umax_final': float(np.abs(m.to_real(v[b])).max()), 'finite': bool(np.isfinite(m.to_real(v[b])).all())})
    return out


def e2_stabilisers(ctx, seeds=range(1, 11), T=1000):
    ST = ctx['T']['Structure tensor']
    var = [('KS', None, 0, 0), ('NITE', ST, 0, 0)]
    var += [('NITE + linear damping (mu = %.2f)' % mu, ST, mu, 0) for mu in (0.05, 0.10, 0.15, 0.20)]
    var += [('NITE + cubic (eta = %.4g)' % eta, ST, 0, eta) for eta in (0.01, 0.03, 0.0625, 0.10, 0.30)]
    var += [('NITE + linear + cubic (mu = 0.05, eta = 0.03)', ST, 0.05, 0.03)]
    specs = [spec(ctx, n, s, tensor=A, mu=mu, eta=eta) for n, A, mu, eta in var for s in seeds]
    plain = [q for q in specs if q['eta'] == 0]; cubic = [q for q in specs if q['eta'] != 0]        # cubic runs need padded transforms: own batches
    res = parallel(stab_chunk, plain, chunk=30, T=T) + parallel(stab_chunk, cubic, chunk=30, T=T)
    lk = [spec(ctx, 'NITE + low-wavenumber damping (0.3 on |k| < 0.5)', s, tensor=ST) for s in seeds]
    ef = [spec(ctx, 'NITE + energy feedback (kappa = 0.5, E0 = 2)', s, tensor=ST) for s in seeds]
    with mp.get_context('fork').Pool(2) as pool:
        a, b = pool.map(_call, [(stab_chunk, lk, {'T': T, 'lowk': (0.3, 0.5)}), (stab_chunk, ef, {'T': T, 'efb': (0.5, 2.0)})], chunksize=1)
    save('stabilisers.json', res + a + b)
    return res + a + b


# ------------------------------------------------------------------ E0 / E3 tensors
def e0_development(ctx, seeds=range(1001, 1011)):
    base = parallel(simulate, [spec(ctx, 'Full proposed', s) for s in seeds], T0=60.0, T1=300.0)
    out = {'static': base}
    for beta in CFG['feedback']['beta_candidates']:
        out['beta=%.2f' % beta] = parallel(simulate, [spec(ctx, 'Full proposed', s) for s in seeds], T0=60.0, T1=300.0, beta=beta, fb_trace=ctx['trace'])
    save('development_feedback.json', out)
    return out


def e3_tensors(ctx, ctx1, seeds=range(1, 31), ics=('obs', 'rand'), beta=0.5):
    """Thirteen static configurations and the feedback model, paired by seed, for two kinds of initial state."""
    specs = []
    for ic in ics:
        for s in seeds:
            specs += [spec(ctx, n, s, ic=ic) for n in STATIC + SEEDED]
            specs.append(spec(ctx, 'Full single-scale', s, tensor=ctx1['T']['Full proposed'], ic=ic))
    res = parallel(simulate, specs, chunk=70)
    save('tensor_study.json', res)                              # static configurations are stored before the feedback runs
    fb = [spec(ctx, 'Full + dynamic feedback', s, tensor=ctx['T']['Full proposed'], ic=ic) for ic in ics for s in seeds]
    res += parallel(simulate, fb, beta=beta, fb_trace=ctx['trace'])
    save('tensor_study.json', res)
    return res


# ------------------------------------------------------------------ E4 ablations and matched deletions
def e4_ablation(ctx, seeds=range(1, 31)):
    nodes, graph, tr, full = ctx['nodes'], ctx['graph'], ctx['trace'], ctx['T']['Full proposed']
    specs = [spec(ctx, 'Full proposed', s, tag='full') for s in seeds]
    for f in mx.FAMILIES:
        A = at.full_A(nodes, graph, TAU, tr, exclude=(f,))
        specs += [spec(ctx, 'without ' + f, s, tensor=A, tag='leave-one-motif-out') for s in seeds]
    for fac in at.FACTORS:
        A = at.full_A(nodes, graph, TAU, tr, drop=(fac,))
        specs += [spec(ctx, 'weights without ' + fac, s, tensor=A, tag='leave-one-factor-out') for s in seeds]
    fg = ctx['lab64'] > 0; regions = {}
    for k, f in enumerate(mx.FAMILIES, start=1):
        reg = ctx['lab64'] == k
        if reg.sum() < 8:
            continue
        regions[f] = int(reg.sum())
        for s in seeds:
            specs.append(spec(ctx, 'delete ' + f, s, tensor=ex.delete(full, reg), tag='deletion'))
            for kind in ex.CONTROL_KINDS:
                rng = np.random.default_rng([7000 + s, k, ex.CONTROL_KINDS.index(kind)])
                ctl = ex.matched_control(reg, kind, rng, A=full, ref=ctx['ref'], foreground=fg)
                specs.append(spec(ctx, f'control {kind} {f}', s, tensor=ex.delete(full, ctl), tag='control'))
    res = parallel(simulate, specs, chunk=80, T0=80.0, T1=200.0, lyap=False)
    save('ablation.json', {'region_pixels': regions, 'runs': res})
    return res


# ------------------------------------------------------------------ E5 Lyapunov spectrum
def spectrum_one(args):
    name, A, mu, roi64, k, T = args
    m = NITE(N, L, gamma=GAMMA if A is not None else 0.0, mu=mu, tensor=A, workers=1, dt=production_dt())
    v = m.advance(m.initial(roi64, [1])[0], 100.0)
    sp, hist, _ = ca.lyapunov_spectrum(m, v, k, T)
    return {'name': name, 'spectrum': sp.tolist(), 'history': hist.tolist(), 'kaplan_yorke': ca.kaplan_yorke(sp), 'n_positive': int((sp > 0).sum()),
            'ks_entropy_bound': float(sp[sp > 0].sum()), 'k': k, 'T': T}


def e5_spectrum(ctx, k=64, T=300.0):
    cT = ctx['T']
    jobs = [('KS', None, 0.0), ('NITE (structure tensor)', cT['Structure tensor'], 0.0), ('NITE-Omega (M8, mu = 0.1)', cT['Original M8'], 0.1), ('Full proposed NITE', cT['Full proposed'], 0.0)]
    with mp.get_context('fork').Pool(2) as pool:
        res = pool.map(spectrum_one, [(n, A, mu, ctx['roi64'], k, T) for n, A, mu in jobs], chunksize=1)
    save('lyapunov_spectrum.json', res)
    return res


# ------------------------------------------------------------------ E6 independent regions and observations
def e6_regions(contexts, seeds=range(1, 11)):
    """contexts: list of (observation name, region label, context).  Random initial states only."""
    specs = []
    for obs, lab, c in contexts:
        for n in ('No tensor', 'Structure tensor', 'Original M8', 'Full proposed'):
            specs += [spec(c, n, s, ic='rand', tag=f'{obs}|{lab}') for s in seeds]
    res = parallel(simulate, specs, chunk=80, T0=60.0, T1=300.0, lyap=False)
    save('region_study.json', res)
    return res


# ------------------------------------------------------------------ E7 sensitivity (development seeds)
def e7_sensitivity(ctx, seeds=range(1001, 1011)):
    nodes, graph, tr = ctx['nodes'], ctx['graph'], ctx['trace']; specs = []
    for f in mx.FAMILIES:
        for w in (0.8, 1.2):
            A = at.full_A(nodes, graph, TAU, tr, fam_w={f: w})
            specs += [spec(ctx, f'{f} x{w}', s, tensor=A, tag='local') for s in seeds]
    specs += [spec(ctx, 'Full proposed', s, tag='local') for s in seeds]
    X = ex.latin_hypercube(64, 8, 0.0, 2.0, seed=11)
    for i, row in enumerate(X):
        A = at.full_A(nodes, graph, TAU, tr, fam_w=dict(zip(mx.FAMILIES, row)))
        specs += [spec(ctx, f'lhs{i}', s, tensor=A, tag='global') for s in list(seeds)[:4]]
    for tau in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        specs += [spec(ctx, f'tau={tau}', s, tensor=at.full_A(nodes, graph, tau, tr), tag='tau') for s in seeds]
    for g in (0.25, 0.5, 1.0):
        for n in ('Structure tensor', 'Full proposed'):
            specs += [spec(ctx, f'{n} gamma={g}', s, tensor=ctx['T'][n], gamma=g, tag='gamma') for s in seeds]
    res = parallel(simulate, specs, chunk=80, T0=60.0, T1=300.0, lyap=False)
    save('sensitivity.json', {'lhs': X.tolist(), 'families': mx.FAMILIES, 'runs': res})
    return res


# ------------------------------------------------------------------ E8 alternative matchings
def e8_matching(ctx, seeds=range(1, 31)):
    nodes, graph = ctx['nodes'], ctx['graph']; ST = ctx['T']['Structure tensor']; specs = []
    for kind in ('frobenius', 'spectral'):
        tgt = mt.norm_mean(ST, kind)
        ten = {'Structure tensor': ST, 'Original M8': mt.rescale(ctx['T']['Original M8'], tgt, kind), 'Multiscale motif': mt.assemble(nodes, None, tgt, kind=kind),
               'Full proposed': at.full_A(nodes, graph, TAU, tgt, kind=kind)}
        for n, A in ten.items():
            specs += [spec(ctx, n, s, tensor=A, tag=kind) for s in seeds]
    res = parallel(simulate, specs, chunk=80, T0=60.0, T1=300.0, lyap=False)
    save('matching_study.json', res)
    return res


# ------------------------------------------------------------------ E9 exploratory variant: product (concentrating) weights
def product_tensor(c, kind='trace'):
    ST = c['T']['Structure tensor']
    return at.full_A(c['nodes'], c['graph'], TAU, mt.norm_mean(ST, kind), kind=kind, mode='product')


def e9_product(ctx, contexts, seeds=range(1, 31), region_seeds=range(1, 11)):
    """Full tensor with product weights: development region (30 seeds, both initial states, with exponent;
    Frobenius-matched version without) and every region of the region study (10 seeds, random initial state)."""
    A = product_tensor(ctx); specs = [spec(ctx, 'Full, product weights', s, tensor=A, ic=ic) for ic in ('obs', 'rand') for s in seeds]
    dev = parallel(simulate, specs, chunk=30)
    fro = parallel(simulate, [spec(ctx, 'Full, product weights (Frobenius-matched)', s, tensor=product_tensor(ctx, 'frobenius'), tag='frobenius') for s in seeds]
                   + [spec(ctx, 'Structure tensor', s, tag='frobenius') for s in seeds], chunk=30, lyap=False)
    reg = []
    for obs, lab, c in contexts:
        reg += [spec(c, 'Full, product weights', s, tensor=product_tensor(c), ic='rand', tag=f'{obs}|{lab}') for s in region_seeds]
    reg = parallel(simulate, reg, chunk=60, T0=60.0, T1=300.0, lyap=False)
    ref = ctx['ref']; al = lambda T: float(np.sum(ref['coh'] * ((T[0] - T[2]) * np.cos(2 * ref['phi']) + 2 * T[1] * np.sin(2 * ref['phi']))) / np.sum(ref['coh']))
    save('product_study.json', {'development': dev, 'frobenius': fro, 'regions': reg, 'alpha': al(A), 'alpha_structure': al(ctx['T']['Structure tensor']),
                                'norms': {k: {'product': mt.norm_mean(A, k), 'structure': mt.norm_mean(ctx['T']['Structure tensor'], k), 'full': mt.norm_mean(ctx['T']['Full proposed'], k)} for k in ('trace', 'frobenius', 'spectral')}})
    return dev
