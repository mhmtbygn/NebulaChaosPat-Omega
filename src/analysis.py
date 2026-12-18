"""Image-level studies (regions, CCI-Omega, raw bits, explanations) and table construction from result files."""
import sys, json, pathlib, multiprocessing as mp
import numpy as np, yaml
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import observation as ob, experiments as E, multiscale_tensor as mt, motif_graph as mg, adaptive_tensor as at, motif_extractor as mx
import complexity_index as cc, randomness_analysis as ra, topology_analysis as ta, explainability as ex, statistical_analysis as sa, chaos_analysis as ca
from spectral_solver import NITE

CFG = yaml.safe_load(open(ROOT / 'config.yaml')); RES = ROOT / 'results'; TAB = ROOT / 'tables'; N, L = 64, 32.0
OBS = {'Crab Nebula (JWST NIRCam + MIRI composite)': {'file': 'observation_crab.npz', 'n_test': 5, 'instrument': 'JWST NIRCam + MIRI', 'product': 'public release colour composite, Rec. 709 luma, 8x area-averaged (uncalibrated)',
                                                         'access': 'https://webbtelescope.org/contents/media/images/2023/137/01HBBMDH0RM3XZ1HQ66DYCZ91H', 'licence': 'NASA/ESA/CSA/STScI public release image; credit NASA, ESA, CSA, STScI, T. Temim (Princeton University)'},
       'Horsehead Nebula (DSS2 red)': {'file': 'horsehead_dss2_red.fits', 'n_test': 3, 'instrument': 'UK Schmidt Telescope, IIIaF plate + OG590 (SERC-ER survey), digitised by STScI',
                                       'product': 'FITS, photographic density with plate solution (not flux-calibrated)', 'access': 'https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/HorseHead.fits',
                                       'licence': 'Digitized Sky Survey, STScI/AURA and AAO/ROE; free for scientific use with acknowledgement'},
       'W5 star-forming region (WISE 12 micron)': {'file': 'w5_wise_12um.fits', 'n_test': 3, 'instrument': 'WISE W3 (12 micron), all-sky release', 'product': 'FITS atlas image cut-out, 0.003 deg per pixel, survey units (DN)',
                                                   'access': 'https://raw.githubusercontent.com/glue-viz/glue-example-data/master/Astronomy/W5/w5.fits', 'licence': 'NASA/IPAC WISE data, public domain'}}


def load_observation(name):
    f = ROOT / 'data' / OBS[name]['file']
    if f.suffix == '.npz':
        x, lab = ob.load_crab(); return x, lab, {'file': f.name, 'sha256': ob.sha256_file(f), 'working_shape': list(x.shape)}
    x, meta = ob.load_image(f, downsample=1)
    return x, None, meta


def region_contexts(write=True):
    """Contexts of the development region and of the independent test regions of every observation."""
    out = []; man = {}
    for name, info in OBS.items():
        x, lab, meta = load_observation(name); tau = ob.signal_threshold(x)
        excl = (tuple(CFG['observation']['development_roi']),) if lab is not None else ()
        cand = [(float((ob.crop(x, rc) > tau).mean()), float(ob.crop(x, rc).std()), rc) for rc in ob.tiles(x) if rc not in excl]
        cand.sort(key=lambda t: (-round(t[0], 6), -t[1]))
        rois = [c[2] for c in cand[:info['n_test']]]
        if lab is not None:
            out.append((name, 'development', E.make_context(x, CFG['observation']['development_roi'], lab)))
        out += [(name, f'test {i + 1}', E.make_context(x, rc, lab)) for i, rc in enumerate(rois)]
        man[name] = dict(info, **meta, signal_threshold=tau, test_regions=[list(r) for r in rois], region_size=128,
                         preprocessing='percentile clipping (0.5, 99.5) to [0, 1]; 128 x 128 regions on the tile grid; area-averaged to 64 x 64 for the tensor')
    if write:
        json.dump({'observations': man, 'acquisition_log': json.load(open(ROOT / 'data' / 'acquisition_log.json'))}, open(RES / 'dataset_manifest.json', 'w'), indent=1, default=float)
    return out


# ------------------------------------------------------------------ CCI-Omega
SUBSETS = {'C only': ['C'], 'K only': ['K'], 'C + K': ['C', 'K'], 'G only': ['G'], 'Psi only': ['Psi'], 'C + K + G + Psi (CCI-Omega)': cc.STRUCTURE}


def _cci_one(args):
    cls, rep, x = args
    r = cc.cci_omega(x, CFG['cci']['window'], CFG['cci']['surrogates'], seed=rep)
    r['ablation'] = cc.ablation(r, SUBSETS); r.pop('_comp'); r.pop('_surr'); r.update({'class': cls, 'realisation': rep})
    return r


def big_regions(x, n, size=256):
    tau = ob.signal_threshold(x)
    cand = sorted([(-round(float((x[r:r + size, c:c + size] > tau).mean()), 6), -float(x[r:r + size, c:c + size].std()), r, c)
                   for r in range(0, x.shape[0] - size + 1, size) for c in range(0, x.shape[1] - size + 1, size)])
    return [x[r:r + size, c:c + size] for _, _, r, c in cand[:n]]


def chaotic_patterns(n=5, size=256):
    m = NITE(size, size / 2.0, workers=2); v = m.advance(m.initial(None, 9000 + np.arange(n), 0.0, 0.1), 100.0)
    u = m.to_real(v); return [(a - a.min()) / np.ptp(a) for a in u]


def cci_study():
    crab = big_regions(ob.load_crab()[0], 6); jobs = []
    gen = {'White noise': lambda s: cc.spectral_noise(256, 0, s), 'Pink noise': lambda s: cc.spectral_noise(256, 1, s), 'Brownian noise': lambda s: cc.spectral_noise(256, 2, s),
           'Gaussian random field': lambda s: cc.gaussian_random_field(256, 3.0, s), 'Phase-randomised Crab': lambda s: ob.normalise(cc.phase_randomised(crab[s], 70 + s), 0, 100),
           'IAAFT surrogate of Crab': lambda s: cc.iaaft(crab[s], 80 + s), 'Pixel-shuffled Crab': lambda s: np.random.default_rng(90 + s).permutation(crab[s].ravel()).reshape(256, 256),
           'Periodic texture': lambda s: cc.periodic_texture(256, s), 'Synthetic filament network': lambda s: cc.filament_network(256, s)}
    for cls, f in gen.items():
        jobs += [(cls, s, f(s)) for s in range(5)]
    jobs += [('Synthetic chaotic pattern (KS)', s, x) for s, x in enumerate(chaotic_patterns())]
    jobs += [('Real: Crab Nebula', s, x) for s, x in enumerate(crab)]
    for name, short in (('Horsehead Nebula (DSS2 red)', 'Real: Horsehead Nebula'), ('W5 star-forming region (WISE 12 micron)', 'Real: W5 region')):
        jobs += [(short, s, x) for s, x in enumerate(big_regions(load_observation(name)[0], 3))]
    with mp.get_context('fork').Pool(2) as pool:
        res = pool.map(_cci_one, jobs, chunksize=1)
    json.dump(res, open(RES / 'cci_study.json', 'w'), indent=1, default=float)
    return res


# ------------------------------------------------------------------ raw bits
def _frames_chunk(args):
    seeds, A, roi64, t0, t1, step = args
    m = NITE(N, L, gamma=0.5, tensor=A, workers=1, dt=E.production_dt()); v = m.advance(m.initial(roi64, seeds), float(t0))
    F = np.zeros((len(seeds), t1 - t0, N // step, N // step), np.float32)
    for t in range(t1 - t0):
        v = m.advance(v, 1.0); F[:, t] = m.to_real(v)[:, ::step, ::step]
    return F


def bits_study():
    b = CFG['bits']; x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab)
    seeds = 5000 + np.arange(1, b['n_trajectories'] + 1); h = len(seeds) // 2
    with mp.get_context('fork').Pool(2) as pool:
        parts = pool.map(_frames_chunk, [(s, ctx['T']['Full proposed'], ctx['roi64'], b['t_start'], b['t_end'], b['grid_step']) for s in (seeds[:h], seeds[h:])], chunksize=1)
    F = np.concatenate(parts); dx = L / N * b['grid_step']; dt = b['frame_interval']
    sc = ra.correlation_scales(F[:32], dx, dt); s_xi = int(np.ceil(2 * sc['xi'] / dx)); t_c = int(np.ceil(2 * sc['tau_c'] / dt))
    T_tot = F.shape[0] * F.shape[1] * dt; out = {'correlation': {'xi': sc['xi'], 'tau_c': sc['tau_c'], 'site_spacing_points': s_xi, 'frame_spacing': t_c, 'dx': dx},
                                                 'spatial_acf': sc['spatial'], 'temporal_acf': sc['temporal'][:100]}
    lab_frames = np.array([[mx.label_field(f)[0] for f in tr[::t_c]] for tr in F])
    flow = lab_frames[:, :, ::s_xi, ::s_xi] == 7; motif_bits = (F[:, ::t_c, ::s_xi, ::s_xi] > 0)[flow].astype(np.uint8)
    schemes = {'Dense threshold': ra.extract(F, 'threshold', 1, 1), 'Spatially sparse': ra.extract(F, 'threshold', s_xi, 1), 'Temporal decorrelation': ra.extract(F, 'threshold', 1, t_c),
               'Correlation-length-based': ra.extract(F, 'threshold', s_xi, t_c), 'Independent trajectories': ra.extract(F, 'interleaved', s_xi, t_c),
               'Motif-region-based (flow pixels)': motif_bits, 'Local ordinal comparison': ra.extract(F, 'ordinal', s_xi, t_c), 'Return-order': ra.extract(F, 'return_order', s_xi, t_c)}
    rows = []
    for name, bits in schemes.items():
        r = ra.battery(bits[:20_000_000]); r.update({'stream': name, 'bits_total': int(bits.size), 'yield_bits_per_time_unit': float(bits.size / T_tot)}); rows.append(r)
    dense = schemes['Dense threshold']
    for name, bits in (('Dense threshold + SHA-256 (2:1)', ra.sha_condition(dense[:8_000_000])), ('SHA-256 of a counter (no entropy)', ra.sha_counter_bits(4_000_000)),
                       ('NumPy PCG64 reference', np.random.default_rng(1).integers(0, 2, 4_000_000).astype(np.uint8))):
        r = ra.battery(bits); r.update({'stream': name, 'bits_total': int(bits.size), 'yield_bits_per_time_unit': float('nan')}); rows.append(r)
    out['streams'] = rows; grid = []
    for sp in (1, 2, 4, 8, 16):
        for tm in (1, 2, 5, 10, 20, 40):
            bits = ra.extract(F, 'threshold', sp, tm); r = ra.battery(bits[:4_000_000])
            grid.append({'space': sp, 'time': tm, 'bits_total': int(bits.size), 'yield': float(bits.size / T_tot), 'lag1_corr': r['lag1_corr'], 'min_entropy_markov': r['min_entropy_markov'],
                         'mutual_information_lag1': r['mutual_information_lag1'], 'tests_passed_of_6': r['tests_passed_of_6']})
    out['tradeoff'] = grid
    json.dump(out, open(RES / 'bits_study.json', 'w'), indent=1, default=float)
    d = RES / 'nist'; d.mkdir(exist_ok=True)
    for name, bits in (('raw_dense', dense[:100_000_000]), ('sha256_counter', ra.sha_counter_bits(100_000_000))):
        if bits.size >= 100_000_000:
            (d / f'{name}.txt').write_bytes((bits + 48).astype(np.uint8).tobytes())
    return out


# ------------------------------------------------------------------ explanations
def explain_study():
    x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab); nodes, graph, tr = ctx['nodes'], ctx['graph'], ctx['trace']
    coeff = at.full_coeff(nodes, graph, E.TAU); parts = mt.node_contributions(nodes, coeff); full_raw = mt.assemble(nodes, coeff); kappa = tr / mt.norm_mean(full_raw)
    parts = {f: tuple(kappa * t for t in A) for f, A in parts.items()}; share = ex.trace_share(parts)
    fac = at.factors(nodes, graph); lifted = mg.lift(nodes, graph, E.TAU)
    fparts = {k: tuple(kappa * t for t in mt.assemble(nodes, fac[k] / len(at.FACTORS) * lifted)) for k in at.FACTORS}
    import validation_suite as vs
    m = NITE(N, L, gamma=0.5, tensor=ctx['T']['Full proposed'], dt=E.production_dt()); V = vs.band_basis(m); n = len(V)
    B = m.to_real(V).reshape(n, -1); M = B @ m.to_real(m.linear_operator(V)).reshape(n, -1).T / (N * N); ev, vec = np.linalg.eigh((M + M.T) / 2)
    psi = (vec[:, -1] @ B).reshape(N, N); px, py = m.grad(m.to_hat(psi)); g2 = float(np.mean(px ** 2 + py ** 2))
    lin = {f: float(-0.5 * np.mean(A[0] * px * px + 2 * A[1] * px * py + A[2] * py * py)) for f, A in parts.items()}
    v = m.advance(m.initial(ctx['roi64'], [1])[0], 100.0); acc = {f: [] for f in parts}; snaps = []
    for _ in range(40):
        v = m.advance(v, 5.0); ux, uy = m.grad(v); q = ex.quadratic_share(parts, ux, uy); snaps.append(m.to_real(v))
        for f in parts:
            acc[f].append(q[f])
    labs = np.array([mx.label_field(s)[0] for s in snaps]); hist = np.bincount(labs.ravel(), minlength=9) / labs.size
    tc = np.zeros((9, 9))
    for a, b in zip(labs[:-1], labs[1:]):
        np.add.at(tc, (a.ravel(), b.ravel()), 1)
    topo = {'observation': ta.summary(ctx['roi64']), 'simulated_full': ta.summary(snaps[-1])}
    m0 = NITE(N, L, dt=E.production_dt()); v0 = m0.advance(m0.initial(ctx['roi64'], [1])[0], 300.0); topo['simulated_ks'] = ta.summary(m0.to_real(v0))
    out = {'families': mx.FAMILIES, 'factors': at.FACTORS, 'kappa': kappa, 'mean_trace_share': {f: float(np.mean(A[0] + A[2]) / tr) for f, A in parts.items()},
           'factor_trace_share': {k: float(np.mean(A[0] + A[2]) / tr) for k, A in fparts.items()},
           'pixel_share_base_scale': {f: float((ctx['lab64'] == i + 1).mean()) for i, f in enumerate(mx.FAMILIES)},
           'lambda_max': float(ev[-1]), 'lambda_max_no_tensor': float(np.max(m.K2 - m.K2 ** 2)), 'leading_mode_gradient_energy': g2, 'linear_rate_contribution': lin,
           'dissipation_share': {f: float(np.mean(a)) for f, a in acc.items()}, 'simulated_motif_histogram': hist.tolist(),
           'temporal_transition_asymmetry': float(np.abs(tc - tc.T).sum() / np.abs(tc + tc.T).sum()),
           'graph': {'W': graph['W'].tolist(), 'centrality': graph['centrality'].tolist(), 'degree': graph['degree'].tolist(), 'count': graph['count'].tolist(),
                     'family_matrix': mg.family_matrix(graph).tolist(), 'relations_family': {k: R.reshape(3, 8, 3, 8).mean(axis=(0, 2)).tolist() for k, R in graph['relations'].items()},
                     'L_sym_eigenvalues': graph['L_sym_eigenvalues'].tolist(), 'spectral_entropy': graph['spectral_entropy'], 'node_family': nodes['family'], 'node_scale': nodes['scale']},
           'topology': topo, 'bottleneck_obs_vs_full_H1': ta.bottleneck(ctx['roi64'], snaps[-1]), 'bottleneck_obs_vs_ks_H1': ta.bottleneck(ctx['roi64'], m0.to_real(v0))}
    json.dump(out, open(RES / 'explain.json', 'w'), indent=1, default=float)
    np.savez_compressed(RES / 'explain_maps.npz', roi=ctx['roi'], roi64=ctx['roi64'], lab=ctx['nodes']['ms']['labels'], lab64=ctx['lab64'],
                        share=np.array([share[f] for f in mx.FAMILIES]), weights=at.weights(nodes, graph), factor_maps=np.array([fac[k].mean(0) for k in at.FACTORS]),
                        psi=psi, snaps=np.array(snaps[-8:]), pixel_persistence=ta.superlevel_h0(ctx['roi64'])[1], phi_ref=ctx['ref']['phi'], coh_ref=ctx['ref']['coh'],
                        tensors=np.array([ctx['T'][k] for k in ('Structure tensor', 'Original M8', 'Multiscale motif', 'Graph-based motif', 'Adaptive motif', 'Full proposed')]))
    return out


# ------------------------------------------------------------------ tables (built from result files only)
ORDER = ['No tensor', 'Isotropic', 'Constant anisotropic', 'Random tensor', 'Structure tensor', 'Original M8', 'Multiscale motif', 'Graph-based motif', 'Adaptive motif', 'Full single-scale',
         'Full proposed', 'Shuffled full', 'Phase-randomised full', 'Full + dynamic feedback']


def _ms(x, d=3):
    x = np.asarray(x, float); return f'{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}'


def _p(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def _ci(r, d=3):
    return f"{r['median_diff']:.{d}f} [{r['ci_lo']:.{d}f}, {r['ci_hi']:.{d}f}]"


def write(name, header, rows):
    import csv
    with open(TAB / name, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def by(runs, key, sel=lambda r: True):
    """{name: array ordered by seed} of field `key`."""
    d = {}
    for r in runs:
        if sel(r):
            d.setdefault(r['name'], []).append((r['seed'], r[key]))
    return {k: np.array([v for _, v in sorted(a)]) for k, a in d.items()}


def load(name):
    return json.load(open(RES / name))


def make_tables():
    TAB.mkdir(exist_ok=True); V = {}
    # ---- validation
    val = load('validation.json'); key = {'V01': 'max_error', 'V09': 'rel_L2_error', 'V16': 'max_rel_error', 'V19': 'max_abs_diff'}
    def brief(t):
        m = t['metrics']; i = t['id']
        if i in key: return f"{m[key[i]]:.1e}"
        if i == 'V02': return f"defect {m['worst']:.0e} (initial, stages, 2000 steps)"
        if i == 'V03': return f"{m['parseval_defect']:.1e}"
        if i == 'V04': return f"ETDRK4 {m['etdrk4_max_mean']:.1e}; CNAB2 {m['cnab2_mean']:.1e}"
        if i == 'V05': return f"identity {m['identity_rel']:.1e}; dE/dt {m['time_derivative_rel']:.1e}"
        if i == 'V06': return f"mode {m['mode_rel_error']:.1e}; covariance {m['covariance_rel_error']:.1e}"
        if i == 'V07': return f"{m['max_abs_error']:.1e}"
        if i == 'V08': return '; '.join(f"{k} {v['lambda_max']:.4f} in [{v['lower']:.4f}, {v['upper']:.4f}]" for k, v in m.items() if k in ('ST', 'FULL')) + f"; symmetry {max(v['symmetry_defect'] for v in m.values()):.0e}"
        if i == 'V10': return ', '.join(f"N={k}: {v:.1e}" for k, v in m['errors'].items())
        if i == 'V11': return f"ETDRK4 order {m['etdrk4_order']:.2f}; CNAB2 order {m['cnab2_order']:.2f}"
        if i == 'V12': return f"{max(m.values()):.1e}"
        if i == 'V13': return f"finite to t = 5000; defect {max(c['hermitian_defect'] for c in m['checkpoints'].values()):.0e}; E max/median {max(m['energy_max_over_median']):.2f}"
        if i == 'V14a': return f"ETDRK4 {max(v['etdrk4_vs_reference'] for v in m.values()):.1e}; CNAB2 {max(v['cnab2_vs_reference'] for v in m.values()):.1e}"
        if i == 'V14b': return '; '.join(f"{k}: dE {100 * v['mean_energy_rel_diff']:.1f} %, spectrum {v['spectrum_max_dex']:.3f} dex" for k, v in m.items())
        if i == 'V15': return f"quadratic {m['quadratic_rel_error']:.1e}; cubic {m['cubic_padded_rel_error']:.1e} (unpadded {m['cubic_unpadded_rel_error_negative_control']:.2f})"
        if i == 'V17': return '; '.join(f"{k}: rate {v['fitted_ghost_rate']:.4f} vs {v['largest_linear_rate_kx0']:.4f}" for k, v in m.items())
        if i == 'V20': return f"min eigenvalue {min(v['min_eigenvalue'] for k, v in m.items() if 'min_eigenvalue' in v):.1e}"
        return ''
    tol = lambda t: json.dumps(t['tolerance']).replace('"', '') if not isinstance(t['tolerance'], dict) else '; '.join(f'{k} {v}' for k, v in t['tolerance'].items())
    tsd = load('timestep_study.json'); r02 = [r for r in tsd['runs'] if r['dt'] == 0.2]; ok21 = all(r['pass'] for r in tsd['runs'])
    rows_val = [[t['id'], t['name'], brief(t), tol(t), 'PASS' if t['pass'] else 'FAIL'] for t in val['tests']]
    rows_val.append(['V21', 'Time-step independence of the statistics: steps 0.1 and 0.2 against 0.05 (KS, NITE, feedback model; four seeds, t = 100-700)',
                     f"at 0.2: energy {100 * max(r['dE'] for r in r02):.1f} %, spectrum {max(r['dex'] for r in r02):.3f} dex, exponent {max(r['dlam'] for r in r02):.4f}; selected step {tsd['production_dt']}",
                     '; '.join(f'{k} {v}' for k, v in tsd['tolerance'].items()), 'PASS' if ok21 else 'FAIL'])
    write('validation.csv', ['Test', 'Check', 'Result', 'Tolerance (fixed beforehand)', 'Outcome'], rows_val)
    write('S_timestep.csv', ['Model', 'Time step', 'Mean energy', 'Energy difference (%)', 'Fluctuation difference (%)', 'Spectrum difference (dex)', 'Largest exponent', 'Exponent difference', 'Outcome'],
          [[r['model'], r['dt'], f"{r['E_mean']:.3f}", f"{100 * r['dE']:.2f}", f"{100 * r['dStd']:.2f}", f"{r['dex']:.3f}", f"{r['lam']:.4f}", f"{r['dlam']:.4f}", 'PASS' if r['pass'] else 'FAIL'] for r in tsd['runs']])
    V['validation'] = {'n_tests': len(val['tests']) + 1, 'n_pass': sum(t['pass'] for t in val['tests']) + int(ok21), 'tests': {t['id']: t['metrics'] for t in val['tests']}}
    V['timestep'] = {'dt': tsd['production_dt'], 'dE': float(max(r['dE'] for r in r02)), 'dex': float(max(r['dex'] for r in r02)), 'dlam': float(max(r['dlam'] for r in r02)), 'runs': tsd['runs']}
    v17 = V['validation']['tests']['V17']; v13 = V['validation']['tests']['V13']
    write('unprotected.csv', ['Model', 'Largest linear rate on kx = 0', 'Fitted growth rate of the anti-Hermitian part', 'Spurious collapse flag at t', 'Physical high-wavenumber share at the flag', 'Physical energy at the flag', 'Last finite t (unprotected)', 'Protected solver at t = 5000'],
          [[k, f"{v['largest_linear_rate_kx0']:.4f}", f"{v['fitted_ghost_rate']:.4f}", v['spurious_collapse_flag']['t'], f"{v['spurious_collapse_flag']['highk_physical']:.1e}", f"{v['spurious_collapse_flag']['energy_physical']:.2f}", v['last_finite_t'], 'finite, defect 0'] for k, v in v17.items()])
    cps = v13['checkpoints']
    write('S_checkpoints.csv', ['t', 'Finite', 'Hermitian defect', 'Nyquist content', 'Out-of-band content', 'Parseval defect', 'Mean', 'E (KS)', 'E (NITE, structure tensor)', 'E (NITE-Omega, M8, mu = 0.1)', 'High-k share (KS)'],
          [[t, c['finite'], f"{c['hermitian_defect']:.0e}", f"{c['nyquist_max']:.0e}", f"{c['out_of_band_max']:.0e}", f"{c['parseval_defect']:.1e}", f"{c['mean_abs_max']:.1e}"] + [f'{e:.3f}' for e in c['E']] + [f"{c['highk'][0]:.1e}"] for t, c in cps.items()])
    # ---- long runs
    lr = load('long_runs.json'); names = list(dict.fromkeys(r['name'] for r in lr)); rows = []; V['long'] = {}
    for n in names:
        g = [r for r in lr if r['name'] == n]; lam = [r['lam_500_5000'] for r in g]; reg = [x for r in g for x in r['regimes']]
        V['long'][n] = {'lam': float(np.mean(lam)), 'lam_sd': float(np.std(lam, ddof=1)), 'E': float(np.mean([r['E_median'] for r in g])), 'Emax_ratio': float(max(r['E_max'] / r['E_median'] for r in g)),
                        'chaotic_windows': int(sum(x.startswith('chaotic') for x in reg)), 'n_windows': len(reg), 'regimes': sorted(set(reg)), 'budget_residual': float(max(r['budget_residual_rel'] for r in g)),
                        'defect': float(max(c['hermitian_defect'] for r in g for c in r['monitor'].values())), 'budget': {k: float(np.mean([r['budget'][k] for r in g])) for k in g[0]['budget']}}
        v = V['long'][n]
        rows.append([n, len(g), _ms(lam), f"{min(r['lam_500_5000'] - 2 * r['lam_se'] for r in g):.3f}", f"{v['E']:.2f}", f"{v['Emax_ratio']:.2f}", f"{v['chaotic_windows']}/{v['n_windows']}", ', '.join(v['regimes']), f"{v['budget_residual']:.1e}", f"{v['defect']:.0e}"])
    write('long_runs.csv', ['Model', 'Seeds', 'Largest exponent, t = 500-5000 (mean ± SD)', 'Smallest lower bound (exponent - 2 SE)', 'Median energy', 'Largest E / median E', 'Windows classified chaotic (finite-time)', 'Regimes observed', 'Energy-budget residual', 'Hermitian defect'], rows)
    rows = []
    for r in lr:
        if r['seed'] == 1:
            for w in r['windows']:
                rows.append([r['name'], f"{w['window'][0]}-{w['window'][1]}", f"{w['exponent']:.3f}", f"{w['exponent_se']:.3f}", f"{w['rel_rate_median']:.2e}", f"{w['variation_10']:.2f}", f"{w['autocorr_50']:.2f}", f"{w['recurrence_rate']:.3f}", f"{w['spectral_entropy']:.3f}", f"{w['highk_median']:.1e}", w['order_votes'], w['regime']])
    write('S_regime_windows.csv', ['Model (seed 1)', 'Window', 'Exponent', 'SE', 'Relative rate of change', 'Field variation (10 t.u.)', 'Autocorrelation (50 t.u.)', 'Recurrence rate', 'Spectral entropy', 'High-k share', 'Order votes (of 6)', 'Regime'], rows)
    # ---- stabilisers
    st = load('stabilisers.json'); names = list(dict.fromkeys(r['name'] for r in st)); rows = []; V['stab'] = {}
    for n in names:
        g = [r for r in st if r['name'] == n]; lam = np.array([r['lam_100_1000'] for r in g]); reg = [r['regime'] for r in g]
        V['stab'][n] = {'lam': float(lam.mean()), 'lam_sd': float(lam.std(ddof=1)), 'n_pos': int(sum(r['lam_100_1000'] - 2 * r['lam_se'] > 0.01 for r in g)), 'E': float(np.mean([r['E_mean'] for r in g])),
                        'chaotic': int(sum(x.startswith('chaotic') for x in reg)), 'stationary': int(sum(x == 'stationary' for x in reg)), 'regular': int(sum(x == 'regular' for x in reg)),
                        'Eratio': float(max(r['E_max_over_median'] for r in g)), 'finite': int(sum(r['finite'] for r in g)), 'n': len(g)}
        v = V['stab'][n]
        rows.append([n, v['n'], _ms(lam), f"{v['n_pos']}/{v['n']}", f"{v['E']:.3f}", f"{v['Eratio']:.2f}", f"{v['finite']}/{v['n']}", f"{v['chaotic']}/{v['stationary']}/{v['regular']}/{v['n'] - v['chaotic'] - v['stationary'] - v['regular']}"])
    write('stabilisers.csv', ['Variant', 'Seeds', 'Largest exponent, t = 100-1000 (mean ± SD)', 'Seeds with exponent - 2 SE > 0.01', 'Mean energy', 'Largest E / median E', 'Finite at t = 1000', 'Last window: chaotic / stationary / regular / undetermined'], rows)
    # ---- tensor study
    ts = load('tensor_study.json'); V['tensor'] = {}
    for ic, fname in (('obs', 'tensor_study_observation_ic.csv'), ('rand', 'S_tensor_study_random_ic.csv')):
        d = {k: by(ts, k, lambda r: r['ic'] == ic) for k in ('Qobs', 'Qraw', 'lam', 'E', 'diss_share', 'Rown')}
        fr = {k: sa.friedman([d[k][n] for n in ORDER]) for k in ('Qobs', 'Qraw', 'lam', 'E')}
        c_none = {r['comparison'].split(' - ')[0]: r for r in [dict(sa.paired_row(f'{n} - No tensor', d['Qobs'][n], d['Qobs']['No tensor'])) for n in ORDER if n != 'No tensor']}
        for r, a in zip(c_none.values(), sa.holm([r['P'] for r in c_none.values()])): r['P_holm'] = float(a)
        c_full = {r['comparison'].split(' - ')[1]: r for r in sa.paired_table('Full proposed', d['Qobs']['Full proposed'], {n: d['Qobs'][n] for n in ORDER if n != 'Full proposed'})}
        c_raw = {r['comparison'].split(' - ')[1]: r for r in sa.paired_table('Full proposed', d['Qraw']['Full proposed'], {n: d['Qraw'][n] for n in ORDER if n != 'Full proposed'})}
        c_lam = {r['comparison'].split(' - ')[1]: r for r in sa.paired_table('No tensor', d['lam']['No tensor'], {n: d['lam'][n] for n in ORDER if n != 'No tensor'})}
        c_st = {r['comparison'].split(' - ')[0]: r for r in [sa.paired_row(f'{n} - Structure tensor', d['Qobs'][n], d['Qobs']['Structure tensor']) for n in ORDER if n != 'Structure tensor']}
        for r, a in zip(c_st.values(), sa.holm([r['P'] for r in c_st.values()])): r['P_holm'] = float(a)
        rows = []
        for n in ORDER:
            a, b = c_none.get(n), c_full.get(n)
            rows.append([n, _ms(d['Qobs'][n]), _ms(d['Qraw'][n]), _ms(d['lam'][n]), _ms(d['E'][n], 2), _ci(a) if a else '—', _p(a['P_holm']) if a else '—', _ci(b) if b else '—', _p(b['P_holm']) if b else '—', f"{b['rank_biserial']:.2f}" if b else '—'])
        write(fname, ['Configuration', 'Q_obs', 'Q_raw', 'Largest exponent', 'Energy', 'Q_obs: configuration minus no tensor, median [95% CI]', 'Adjusted P', 'Q_obs: full proposed minus configuration, median [95% CI]', 'Adjusted P', 'Rank-biserial r'], rows)
        V['tensor'][ic] = {'mean': {k: {n: float(d[k][n].mean()) for n in ORDER} for k in d}, 'sd': {k: {n: float(d[k][n].std(ddof=1)) for n in ORDER} for k in d}, 'friedman': fr,
                           'vs_none': c_none, 'full_minus': c_full, 'full_minus_raw': c_raw, 'none_minus_lam': c_lam, 'minus_st': c_st, 'n': int(len(d['Qobs']['No tensor'])),
                           'lam_positive': {n: int((d['lam'][n] > 0).sum()) for n in ORDER}}
        if ic == 'obs':
            write('S_tensor_secondary.csv', ['Configuration', 'Tensor dissipation / production', 'Own-tensor imprint R', 'Exponent: no tensor minus configuration, median [95% CI]', 'Adjusted P', 'Q_raw: full minus configuration, median [95% CI]', 'Adjusted P', 'Q_obs: configuration minus structure tensor, median [95% CI]', 'Adjusted P'],
                  [[n, _ms(d['diss_share'][n]), _ms(d['Rown'][n]) if n != 'No tensor' else '—', _ci(c_lam[n]) if n in c_lam else '—', _p(c_lam[n]['P_holm']) if n in c_lam else '—', _ci(c_raw[n]) if n in c_raw else '—', _p(c_raw[n]['P_holm']) if n in c_raw else '—',
                    _ci(c_st[n]) if n in c_st else '—', _p(c_st[n]['P_holm']) if n in c_st else '—'] for n in ORDER])
    # ---- aligned anisotropy of the tensors against the common reference
    xo, labo = ob.load_crab(); ctx = E.make_context(xo, CFG['observation']['development_roi'], labo); ctx1 = E.make_context(xo, CFG['observation']['development_roi'], labo, scales=(1.0,)); ref = ctx['ref']
    def aligned(A):
        if A is None:
            return 0.0
        return float(np.sum(ref['coh'] * ((A[0] - A[2]) * np.cos(2 * ref['phi']) + 2 * A[1] * np.sin(2 * ref['phi']))) / np.sum(ref['coh']))
    def efficiency(A):
        # alpha <c> / (sqrt(<c^2>) sqrt(<||A||_F^2>)): at most 1 for a PSD field, 1 only for A proportional to c e e^T (Proposition 7)
        if A is None:
            return 0.0
        return float(aligned(A) * ref['coh'].mean() / np.sqrt(np.mean(ref['coh'] ** 2) * np.mean(A[0] ** 2 + 2 * A[1] ** 2 + A[2] ** 2)))
    al = {n: aligned(ctx['T'][n]) for n in E.STATIC}; al['Full single-scale'] = aligned(ctx1['T']['Full proposed'])
    ef = {n: efficiency(ctx['T'][n]) for n in E.STATIC}; ef['Full single-scale'] = efficiency(ctx1['T']['Full proposed'])
    for n in E.SEEDED:
        ef[n] = float(np.mean([efficiency(E.seeded_tensor(ctx, n, sd)) for sd in range(1, 31)]))
    ef['Full, product weights (exploratory)'] = efficiency(E.product_tensor(ctx))
    for n in E.SEEDED:
        al[n] = float(np.mean([aligned(E.seeded_tensor(ctx, n, sd)) for sd in range(1, 31)]))
    stat = [n for n in ORDER if n != 'Full + dynamic feedback']; V['anisotropy'] = {'alpha': al, 'fit': {}, 'efficiency': ef}
    for ic in ('obs', 'rand'):
        xa = np.array([al[n] for n in stat]); ya = np.array([V['tensor'][ic]['mean']['Qobs'][n] for n in stat]); sl, ic0, r, pv, _ = stats.linregress(xa, ya)
        V['anisotropy']['fit'][ic] = {'slope': float(sl), 'intercept': float(ic0), 'r2': float(r ** 2), 'spearman': float(stats.spearmanr(xa, ya)[0]), 'n': len(stat)}
    write('S_anisotropy.csv', ['Configuration', 'Aligned anisotropy α', 'Efficiency ε', 'Q_obs, observation-derived initial state', 'Q_obs, random initial state'],
          [[n, f'{al[n]:.4f}', f'{ef[n]:.3f}', f"{V['tensor']['obs']['mean']['Qobs'][n]:.4f}", f"{V['tensor']['rand']['mean']['Qobs'][n]:.4f}"] for n in stat])
    # ---- development decision on feedback
    dv = load('development_feedback.json'); q0 = np.array([r['Qobs'] for r in sorted(dv['static'], key=lambda r: r['seed'])]); V['dev'] = {}
    for k in dv:
        if k != 'static':
            q = np.array([r['Qobs'] for r in sorted(dv[k], key=lambda r: r['seed'])]); V['dev'][k] = dict(sa.paired_row(f'{k} - static', q, q0), E=float(np.mean([r['E'] for r in dv[k]])), finite=int(sum(r['finite'] for r in dv[k])))
    V['dev']['static_Q'] = float(q0.mean())
    write('S_development_feedback.csv', ['Feedback weight', 'Q_obs, feedback minus static: median [95% CI]', 'P (Wilcoxon)', 'Rank-biserial r', 'Seeds finite'], [[k, _ci(v), _p(v['P']), f"{v['rank_biserial']:.2f}", f"{v['finite']}/10"] for k, v in V['dev'].items() if k != 'static_Q'])
    # ---- ablation
    ab = load('ablation.json'); runs = ab['runs']; q = by(runs, 'Qobs'); ds = by(runs, 'diss_share'); en = by(runs, 'E'); full = q['Full proposed']; V['ablation'] = {'region_pixels': ab['region_pixels']}
    lomo = sa.paired_table('Full proposed', full, {f: q['without ' + f] for f in mx.FAMILIES}); V['ablation']['lomo'] = {r['comparison'].split(' - ')[1]: r for r in lomo}
    lofo = sa.paired_table('Full proposed', full, {f: q['weights without ' + f] for f in at.FACTORS}); V['ablation']['lofo'] = {r['comparison'].split(' - ')[1]: r for r in lofo}
    write('S_leave_one_motif_out.csv', ['Family removed (trace re-matched)', 'Q_obs', 'Full minus ablated, median [95% CI]', 'Adjusted P', 'Rank-biserial r', 'Energy', 'Tensor dissipation share'],
          [['none (full proposed)', _ms(full), '—', '—', '—', _ms(en['Full proposed'], 2), _ms(ds['Full proposed'])]] + [[f, _ms(q['without ' + f]), _ci(r), _p(r['P_holm']), f"{r['rank_biserial']:.2f}", _ms(en['without ' + f], 2), _ms(ds['without ' + f])] for f, r in zip(mx.FAMILIES, lomo)])
    write('S_leave_one_factor_out.csv', ['Weight factor removed', 'Q_obs', 'Full minus ablated, median [95% CI]', 'Adjusted P', 'Rank-biserial r'], [[f, _ms(q['weights without ' + f]), _ci(r), _p(r['P_holm']), f"{r['rank_biserial']:.2f}"] for f, r in zip(at.FACTORS, lofo)])
    rows = []; V['ablation']['deletion'] = {}
    fams = [f for f in mx.FAMILIES if 'delete ' + f in q]
    # signed paired changes: the absolute difference of two chaotic runs measures decorrelation noise, not influence
    vs_full = sa.paired_table('deleted', full, {f: q['delete ' + f] for f in fams})
    tests = {kind: [sa.paired_row(f, q['delete ' + f], q[f'control {kind} {f}']) for f in fams] for kind in ex.CONTROL_KINDS}
    for kind in tests:
        for r, a in zip(tests[kind], sa.holm([r['P'] for r in tests[kind]])): r['P_holm'] = float(a)
    for i, f in enumerate(fams):
        signed = q['delete ' + f] - full; lo, hi = sa.boot_ci_median(signed)
        row = [f, ab['region_pixels'][f], f"{np.median(signed):+.4f} [{lo:+.4f}, {hi:+.4f}]", _p(vs_full[i]['P_holm'])]
        V['ablation']['deletion'][f] = {'signed': float(np.median(signed)), 'ci_lo': lo, 'ci_hi': hi, 'P_holm': vs_full[i]['P_holm'], 'abs': float(np.median(np.abs(signed))), 'pixels': ab['region_pixels'][f], 'controls': {}}
        for kind in ex.CONTROL_KINDS:
            r = tests[kind][i]; c = q[f'control {kind} {f}'] - full; row += [f"{np.median(c):+.4f}", _p(r['P_holm'])]
            V['ablation']['deletion'][f]['controls'][kind] = {'median': float(np.median(c)), 'P_holm': r['P_holm'], 'P': r['P'], 'rank_biserial': r['rank_biserial'], 'median_diff': r['median_diff']}
        rows.append(row)
    write('deletion_controls.csv', ['Family deleted', 'Pixels', 'Change of Q_obs, median [95% CI]', 'Adjusted P against the full tensor'] + [x for kind in ex.CONTROL_KINDS for x in (f'{kind}-matched control, change of Q_obs', f'Adjusted P, deletion against {kind} control')], rows)
    V['ablation']['noise_floor_abs'] = float(np.median([V['ablation']['deletion'][f]['abs'] for f in fams])); V['ablation']['n_del_vs_ctrl_sig'] = int(sum(t['P_holm'] < 0.05 for kind in tests for t in tests[kind])); V['ablation']['n_del_vs_ctrl'] = int(sum(len(v) for v in tests.values()))
    # ---- regions
    rg = load('region_study.json'); tags = list(dict.fromkeys(r['tag'] for r in rg)); rows = []; V['regions'] = {'rows': []}
    for t in tags:
        qq = by(rg, 'Qobs', lambda r: r['tag'] == t); a = sa.paired_row('ST - none', qq['Structure tensor'], qq['No tensor']); b = sa.paired_row('Full - none', qq['Full proposed'], qq['No tensor'])
        c = sa.paired_row('Full - ST', qq['Full proposed'], qq['Structure tensor']); e = sa.paired_row('M8 - none', qq['Original M8'], qq['No tensor'])
        o, l = t.split('|'); rows.append([o.split(' (')[0].replace(' star-forming region', '').replace(' Nebula', ''), l] + [f"{np.median(qq[n]):.3f}" for n in ('No tensor', 'Structure tensor', 'Original M8', 'Full proposed')] + [_ci(b), _p(b['P']), _ci(c), _p(c['P'])])
        V['regions']['rows'].append({'obs': o, 'region': l, 'none': float(np.median(qq['No tensor'])), 'st': float(np.median(qq['Structure tensor'])), 'm8': float(np.median(qq['Original M8'])), 'full': float(np.median(qq['Full proposed'])),
                                     'full_minus_none': b, 'full_minus_st': c, 'st_minus_none': a, 'm8_minus_none': e})
    test = [r for r in V['regions']['rows'] if r['region'] != 'development']
    for k in ('full_minus_none', 'st_minus_none', 'm8_minus_none', 'full_minus_st'):
        dd = np.array([r[k]['median_diff'] for r in test]); V['regions'][k] = {'n_regions': len(dd), 'n_positive': int((dd > 0).sum()), 'sign_test_P': sa.sign_test(dd), 'median': float(np.median(dd)), 'n_sig': int(sum(r[k]['P'] < 0.05 and r[k]['median_diff'] > 0 for r in test)), 'n_sig_negative': int(sum(r[k]['P'] < 0.05 and r[k]['median_diff'] < 0 for r in test))}
    write('regions.csv', ['Observation', 'Region', 'Q_obs, no tensor (median)', 'Structure tensor', 'Original M8', 'Full proposed', 'Full minus no tensor, median [95% CI]', 'P', 'Full minus structure tensor, median [95% CI]', 'P'], rows)
    # ---- sensitivity
    se = load('sensitivity.json'); runs = se['runs']; q = by(runs, 'Qobs'); en = by(runs, 'E'); rows = []; V['sens'] = {'local': {}, 'prcc': {}, 'tau': {}, 'gamma': {}}
    for f in mx.FAMILIES:
        sl = (q[f'{f} x1.2'] - q[f'{f} x0.8']) / 0.4; lo, hi = sa.boot_ci_median(sl); V['sens']['local'][f] = {'slope': float(np.median(sl)), 'lo': lo, 'hi': hi, 'P': sa.wilcoxon_p(sl)}
    X = np.array(se['lhs']); yq = np.array([q[f'lhs{i}'].mean() for i in range(len(X))]); ye = np.array([en[f'lhs{i}'].mean() for i in range(len(X))]); pq, pe = sa.prcc(X, yq), sa.prcc(X, ye)
    for i, f in enumerate(mx.FAMILIES):
        V['sens']['prcc'][f] = {'Q': float(pq[i]), 'E': float(pe[i])}; l = V['sens']['local'][f]
        rows.append([f, f"{l['slope']:+.4f} [{l['lo']:+.4f}, {l['hi']:+.4f}]", _p(l['P']), f"{pq[i]:+.2f}", f"{pe[i]:+.2f}"])
    write('S_sensitivity.csv', ['Family', 'Local sensitivity dQ_obs/dw (median [95% CI], 10 development seeds)', 'P', 'PRCC with Q_obs (64 designs)', 'PRCC with energy'], rows)
    V['sens']['tau'] = {k.split('=')[1]: float(v.mean()) for k, v in q.items() if k.startswith('tau=')}
    V['sens']['gamma'] = {k: float(v.mean()) for k, v in q.items() if 'gamma=' in k}
    write('S_tau_gamma.csv', ['Setting', 'Q_obs (mean ± SD, 10 development seeds)', 'Energy'], [[k, _ms(v), _ms(en[k], 2)] for k, v in q.items() if k.startswith('tau=') or 'gamma=' in k])
    # ---- matching
    mm = load('matching_study.json'); rows = []; V['matching'] = {}
    for kind in ('frobenius', 'spectral'):
        qq = by(mm, 'Qobs', lambda r: r['tag'] == kind); t = sa.paired_table('Full proposed', qq['Full proposed'], {n: qq[n] for n in ('Structure tensor', 'Original M8', 'Multiscale motif')})
        V['matching'][kind] = {'mean': {n: float(v.mean()) for n, v in qq.items()}, 'full_minus': {r['comparison'].split(' - ')[1]: r for r in t}}
        rows += [[kind, n, _ms(qq[n])] + ([_ci(r), _p(r['P_holm'])] if r else ['—', '—']) for n, r in [('Full proposed', None)] + [(r['comparison'].split(' - ')[1], r) for r in t]]
    write('S_matching.csv', ['Matching', 'Tensor', 'Q_obs', 'Full minus tensor, median [95% CI]', 'Adjusted P'], rows)
    # ---- Lyapunov spectrum
    sp = load('lyapunov_spectrum.json'); V['spectrum'] = {r['name']: {k: r[k] for k in ('kaplan_yorke', 'n_positive', 'ks_entropy_bound')} | {'lam1': r['spectrum'][0], 'sum': float(np.sum(r['spectrum']))} for r in sp}
    write('lyapunov_spectrum.csv', ['Model', 'Largest exponent', 'Positive exponents (of 64)', 'Sum of positive exponents', 'Kaplan-Yorke dimension', 'Sum of the 64 exponents'],
          [[r['name'], f"{r['spectrum'][0]:.3f}", r['n_positive'], f"{r['ks_entropy_bound']:.2f}", f"{r['kaplan_yorke']:.1f}", f"{np.sum(r['spectrum']):.2f}"] for r in sp])
    # ---- CCI
    ci = load('cci_study.json'); classes = list(dict.fromkeys(r['class'] for r in ci)); rows = []; V['cci'] = {}
    val_of = lambda c, k: np.array([r[k] for r in ci if r['class'] == c]); real = val_of('Real: Crab Nebula', 'cci_omega'); ps = []
    for c in classes:
        x = val_of(c, 'cci_omega'); u = stats.mannwhitneyu(real, x, alternative='two-sided').pvalue if c != 'Real: Crab Nebula' else float('nan'); ps.append(u)
        V['cci'][c] = {'cci': float(x.mean()), 'sd': float(x.std(ddof=1)), 'n': int(len(x)), 'D': float(val_of(c, 'disorder').mean()), 'S': float(val_of(c, 'structure').mean()), 'S_surr': float(val_of(c, 'structure_surrogate_mean').mean()),
                       'delta': float(val_of(c, 'delta').mean()), 'product': float(val_of(c, 'cci_product_no_surrogate').mean()), 'share_p05': float(np.mean(val_of(c, 'rank_p') <= 0.05)), 'cliff_vs_crab': sa.cliffs_delta(real, x), 'P': float(u)}
    adj = dict(zip([c for c in classes if c != 'Real: Crab Nebula'], sa.holm([p for c, p in zip(classes, ps) if c != 'Real: Crab Nebula'])))
    for c in classes:
        v = V['cci'][c]; v['P_holm'] = float(adj.get(c, float('nan')))
        rows.append([c, v['n'], f"{v['D']:.3f}", f"{v['S']:.3f}", f"{v['S_surr']:.3f}", f"{v['product']:.3f}", f"{v['cci']:.3f} ± {v['sd']:.3f}", f"{100 * v['share_p05']:.0f} %", f"{v['cliff_vs_crab']:.2f}" if c != 'Real: Crab Nebula' else '—', _p(v['P_holm']) if c in adj else '—'])
    write('cci.csv', ['Image class', 'Images', 'Disorder D', 'Structure S', 'S of IAAFT surrogates', 'D x S (no surrogate reference)', 'CCI-Omega (mean ± SD)', 'Images with rank P <= 0.05', "Cliff's delta, Crab vs class", 'Adjusted P (Mann-Whitney)'], rows)
    structured = [c for c in classes if c.startswith('Real') or 'filament' in c or 'chaotic' in c]; rows = []; V['cci_ablation'] = {}
    for name in list(SUBSETS) + ['D x S (no surrogate reference)']:
        g = lambda r: r['cci_product_no_surrogate'] if name.startswith('D x S') else r['ablation'][name]
        a = np.array([g(r) for r in ci if r['class'] in structured]); b = np.array([g(r) for r in ci if r['class'] not in structured])
        auc = float((sa.cliffs_delta(a, b) + 1) / 2); V['cci_ablation'][name] = {'auc': auc, 'structured': float(a.mean()), 'spectrum_only': float(b.mean())}
        rows.append([name, f'{a.mean():.3f}', f'{b.mean():.3f}', f'{auc:.3f}'])
    write('S_cci_ablation.csv', ['Structure block', 'Mean index, structured classes', 'Mean index, spectrum-only classes', 'AUC (structured against spectrum-only)'], rows)
    # ---- bits
    bs = load('bits_study.json'); V['bits'] = {'correlation': bs['correlation'], 'streams': {r['stream']: r for r in bs['streams']}}
    write('bits.csv', ['Stream', 'Bits', 'Yield (bits per time unit per trajectory)', 'Ones fraction', 'Lag-1 correlation', 'Largest |correlation|, lags 1-16', 'Mutual information, lag 1 (bits)', 'Min-entropy, MCV', 'Min-entropy, Markov', 'Tests passed (of 6)'],
          [[r['stream'], r['bits_total'], f"{r['yield_bits_per_time_unit']:.2f}" if np.isfinite(r['yield_bits_per_time_unit']) else '—', f"{r['ones_fraction']:.4f}", f"{r['lag1_corr']:.4f}", f"{r['max_abs_corr_lag1_16']:.4f}", f"{r['mutual_information_lag1']:.2e}", f"{r['min_entropy_mcv']:.3f}", f"{r['min_entropy_markov']:.3f}", r['tests_passed_of_6']] for r in bs['streams']])
    write('S_bits_tradeoff.csv', ['Site spacing (points)', 'Frame spacing', 'Bits', 'Yield', 'Lag-1 correlation', 'Min-entropy (Markov)', 'Mutual information (lag 1)', 'Tests passed (of 6)'],
          [[g['space'], g['time'], g['bits_total'], f"{g['yield']:.2f}", f"{g['lag1_corr']:.4f}", f"{g['min_entropy_markov']:.3f}", f"{g['mutual_information_lag1']:.2e}", g['tests_passed_of_6']] for g in bs['tradeoff']])
    # ---- explanations and data
    exd = load('explain.json'); V['explain'] = {k: exd[k] for k in ('mean_trace_share', 'factor_trace_share', 'pixel_share_base_scale', 'lambda_max', 'lambda_max_no_tensor', 'linear_rate_contribution', 'dissipation_share', 'topology', 'temporal_transition_asymmetry', 'bottleneck_obs_vs_full_H1', 'bottleneck_obs_vs_ks_H1')}
    V['explain']['graph'] = {k: exd['graph'][k] for k in ('spectral_entropy', 'L_sym_eigenvalues', 'centrality', 'node_family', 'node_scale', 'family_matrix')}
    lomo_d = V['ablation']['lomo']; dele = V['ablation']['deletion']; rows = []
    for f in mx.FAMILIES:
        rows.append([f, f"{100 * exd['pixel_share_base_scale'][f]:.1f}", f"{100 * exd['mean_trace_share'][f]:.1f}", f"{exd['linear_rate_contribution'][f]:+.4f}", f"{100 * exd['dissipation_share'][f]:.1f}",
                     f"{lomo_d[f]['median_diff']:+.4f} ({_p(lomo_d[f]['P_holm'])})", f"{-dele[f]['signed']:+.4f} ({_p(dele[f]['P_holm'])})" if f in dele else '—', f"{V['sens']['local'][f]['slope']:+.4f}", f"{V['sens']['prcc'][f]['Q']:+.2f}"])
    write('motif_to_dynamics.csv', ['Family', 'Pixels (%)', 'Share of tensor trace (%)', 'Contribution to the leading linear rate', 'Share of tensor dissipation (%)', 'Leave-one-out contribution to Q_obs: full minus ablated (adjusted P)', 'Region-deletion contribution: full minus deleted (adjusted P)', 'Local sensitivity dQ_obs/dw', 'PRCC with Q_obs'], rows)
    man = load('dataset_manifest.json')['observations']
    write('datasets.csv', ['Observation', 'Instrument / survey', 'Product and calibration', 'Working size', 'Regions (row, column)', 'Access', 'Licence / credit', 'SHA-256'],
          [[k, v['instrument'], v['product'], ' x '.join(map(str, v['working_shape'])), '; '.join(map(str, v['test_regions'])), v['access'], v['licence'], v['sha256']] for k, v in man.items()])
    # ---- static tables from the configuration
    dt = E.production_dt(); c = CFG; c_trace = float(np.mean(np.load(RES / 'explain_maps.npz')['tensors'][0][0] + np.load(RES / 'explain_maps.npz')['tensors'][0][2]))
    V['trace'] = c_trace
    write('parameters.csv', ['Item', 'Value', 'Role'],
          [['a, b, λ', '1, 1, 1', 'instability, short-wave dissipation, quadratic coupling'], ['γ', str(c['model']['gamma']), 'tensor coupling'], ['μ, η', '0, 0', 'no stabiliser in the selected model (Section 4.3)'],
           ['L, N, grid spacing', f"{c['model']['L']:.0f}, {c['model']['N']}, 0.5", 'domain, grid, spacing'], ['Retained modes', '|n| ≤ 21 per axis', 'Galerkin band (2/3 rule); cubic term on 96 points'],
           ['Δt', f'{dt} (verification: 0.05)', 'ETDRK4 step selected by the time-step study'], ['Scales s', '1, 2, 4 pixels', 'motif extraction, (σ, ρ) = (s, 2s)'], ['τ', str(c['motif']['graph_tau']), 'graph diffusion time'],
           ['Mean trace of every tensor', f"{c_trace:.3f}", 'matched to the structure tensor of the region'], ['Seeds', '30 test, 10 development', 'tensor study; development seeds are disjoint'],
           ['Windows', 't = 100–400; 80–200; 60–300', 'tensor study; ablation; regions and sensitivity'], ['Long runs', 't = 5,000, three seeds', 'ten models'], ['Statistics', 'Friedman, Wilcoxon, Holm', 'bootstrap 95% CI, rank-biserial r']])
    rule = c['regime_rule']
    write('S_config.csv', ['Item', 'Value fixed before the runs'],
          [['Stabiliser rule', ' '.join(c['stabiliser_rule'].split())], ['Feedback rule', ' '.join(c['feedback_rule'].split())], ['Time-step rule', ' '.join(c['time_step_rule'].split())],
           ['Primary outcome', c['outcomes']['primary']], ['Secondary outcomes', '; '.join(c['outcomes']['secondary'])], ['Test-region rule', c['observation']['test_roi_rule']],
           ['Regime rule', f"stationary: relative rate < {rule['rate_stationary']} and variation < {rule['variation_stationary']}; order indicators: exponent + 2 SE < {rule['exponent_floor']}, |autocorrelation at 50| > {rule['autocorr_regular']}, recurrence rate > {rule['recurrence_regular']}, spectral entropy < {rule['entropy_drop']} of its early value; votes needed: {rule['votes_needed']} of 6"],
           ['Checkpoints', ', '.join(map(str, c['checkpoints']))], ['Seeds', '; '.join(f'{k}: {v}' for k, v in c['seeds'].items())], ['CCI-Ω', f"window {c['cci']['window']}, {c['cci']['surrogates']} IAAFT surrogates"],
           ['Validation tolerances', '; '.join(f'{k} = {v}' for k, v in c['validation_tolerances'].items())]])
    write('S_motifs.csv', ['Family', 'Labelling rule (at scale s)', 'Operator'],
          [['Filament', 'skeleton pixel of the thinned Hessian ridge map, crossing number 2, nearly opposite neighbours', 'e eᵀ'], ['Edge', 'non-skeleton pixel with gradient magnitude above the 85th percentile', 'e eᵀ'],
           ['Corner', 'skeleton pixel, crossing number 2, bent neighbours', 'I/2'], ['Loop', 'skeleton pixel bounding an enclosed hole of at most 256 s² pixels', 'I/2'], ['Branch', 'skeleton pixel, crossing number 3 or more', 'I/2'],
           ['Break', 'skeleton end point or isolated point', '0'], ['Directional flow', 'remaining pixel with coherence above 0.5', 'c e eᵀ'], ['Return-order', 'remaining pixel that is a local extremum along e (probe ±2s pixels)', 'n nᵀ']])
    t = V['validation']['tests']
    V['derived'] = {'v14b_dE': 100 * max(v['mean_energy_rel_diff'] for v in t['V14b'].values()), 'v14b_dex': max(v['spectrum_max_dex'] for v in t['V14b'].values()),
                    'v08_sym': max(v['symmetry_defect'] for v in t['V08'].values()), 'dt_dE': 100 * V['timestep']['dE'], 'n_unstable': t['V08']['ST']['n_unstable']}
    To = V['tensor']['obs']; ctrl = ['No tensor', 'Isotropic', 'Constant anisotropic', 'Random tensor', 'Shuffled full', 'Phase-randomised full']; ten = [n for n in ORDER if n != 'No tensor']
    fs = To['full_minus']['Structure tensor']
    import time as _t
    def cost(beta):
        m, v, _ = E.build_model([E.spec(ctx, 'Full proposed', sd) for sd in range(1, 9)], None, beta, ctx['trace'] if beta else 0.0); v = m.step(v); t0 = _t.perf_counter()
        for _ in range(40):
            v = m.step(v)
        return _t.perf_counter() - t0
    V['derived'].update({'ctrl_max': max(abs(To['mean']['Qobs'][n]) for n in ctrl), 'st_minus_full': -fs['median_diff'], 'st_minus_full_lo': -fs['ci_hi'], 'st_minus_full_hi': -fs['ci_lo'],
                         'lam_min': min(To['mean']['lam'][n] for n in ten), 'lam_max': max(To['mean']['lam'][n] for n in ten), 'fb_dev': -V['dev']['beta=0.50']['median_diff'],
                         'fb_cost': cost(0.5) / cost(0.0), 'lam_all_positive': bool(all(v == To['n'] for v in To['lam_positive'].values()) and all(v == To['n'] for v in V['tensor']['rand']['lam_positive'].values()))})
    extra_tables(V)
    json.dump(V, open(RES / 'manuscript_values.json', 'w'), indent=1, default=float)
    return V


def extra_tables(V):
    """Blocks added after the main tables: absorbing bound, shell transfer, SP 800-22 and the exploratory product weights.
    Each block is skipped when its result file is absent, so that partial reruns still build."""
    lr = load('long_runs.json'); nc = [r for r in lr if 'cubic' not in r['name']]; cu = [r for r in lr if 'cubic' in r['name']]
    V['derived'].update({'long_chaotic_windows': int(sum(x.startswith('chaotic') for r in nc for x in r['regimes'])), 'long_windows': int(sum(len(r['regimes']) for r in nc)),
                         'long_lower_min': float(min(r['lam_500_5000'] - 2 * r['lam_se'] for r in nc)), 'long_Eratio_max': float(max(r['E_max'] / r['E_median'] for r in nc)),
                         'long_residual_max': float(max(r['budget_residual_rel'] for r in nc)), 'cubic_stationary': int(sum(x == 'stationary' for r in cu for x in r['regimes'])),
                         'long_models': len({r['name'] for r in nc})})
    V['derived']['ro_gain'] = -V['ablation']['lomo']['return-order']['median_diff']
    noise = ['White noise', 'Pink noise', 'Brownian noise', 'Gaussian random field', 'Phase-randomised Crab', 'IAAFT surrogate of Crab', 'Pixel-shuffled Crab']; real = [c for c in V['cci'] if c.startswith('Real')]
    V['derived'].update({'cci_prod_noise_lo': min(V['cci'][c]['product'] for c in noise), 'cci_prod_noise_hi': max(V['cci'][c]['product'] for c in noise),
                         'cci_prod_real_lo': min(V['cci'][c]['product'] for c in real), 'cci_prod_real_hi': max(V['cci'][c]['product'] for c in real),
                         'cci_noise_max': max(V['cci'][c]['cci'] for c in noise + ['Periodic texture']), 'n_configurations': len(V['tensor']['obs']['mean']['Qobs']), 'n_configurations_word': {13: 'Thirteen', 14: 'Fourteen', 15: 'Fifteen'}[len(V['tensor']['obs']['mean']['Qobs'])]})
    nn = [r['none'] for r in V['regions']['rows']]; V['derived']['region_none_range'] = f'{min(nn):.3f} to {max(nn):.3f}'.replace('-', '−')
    # ---- Proposition 5
    if (RES / 'bound_check.json').exists():
        bc = load('bound_check.json'); rows = []; V['bound'] = {'rows': bc}
        for r in bc:
            above = r['eta'] > r['threshold']
            rows.append([f"{r['eta']:g}", 'yes' if above else 'no', f"{r['bound']:.2f}" if above and np.isfinite(r['bound']) else '—', f"{r['initial_amplitude']:g}", f"{r['E0_max']:.2f}",
                         f"{r['E_max_after_100']:.3f}", 'yes' if (above and r['E_max_after_100'] <= r['bound']) else ('—' if not above else 'no')])
        ab = [r for r in bc if r['eta'] > r['threshold']]
        V['bound'].update({'threshold': bc[0]['threshold'], 'n_above': len(ab), 'n_within': int(sum(r['E_max_after_100'] <= r['bound'] for r in ab)), 'all_finite': bool(all(r['finite'] for r in bc)),
                           'tightest_ratio': float(max(r['E_max_after_100'] / r['bound'] for r in ab)), 'loosest_ratio': float(min(r['E_max_after_100'] / r['bound'] for r in ab)),
                           'ic_spread': float(max(abs(a['E_mean_after_100'] - b['E_mean_after_100']) / b['E_mean_after_100'] for a, b in zip(bc[0::2], bc[1::2])))})
        V['derived'].update({'bound_ratio_lo': 100 * V['bound']['loosest_ratio'], 'bound_ratio_hi': 100 * V['bound']['tightest_ratio'], 'bound_ic_spread': 100 * V['bound']['ic_spread']})
        write('S_bound.csv', ['η', 'Above the threshold λ²/(64b)', 'Bound of Proposition 5', 'Initial amplitude', 'Initial energy', 'Largest energy, t = 100–400', 'Within the bound'], rows)
    # ---- shell-resolved budget
    if (RES / 'transfer_spectra.json').exists():
        tr = load('transfer_spectra.json'); V['transfer'] = {}
        for n, d in tr.items():
            k = np.array(d['k']); lin = np.array(d['linear']); nl = np.array(d['nonlinear']); ten = np.array(d['tensor']); t = d['totals']
            V['transfer'][n] = {'linear': t['linear'], 'nonlinear': t['nonlinear'], 'tensor': t['tensor'], 'residual_rel': float(abs(t['linear'] + t['nonlinear'] + t['tensor']) / t['linear']),
                                'k_input_peak': float(k[np.argmax(lin)]), 'k_nl_zero': float(k[np.where(nl[1:] > 0)[0][0] + 1]) if (nl[1:] > 0).any() else float('nan'),
                                'nl_low': float(nl[k <= 1.0].sum()), 'nl_high': float(nl[k > 1.0].sum()), 'tensor_share': float(-t['tensor'] / t['linear'])}
        V['derived']['transfer_residual'] = 100 * max(v['residual_rel'] for v in V['transfer'].values())
    # ---- SP 800-22 (independent implementation)
    if (RES / 'nist_sp800_22.json').exists():
        ni = load('nist_sp800_22.json'); V['nist'] = {}; fams = list(next(iter(ni.values()))['families']); rows = []
        for n, d in ni.items():
            V['nist'][n] = {'lines_passing': d['lines_passing'], 'lines_total': d['lines_total'], 'families_passing': d['families_all_lines_passing'], 'families': d['families_applicable'],
                            'n_sequences': d['n_sequences'], 'excursion_sequences': d['families'].get('RandomExcursions', {}).get('sequences', 0)}
        for f in fams:
            nm = {'Frequency': 'Frequency (monobit)', 'BlockFrequency': 'Block frequency', 'CumulativeSums': 'Cumulative sums', 'LongestRun': 'Longest run of ones', 'Rank': 'Binary matrix rank',
                  'FFT': 'Discrete Fourier transform', 'NonOverlappingTemplate': 'Non-overlapping template', 'OverlappingTemplate': 'Overlapping template', 'Universal': 'Universal statistical',
                  'ApproximateEntropy': 'Approximate entropy', 'RandomExcursions': 'Random excursions', 'RandomExcursionsVariant': 'Random excursions variant', 'LinearComplexity': 'Linear complexity'}.get(f, f)
            rows.append([nm] + [f"{d['families'][f]['lines_passing']}/{d['families'][f]['lines']}" + (f" ({d['families'][f]['worst_proportion']:.2f})" if d['families'][f]['lines'] else '') for d in ni.values()])
        rows.append(['All lines'] + [f"{d['lines_passing']}/{d['lines_total']}" for d in ni.values()])
        write('S_nist.csv', ['Test'] + ['Raw threshold bits', 'SHA-256 of a counter', 'PCG64'], rows)
    # ---- exploratory product weights
    if (RES / 'product_study.json').exists():
        pr = load('product_study.json'); ts = load('tensor_study.json'); rg = load('region_study.json'); P = V['product'] = {'alpha': pr['alpha'], 'alpha_structure': pr['alpha_structure'], 'norms': pr['norms']}; rows = []
        for ic in ('obs', 'rand'):
            q = by(ts, 'Qobs', lambda r: r['ic'] == ic); lam = by(ts, 'lam', lambda r: r['ic'] == ic)
            a = by(pr['development'], 'Qobs', lambda r: r['ic'] == ic)['Full, product weights']; la = by(pr['development'], 'lam', lambda r: r['ic'] == ic)['Full, product weights']
            t = sa.paired_table('Product', a, {n: q[n] for n in ('No tensor', 'Structure tensor', 'Original M8', 'Full proposed')})
            P[ic] = {'mean': float(a.mean()), 'sd': float(a.std(ddof=1)), 'lam': float(la.mean()), 'lam_sd': float(la.std(ddof=1)), 'minus': {r['comparison'].split(' - ')[1]: r for r in t}}
            for r in t:
                rows.append(['Development, ' + ('observed' if ic == 'obs' else 'random') + ' initial state', r['comparison'].split(' - ')[1], f"{a.mean():.3f}", _ci(r), _p(r['P_holm'])])
        f = by(pr['frobenius'], 'Qobs'); r = sa.paired_row('Product - Structure tensor', f['Full, product weights (Frobenius-matched)'], f['Structure tensor']); P['frobenius'] = r | {'mean': float(f['Full, product weights (Frobenius-matched)'].mean())}
        rows.append(['Development, Frobenius-matched', 'Structure tensor', f"{P['frobenius']['mean']:.3f}", _ci(r), _p(r['P'])])
        P['regions'] = []
        for t in dict.fromkeys(x['tag'] for x in pr['regions']):
            a = by(pr['regions'], 'Qobs', lambda x: x['tag'] == t)['Full, product weights']; q = by(rg, 'Qobs', lambda x: x['tag'] == t); o, l = t.split('|')
            rs = sa.paired_row('Product - ST', a, q['Structure tensor']); rf = sa.paired_row('Product - Full', a, q['Full proposed']); rn = sa.paired_row('Product - none', a, q['No tensor'])
            P['regions'].append({'obs': o, 'region': l, 'median': float(np.median(a)), 'minus_st': rs, 'minus_full': rf, 'minus_none': rn})
            rows.append([f"{o.split(' (')[0].replace(' star-forming region', '').replace(' Nebula', '')}, {l}", 'Structure tensor', f"{np.median(a):.3f}", _ci(rs), _p(rs['P'])])
        test = [x for x in P['regions'] if x['region'] != 'development']
        for k in ('minus_st', 'minus_full', 'minus_none'):
            dd = np.array([x[k]['median_diff'] for x in test])
            P[k] = {'n_regions': len(dd), 'n_positive': int((dd > 0).sum()), 'sign_test_P': sa.sign_test(dd), 'median': float(np.median(dd)), 'n_sig': int(sum(x[k]['P'] < 0.05 and x[k]['median_diff'] > 0 for x in test)),
                    'n_sig_negative': int(sum(x[k]['P'] < 0.05 and x[k]['median_diff'] < 0 for x in test))}
        fo, fr = V['anisotropy']['fit']['obs'], V['anisotropy']['fit']['rand']
        V['derived'].update({'product_pred_obs': fo['intercept'] + fo['slope'] * P['alpha'], 'product_pred_rand': fr['intercept'] + fr['slope'] * P['alpha'],
                             'product_st_negative': P['minus_st']['n_regions'] - P['minus_st']['n_positive'],
                             'product_pred_err': max(abs(fo['intercept'] + fo['slope'] * P['alpha'] - P['obs']['mean']), abs(fr['intercept'] + fr['slope'] * P['alpha'] - P['rand']['mean']))})
        write('S_product.csv', ['Setting', 'Compared with', 'Q obs, product weights', 'Product weights minus comparison, median [95% CI]', 'P'], rows)
    import analysis_extra as ax
    ax.extra2(V, RES, TAB, write, by, load)


# ------------------------------------------------------------------ series for the symmetry figure
def pitfall_series(T=900):
    """Unprotected and protected integrations of the same initial state (seed 1): series every 5 time units."""
    x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab); out = {}
    for name, par, ten in (('KS', {}, None), ('NITE', {'gamma': 0.5}, ctx['T']['Structure tensor']), ('NITE, mu = 0.1', {'gamma': 0.5, 'mu': 0.1}, ctx['T']['Structure tensor'])):
        for mode in ('unprotected', 'protected'):
            m = NITE(N, L, tensor=ten, enforce_hermitian=(mode == 'protected'), **par); v = m.initial(ctx['roi64'], [1])[0]; rows = []
            for t in range(5, T + 1, 5):
                v = m.advance(v, 5.0); u = m.to_real(v)
                if not np.isfinite(u).all():
                    break
                c = v[:, 0]; g = float(np.abs(0.5 * (c - np.conj(c[m._neg]))).max()); e = np.abs(v) ** 2; vc = m.to_hat(u)
                rows.append([t, g, float(e[m.K2 > 4].sum() / e.sum()), float(m.highk_fraction(vc)), float(m.energy(vc)), float(np.abs(vc).max())])
            out[f'{name}|{mode}'] = np.array(rows); out[f'{name}|rate'] = np.array([float(m.Lin[:, 0].max())])
    np.savez_compressed(RES / 'pitfall_series.npz', **out)
    return out


# ------------------------------------------------------------------ absorbing ball and energy transfer
def bound_check(T=400):
    """Numerical check of Proposition 5: runs from small and from large initial energy for three cubic
    coefficients above the threshold lam^2/(64 b) and one below it; largest energy after t = 100."""
    x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab); ST = ctx['T']['Structure tensor']; rows = []
    for eta in (0.01, 0.03, 0.0625, 0.10, 0.30):
        thr, bound, theta = ca.absorbing_bound(eta=eta)
        for amp in (0.1, 5.0):
            m = NITE(N, L, gamma=0.5, eta=eta, tensor=ST, dt=0.05); v = m.initial(None, np.arange(1, 5), 0.0, amp); E0 = float(m.energy(v).max()); Emax = np.zeros(4); Es = []
            for t in range(1, T + 1):
                v = m.advance(v, 1.0); e = m.energy(v); Es.append(e)
                if t > 100:
                    Emax = np.maximum(Emax, e)
            rows.append({'eta': eta, 'threshold': thr, 'bound': bound, 'theta': theta, 'initial_amplitude': amp, 'E0_max': E0, 'E_max_after_100': float(Emax.max()),
                         'E_mean_after_100': float(np.mean(Es[100:])), 'finite': bool(np.isfinite(m.to_real(v)).all()), 'E_at_10': float(np.max(Es[9]))})
    json.dump(rows, open(RES / 'bound_check.json', 'w'), indent=1, default=float)
    return rows


def transfer_spectra(T0=200.0, n=120):
    """Shell-resolved, time-averaged energy budget: linear input 2 sigma_0(k) E(k), tensor dissipation and the
    transfer by the quadratic nonlinearity, for the model without tensor and with the full tensor (seed 1)."""
    x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab); out = {}
    m0 = NITE(N, L); shell = np.rint(np.sqrt(m0.K2) / (2 * np.pi / L)).astype(int).ravel(); nb = 22
    for name, A in (('No tensor', None), ('Full proposed', ctx['T']['Full proposed'])):
        m = NITE(N, L, gamma=0.5 if A is not None else 0.0, tensor=A, dt=E.production_dt()); v = m.advance(m.initial(ctx['roi64'], [1])[0], T0); acc = np.zeros((4, nb))
        for _ in range(n):
            v = m.advance(v, 5.0); w = m.pw / N ** 4
            nl = m0.nonlinear(v); lin = (m.K2 - m.K2 ** 2) * np.abs(v) ** 2
            ten = (m.linear_operator(v) - (m.K2 - m.K2 ** 2) * v) if A is not None else 0 * v
            for i, q in enumerate((lin, (np.conj(v) * nl).real, (np.conj(v) * ten).real, 0.5 * np.abs(v) ** 2)):
                acc[i] += np.bincount(shell, (w * q).ravel(), minlength=40)[:nb]
        acc /= n; out[name] = {'k': (np.arange(nb) * 2 * np.pi / L).tolist(), 'linear': acc[0].tolist(), 'nonlinear': acc[1].tolist(), 'tensor': acc[2].tolist(), 'energy': acc[3].tolist(),
                               'totals': {'linear': float(acc[0].sum()), 'nonlinear': float(acc[1].sum()), 'tensor': float(acc[2].sum())}}
    json.dump(out, open(RES / 'transfer_spectra.json', 'w'), indent=1, default=float)
    return out


# ------------------------------------------------------------------ time-step study (V21)
def _dt_job(args):
    name, par, ten, beta, tr, roi64, dt, seeds = args
    m = NITE(N, L, tensor=ten, dt=dt, beta=beta, fb_trace=tr, workers=1, **par); v = m.advance(m.initial(roi64, seeds), 100.0)
    shell = np.rint(np.sqrt(m.K2) / (2 * np.pi / L)).astype(int).ravel(); Es, S = [], 0.0
    def hook(i, t, v):
        if (i + 1) % 5 == 0:
            Es.append(m.energy(v)); S_ = np.bincount(shell, (m.pw * np.abs(v) ** 2).mean(0).ravel(), minlength=40)[1:8]; hook.S = hook.S + S_
    hook.S = 0.0
    rates, v = (ca.lyapunov_fd if beta else ca.lyapunov_tangent)(m, v, seeds, 600.0, hook=hook)
    Es = np.array(Es)
    return {'model': name, 'dt': dt, 'E_mean': float(Es.mean()), 'E_std': float(Es.std()), 'spectrum': (hook.S / len(Es)).tolist(), 'lam': float(rates.mean()), 'lam_se': ca.block_se(rates.mean(1), 50),
            'finite': bool(np.isfinite(m.to_real(v)).all()), 'hermitian_defect': m.hermitian_defect(v)}


def timestep_study(seeds=(21, 22, 23, 24)):
    x, lab = ob.load_crab(); ctx = E.make_context(x, CFG['observation']['development_roi'], lab); tol = CFG['validation_tolerances']['V21_time_step']
    models = [('KS', {}, None, 0.0), ('NITE (structure tensor)', {'gamma': 0.5}, ctx['T']['Structure tensor'], 0.0), ('Full + dynamic feedback', {'gamma': 0.5}, ctx['T']['Full proposed'], 0.5)]
    jobs = [(n, par, ten, beta, ctx['trace'], ctx['roi64'], dt, list(seeds)) for dt in (0.05, 0.1, 0.2) for n, par, ten, beta in models]
    with mp.get_context('fork').Pool(2) as pool:
        res = pool.map(_dt_job, jobs, chunksize=1)
    ref = {r['model']: r for r in res if r['dt'] == 0.05}; ok = {}
    for r in res:
        b = ref[r['model']]
        r['dE'] = abs(r['E_mean'] - b['E_mean']) / b['E_mean']; r['dStd'] = abs(r['E_std'] - b['E_std']) / b['E_std']; r['dex'] = float(np.abs(np.log10(np.array(r['spectrum']) / np.array(b['spectrum']))).max())
        r['dlam'] = abs(r['lam'] - b['lam'])
        r['pass'] = bool(r['finite'] and r['hermitian_defect'] == 0 and r['dE'] < tol['mean_energy_rel'] and r['dStd'] < tol['energy_std_rel'] and r['dex'] < tol['spectrum_dex'] and r['dlam'] < tol['exponent_abs'])
        ok.setdefault(r['dt'], []).append(r['pass'])
    chosen = max(dt for dt, v in ok.items() if all(v))
    json.dump({'production_dt': chosen, 'tolerance': tol, 'runs': res}, open(RES / 'timestep_study.json', 'w'), indent=1, default=float)
    for r in res:
        print(r['model'], r['dt'], 'E %.3f dE %.3f dStd %.3f dex %.3f lam %.4f dlam %.4f %s' % (r['E_mean'], r['dE'], r['dStd'], r['dex'], r['lam'], r['dlam'], 'PASS' if r['pass'] else 'FAIL'), flush=True)
    print('production dt', chosen)
    return chosen


# ------------------------------------------------------------------ fifteen tests of SP 800-22 on 100 sequences of 10^6 bits
def nist_study():
    import nist_sp800_22 as ns
    d = RES / 'nist'; out = {}
    streams = {'Raw dense threshold bits': lambda: np.frombuffer((d / 'raw_dense.txt').read_bytes(), np.uint8) - 48,
               'SHA-256 of a counter (no entropy)': lambda: ra.sha_counter_bits(100_000_000),
               'NumPy PCG64 (implementation control)': lambda: np.random.default_rng(2026).integers(0, 2, 100_000_000, dtype=np.uint8)}
    for name, f in streams.items():
        out[name] = ns.assess(f()); print(name, out[name]['lines_passing'], '/', out[name]['lines_total'], flush=True)
        json.dump(out, open(RES / 'nist_sp800_22.json', 'w'), indent=1, default=float)
    return out
