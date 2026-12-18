"""Tables and manuscript values of the robustness, attribution and motif-gating studies (called by analysis.make_tables)."""
import itertools, json, math
import numpy as np
from scipy import stats
import statistical_analysis as sa


def _p(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def boot_mean(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def _ci(m, lo, hi, d=3):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


# ------------------------------------------------------------------ statistics for nested region data
def hierarchical_bootstrap(groups, n=10000, seed=0, resample_observations=True):
    """groups: {observation: [array of paired differences per region]}.  Mean of the region means with a percentile
    interval; observations (optional), regions within an observation and seeds within a region are resampled."""
    rng = np.random.default_rng(seed); obs = list(groups); out = np.empty(n)
    for b in range(n):
        pick = [obs[i] for i in rng.integers(0, len(obs), len(obs))] if resample_observations else obs
        means = []
        for o in pick:
            regs = groups[o]
            for j in rng.integers(0, len(regs), len(regs)):
                d = regs[j]; means.append(d[rng.integers(0, len(d), len(d))].mean())
        out[b] = np.mean(means)
    point = float(np.mean([d.mean() for regs in groups.values() for d in regs]))
    return {'mean': point, 'ci_lo': float(np.quantile(out, 0.025)), 'ci_hi': float(np.quantile(out, 0.975))}


def random_intercept(D):
    """Balanced one-way random-effects model d[r, s] = mu + b_r + e_rs (region as random effect): ANOVA estimators,
    t interval for mu with (regions - 1) degrees of freedom and the intraclass correlation."""
    D = np.asarray(D, float); R, n = D.shape; m = D.mean(); rb = D.mean(1)
    msb = n * ((rb - m) ** 2).sum() / (R - 1); msw = ((D - rb[:, None]) ** 2).sum() / (R * (n - 1))
    s2b = max((msb - msw) / n, 0.0); se = math.sqrt(msb / (R * n)); t = stats.t.ppf(0.975, R - 1)
    return {'mean': float(m), 'ci_lo': float(m - t * se), 'ci_hi': float(m + t * se), 'P': float(2 * stats.t.sf(abs(m / se), R - 1)),
            'sigma_region': math.sqrt(s2b), 'sigma_residual': math.sqrt(msw), 'icc': float(s2b / (s2b + msw)), 'regions': int(R), 'seeds': int(n)}


def region_contrast(A, B, tags):
    """A, B: {tag: per-seed array}.  Statistics of the contrast A - B over the regions in `tags` (paired by seed)."""
    D = {t: np.asarray(A[t], float) - np.asarray(B[t], float) for t in tags}; med = np.array([np.median(D[t]) for t in tags])
    praw = np.array([sa.wilcoxon_p(D[t]) for t in tags]); padj = np.array(sa.holm(list(praw)))
    groups = {}
    for t in tags:
        groups.setdefault(t.split('|')[0], []).append(D[t])
    hb = hierarchical_bootstrap(groups); hb2 = hierarchical_bootstrap(groups, resample_observations=False); ri = random_intercept(np.stack([D[t] for t in tags]))
    return {'n_regions': len(tags), 'n_positive': int((med > 0).sum()), 'sign_test_P': sa.sign_test(med), 'median': float(np.median(med)),
            'n_sig': int(((padj < 0.05) & (med > 0)).sum()), 'n_sig_negative': int(((padj < 0.05) & (med < 0)).sum()),
            'n_sig_unadjusted': int(((praw < 0.05) & (med > 0)).sum()), 'n_sig_negative_unadjusted': int(((praw < 0.05) & (med < 0)).sum()),
            'hier': hb, 'hier_regions_only': hb2, 'mixed': ri, 'region_medians': {t: float(m) for t, m in zip(tags, med)}, 'region_P_holm': {t: float(p) for t, p in zip(tags, padj)}}


# ------------------------------------------------------------------ Shapley values
def shapley(values, n):
    """values: array (2^n, seeds) of v(S), S coded by bit mask.  Returns phi (n, seeds) and the pairwise
    Shapley interaction index I (n, n, seeds)."""
    v = np.asarray(values, float); phi = np.zeros((n, v.shape[1])); I = np.zeros((n, n, v.shape[1])); f = math.factorial
    for i in range(n):
        for S in range(2 ** n):
            if S >> i & 1:
                continue
            s = bin(S).count('1'); phi[i] += f(s) * f(n - s - 1) / f(n) * (v[S | 1 << i] - v[S])
    for i, j in itertools.combinations(range(n), 2):
        for S in range(2 ** n):
            if S >> i & 1 or S >> j & 1:
                continue
            s = bin(S).count('1')
            I[i, j] += f(s) * f(n - s - 2) / f(n - 1) * (v[S | 1 << i | 1 << j] - v[S | 1 << i] - v[S | 1 << j] + v[S])
        I[j, i] = I[i, j]
    return phi, I


def extra2(V, RES, TAB, write, by, load):
    D = V['derived']
    # ---------------- collect per-seed region data of every tensor (seeds 1-10, random initial states, t = 60-300)
    rg = load('region_study.json'); tags = list(dict.fromkeys(r['tag'] for r in rg)); test = [t for t in tags if not t.endswith('|development')]
    Q = {'Qobs': {}, 'Qraw': {}}
    def take(runs, rename=None):
        for key in Q:
            for t in tags:
                for n, a in by(runs, key, lambda r: r['tag'] == t).items():
                    Q[key].setdefault((rename or {}).get(n, n), {})[t] = a
    take(rg)
    if (RES / 'product_study.json').exists():
        take(load('product_study.json')['regions'])
    have_aligned = (RES / 'aligned_study.json').exists()
    if have_aligned:
        al = load('aligned_study.json'); take(al['regions'])
    have_fine = (RES / 'finescale_study.json').exists()
    if have_fine:
        fine = load('finescale_study.json'); take(fine['regions'])
    # ---------------- Holm-adjusted counts for the main region contrasts (replaces the unadjusted counts)
    main = {'full_minus_none': ('Full proposed', 'No tensor'), 'st_minus_none': ('Structure tensor', 'No tensor'), 'm8_minus_none': ('Original M8', 'No tensor'), 'full_minus_st': ('Full proposed', 'Structure tensor')}
    for k, (a, b) in main.items():
        rc = region_contrast(Q['Qobs'][a], Q['Qobs'][b], test)
        V['regions'][k].update({'n_sig': rc['n_sig'], 'n_sig_negative': rc['n_sig_negative'], 'n_sig_unadjusted': rc['n_sig_unadjusted'], 'hier': rc['hier'], 'mixed': rc['mixed']})
    contrasts = [('Structure tensor', 'No tensor'), ('Full proposed', 'No tensor'), ('Original M8', 'No tensor'), ('Full proposed', 'Structure tensor'), ('Full, product weights', 'Structure tensor')]
    if have_aligned:
        contrasts += [('Aligned motif', 'Concentrated ST'), ('Aligned motif', 'Structure tensor'), ('Concentrated ST', 'Structure tensor'), ('Coherence-weighted ST', 'Structure tensor'), ('Hybrid', 'Structure tensor'),
                      ('Hybrid', 'Coherence-weighted ST'), ('Hybrid', 'Full proposed'), ('Aligned motif (RMS-matched)', 'Structure tensor'), ('Hybrid (RMS-matched)', 'Structure tensor')]
    if have_fine:
        contrasts += [('Fine-scale ST (rho = 1)', 'Structure tensor'), ('Fine-scale ST (rho = 0.5)', 'Structure tensor'), ('Aligned motif', 'Fine-scale ST (rho = 1)')]
    V['contrasts'] = {}
    for key, fn in (('Qobs', 'S_region_contrasts.csv'), ('Qraw', 'S_region_contrasts_raw.csv')):
        rows = []; V['contrasts'][key] = {}
        for a, b in contrasts:
            if a not in Q[key] or b not in Q[key]:
                continue
            rc = region_contrast(Q[key][a], Q[key][b], test); V['contrasts'][key][f'{a} - {b}'] = rc
            rows.append([f'{a} − {b}', f"{rc['median']:+.3f}", f"{rc['n_positive']}/{rc['n_regions']}", _p(rc['sign_test_P']), f"{rc['n_sig']} / {rc['n_sig_negative']}",
                         _ci(rc['hier']['mean'], rc['hier']['ci_lo'], rc['hier']['ci_hi']), _ci(rc['mixed']['mean'], rc['mixed']['ci_lo'], rc['mixed']['ci_hi'])])
        write(fn, ['Contrast', 'Median of region medians', 'Regions positive', 'Sign test P', 'Significant after Holm: gain / loss', 'Hierarchical bootstrap mean [95% CI]', 'Random-intercept mean [95% CI]'], rows)
    D['icc_full_st'] = V['contrasts']['Qobs']['Full proposed - Structure tensor']['mixed']['icc']
    rows = []
    for a, b in contrasts:
        k = f'{a} - {b}'
        if k not in V['contrasts']['Qobs'] or b == 'No tensor':
            continue
        o, r = V['contrasts']['Qobs'][k], V['contrasts']['Qraw'][k]
        rows.append([f'{a} − {b}', f"{o['n_positive']}/{o['n_regions']}", _ci(o['hier']['mean'], o['hier']['ci_lo'], o['hier']['ci_hi']), f"{r['n_positive']}/{r['n_regions']}", _ci(r['hier']['mean'], r['hier']['ci_lo'], r['hier']['ci_hi'])])
    write('gating_test.csv', ['Contrast', 'Q_obs: regions positive', 'Q_obs: mean difference [95% CI]', 'Q_raw: regions positive', 'Q_raw: mean difference [95% CI]'], rows)
    # ---------------- aligned motif tensor, concentration-matched control and hybrids
    if have_aligned:
        A = V['aligned'] = {'tensors': al['tensors_development'], 'dev': {}, 'predicted': {}}
        ts = load('tensor_study.json'); fit = V['anisotropy']['fit']; rows = []
        for ic in ('obs', 'rand'):
            qd = by(al['development'], 'Qobs', lambda r: r['ic'] == ic); qr = by(al['development'], 'Qraw', lambda r: r['ic'] == ic)
            st = by(ts, 'Qobs', lambda r: r['ic'] == ic)['Structure tensor']; str_ = by(ts, 'Qraw', lambda r: r['ic'] == ic)['Structure tensor']
            A['dev'][ic] = {}
            for n in qd:
                r1 = sa.paired_row(f'{n} - ST', qd[n], st); r2 = sa.paired_row(f'{n} - ST', qr[n], str_)
                A['dev'][ic][n] = {'mean': float(qd[n].mean()), 'sd': float(qd[n].std(ddof=1)), 'raw_mean': float(qr[n].mean()), 'minus_st': r1, 'raw_minus_st': r2,
                                   'predicted': fit[ic]['intercept'] + fit[ic]['slope'] * al['tensors_development'][n]['alpha']}
        for n, t in al['tensors_development'].items():
            if not isinstance(t, dict):
                continue
            o = A['dev']['obs'].get(n); r = A['dev']['rand'].get(n)
            rows.append([n, f"{t['alpha']:.3f}", f"{t['efficiency']:.2f}", f"{t['rho']:.2f}", f"{o['predicted']:.3f}" if o else '—', f"{o['mean']:.3f} ± {o['sd']:.3f}" if o else '—', f"{r['mean']:.3f} ± {r['sd']:.3f}" if r else '—',
                         f"{o['raw_mean']:.3f}" if o else '—'])
        write('S_aligned_tensors.csv', ['Tensor', 'α', 'ε', 'Concentration ρ', 'Q_obs predicted from α', 'Q_obs, observed initial state', 'Q_obs, random initial state', 'Q_raw, observed initial state'], rows)
        pr = V['contrasts']['Qobs']['Aligned motif - Concentrated ST']
        A['primary'] = pr; A['decision'] = bool(pr['sign_test_P'] < 0.05 and pr['n_positive'] > pr['n_regions'] / 2 and pr['hier']['ci_lo'] > 0)
        A['p_dev'] = al['tensors_development']['p']; A['p_regions'] = [float(d['p']) for d in al['tensors_regions']]
        # prediction of the region medians of the three new trace-matched tensors from alpha (law fitted on the development region)
        xs, ys = [], []
        for d in al['tensors_regions']:
            t = f"{d['obs']}|{d['region']}"
            for n in ('Aligned motif', 'Concentrated ST', 'Coherence-weighted ST', 'Hybrid', 'Aligned motif (RMS-matched)', 'Hybrid (RMS-matched)'):
                xs.append(d[n]['alpha']); ys.append(float(np.mean(Q['Qobs'][n][t])))
        xs, ys = np.array(xs), np.array(ys); pred = fit['rand']['intercept'] + fit['rand']['slope'] * xs
        A['law_regions'] = {'n': int(len(xs)), 'r2_pearson': float(np.corrcoef(xs, ys)[0, 1] ** 2), 'spearman': float(stats.spearmanr(xs, ys)[0]), 'slope': float(np.polyfit(xs, ys, 1)[0]),
                            'rmse_of_prediction': float(np.sqrt(np.mean((pred - ys) ** 2))), 'alpha': xs.tolist(), 'Q': ys.tolist()}
        D.update({'am_alpha': al['tensors_development']['Aligned motif']['alpha'], 'cst_alpha': al['tensors_development']['Concentrated ST']['alpha'],
                  'hy_alpha': al['tensors_development']['Hybrid']['alpha'], 'co_alpha': al['tensors_development']['Coherence-weighted ST']['alpha']})
    # ---------------- raw-gradient aligned anisotropy and the fine-scale control
    if have_fine:
        xs, ys, xo, yo = [], [], [], []
        for d in fine['tensors_regions']:
            t = f"{d['obs']}|{d['region']}"
            for n in d['alpha_raw']:
                if n in Q['Qraw'] and t in Q['Qraw'][n]:
                    xs.append(d['alpha_raw'][n]); ys.append(float(np.mean(Q['Qraw'][n][t]))); xo.append(d['alpha'][n]); yo.append(float(np.mean(Q['Qobs'][n][t])))
        dv = [d for d in fine['tensors_regions'] if d['region'] == 'development'][0]
        V['finescale'] = {'alpha_raw': dv['alpha_raw'], 'alpha': dv['alpha'], 'law_raw': {'n': len(xs), 'r2': float(np.corrcoef(xs, ys)[0, 1] ** 2), 'spearman': float(stats.spearmanr(xs, ys)[0]), 'slope': float(np.polyfit(xs, ys, 1)[0])},
                          'law_obs': {'n': len(xo), 'r2': float(np.corrcoef(xo, yo)[0, 1] ** 2), 'spearman': float(stats.spearmanr(xo, yo)[0])}, 'points_raw': [xs, ys]}
    # ---------------- confirmation on the independent AllWISE fields
    if (RES / 'fields_study.json').exists():
        fs = load('fields_study.json'); runs = fs['runs']; ft = list(dict.fromkeys(r['tag'] for r in runs)); QF = {'Qobs': {}, 'Qraw': {}}
        for key in QF:
            for t in ft:
                for n, a in by(runs, key, lambda r: r['tag'] == t).items():
                    QF[key].setdefault(n, {})[t] = a
        F = V['fields'] = {'n_fields': len(ft), 'hypotheses': {}, 'contrasts': {'Qobs': {}, 'Qraw': {}}, 'missing_max': float(max(f['missing_in_crop'] for f in fs['fields'])),
                           'n_missing': int(sum(f['missing_in_crop'] > 0 for f in fs['fields'])), 'psd': bool(all(f['psd'] for f in fs['fields']))}
        hyp = {'H1': ('Qraw', 'Aligned motif', 'Concentrated ST', 1), 'H2': ('Qraw', 'Hybrid', 'Structure tensor', 1), 'H3': ('Qobs', 'Full proposed', 'Structure tensor', -1)}
        hc = {h: region_contrast(QF[k][a], QF[k][b], ft) for h, (k, a, b, sg) in hyp.items()}; padj = sa.holm([hc[h]['sign_test_P'] for h in hyp])
        for (h, (k, a, b, sg)), p in zip(hyp.items(), padj):
            c = hc[h]; ok = bool(p < 0.05 and np.sign(c['hier']['mean']) == sg and (c['hier']['ci_lo'] > 0 if sg > 0 else c['hier']['ci_hi'] < 0))
            F['hypotheses'][h] = dict(c, outcome=k, contrast=f'{a} - {b}', direction=sg, sign_P_holm=float(p), confirmed=ok, n_in_direction=int(c['n_positive'] if sg > 0 else c['n_regions'] - c['n_positive']))
        fcon = [c for c in contrasts if c[1] != 'No tensor'] + [('Full proposed', 'No tensor'), ('Structure tensor', 'No tensor'), ('Fine-scale ST (rho = 1)', 'Structure tensor'), ('Aligned motif', 'Fine-scale ST (rho = 1)')]
        fcon = list(dict.fromkeys(c for c in fcon if c[0] in QF['Qobs'] and c[1] in QF['Qobs'])); rows = []
        for a, b in fcon:
            o = region_contrast(QF['Qobs'][a], QF['Qobs'][b], ft); r = region_contrast(QF['Qraw'][a], QF['Qraw'][b], ft); F['contrasts']['Qobs'][f'{a} - {b}'] = o; F['contrasts']['Qraw'][f'{a} - {b}'] = r
            rows.append([f'{a} − {b}', f"{o['n_positive']}/{o['n_regions']}", _ci(o['hier']['mean'], o['hier']['ci_lo'], o['hier']['ci_hi']), f"{r['n_positive']}/{r['n_regions']}", _ci(r['hier']['mean'], r['hier']['ci_lo'], r['hier']['ci_hi'])])
        write('fields_contrasts.csv', ['Contrast', 'Q_obs: fields positive', 'Q_obs: mean difference [95% CI]', 'Q_raw: fields positive', 'Q_raw: mean difference [95% CI]'], rows)
        med = lambda k, n, t: float(np.median(QF[k][n][t]))
        write('S_fields.csv', ['Field', 'RA (°)', 'Dec (°)', 'Missing pixels (%)', 'Q_obs, structure tensor', 'Q_obs, full proposed', 'Q_obs, aligned motif', 'Q_raw, structure tensor', 'Q_raw, aligned motif', 'Q_raw, hybrid'],
              [[f['field'], f"{f['RA']:.3f}", f"{f['Dec']:.3f}", f"{100 * f['missing_in_crop']:.2f}"] + [f"{med(k, n, 'AllWISE W3|' + f['field']):.3f}" for k, n in (('Qobs', 'Structure tensor'), ('Qobs', 'Full proposed'), ('Qobs', 'Aligned motif'),
               ('Qraw', 'Structure tensor'), ('Qraw', 'Aligned motif'), ('Qraw', 'Hybrid'))] for f in fs['fields']])
        xs = [f['alpha_raw'][n] for f in fs['fields'] for n in f['alpha_raw'] if n != 'No tensor']; ys = [float(np.mean(QF['Qraw'][n]['AllWISE W3|' + f['field']])) for f in fs['fields'] for n in f['alpha_raw'] if n != 'No tensor']
        F['law_raw'] = {'n': len(xs), 'r2': float(np.corrcoef(xs, ys)[0, 1] ** 2), 'spearman': float(stats.spearmanr(xs, ys)[0])}
        D['fields_confirmed'] = int(sum(v['confirmed'] for v in F['hypotheses'].values()))
    # ---------------- Shapley game
    if (RES / 'shapley_study.json').exists():
        sh = load('shapley_study.json'); S = V['shapley'] = {'regions': []}; rows = []; rows_i = []; fitk = V['anisotropy']['fit']['rand']
        for g in sh:
            pl = g['players']; n = len(pl); vals = np.array([g['values'][str(m)] for m in range(2 ** n)]); phi, I = shapley(vals, n)
            al_f = np.array([g['alpha'][f] for f in pl]); al_S = np.array([sum(al_f[i] for i in range(n) if m >> i & 1) for m in range(2 ** n)]); vm = vals.mean(1)
            add = np.array([sum(phi[i].mean() for i in range(n) if m >> i & 1) for m in range(2 ** n)]) + vm[0]
            sl, ic0, r, _, _ = stats.linregress(al_S, vm)
            pint = {}; pvals = []; pairs = list(itertools.combinations(range(n), 2))
            for i, j in pairs:
                pvals.append(sa.wilcoxon_p(I[i, j]))
            padj = sa.holm(pvals)
            for (i, j), p in zip(pairs, padj):
                pint[f'{pl[i]}|{pl[j]}'] = {'I': float(I[i, j].mean()), 'P_holm': float(p)}
            pair_abl = {f'{pl[i]}|{pl[j]}': {'joint': float((vals[-1] - vals[(2 ** n - 1) & ~(1 << i) & ~(1 << j)]).mean()),
                                               'sum_single': float((2 * vals[-1] - vals[(2 ** n - 1) & ~(1 << i)] - vals[(2 ** n - 1) & ~(1 << j)]).mean())} for i, j in pairs}
            reg = {'obs': g['obs'], 'region': g['region'], 'players': pl, 'seeds': len(g['seeds']), 'v_full': float(vm[-1]), 'v_empty': float(vm[0]),
                   'phi': {f: {'mean': float(phi[i].mean()), 'ci_lo': boot_mean(phi[i])[0], 'ci_hi': boot_mean(phi[i])[1], 'P': sa.wilcoxon_p(phi[i]), 'alpha': float(al_f[i]),
                               'trace_share': g['trace_share'][f], 'predicted': float(fitk['slope'] * al_f[i])} for i, f in enumerate(pl)},
                   'additivity_r2': float(np.corrcoef(add, vm)[0, 1] ** 2), 'alpha_r2': float(r ** 2), 'alpha_slope': float(sl), 'phi_alpha_r': float(np.corrcoef(al_f, phi.mean(1))[0, 1]),
                   'phi_alpha_spearman': float(stats.spearmanr(al_f, phi.mean(1))[0]), 'interaction': pint, 'n_interactions_sig': int(sum(v['P_holm'] < 0.05 for v in pint.values())), 'n_pairs': len(pairs),
                   'max_abs_interaction': float(max(abs(v['I']) for v in pint.values())), 'pair_ablation': pair_abl,
                   'pair_nonadditivity_max': float(max(abs(v['joint'] - v['sum_single']) for v in pair_abl.values())), 'coalition_alpha': al_S.tolist(), 'coalition_value': vm.tolist(),
                   'I_matrix': I.mean(2).tolist(), 'n_coalitions': int(2 ** n), 'v_gain': float(vm[-1] - vm[0])}
            padj_phi = sa.holm([reg['phi'][f]['P'] for f in pl])
            for f, p in zip(pl, padj_phi):
                reg['phi'][f]['P_holm'] = float(p)
            S['regions'].append(reg); short = g['obs'].split(' (')[0].replace(' star-forming region', '').replace(' Nebula', '')
            for f in pl:
                q = reg['phi'][f]
                rows.append([f"{short}, {g['region']}", f, f"{100 * q['trace_share']:.1f}", f"{q['alpha']:+.3f}", f"{q['predicted']:+.4f}", f"{q['mean']:+.4f} [{q['ci_lo']:+.4f}, {q['ci_hi']:+.4f}]", _p(q['P_holm'])])
            for k, v in pint.items():
                a, b = k.split('|'); pa = pair_abl[k]
                rows_i.append([f"{short}, {g['region']}", a, b, f"{v['I']:+.4f}", _p(v['P_holm']), f"{pa['joint']:+.4f}", f"{pa['sum_single']:+.4f}"])
        dv = R0 = S['regions'][0]
        write('shapley_development.csv', ['Family', 'Trace (%)', 'α of the family part', 'k α (linear response)', 'Shapley value of Q_obs [95% CI]', 'Adjusted P'],
              [[f, f"{100 * q['trace_share']:.1f}", f"{q['alpha']:+.3f}", f"{q['predicted']:+.4f}", f"{q['mean']:+.4f} [{q['ci_lo']:+.4f}, {q['ci_hi']:+.4f}]", _p(q['P_holm'])] for f, q in dv['phi'].items()])
        write('S_shapley.csv', ['Region', 'Family', 'Trace (%)', 'α of the family part', 'k α (linear response)', 'Shapley value of Q_obs [95% CI]', 'Adjusted P'], rows)
        write('S_shapley_interactions.csv', ['Region', 'Family 1', 'Family 2', 'Interaction index', 'Adjusted P', 'Joint removal: change of Q_obs', 'Sum of single removals'], rows_i)
        fams = sorted(set.intersection(*[set(r['players']) for r in S['regions']])); R = S['regions']
        rk = [float(stats.spearmanr([a['phi'][f]['mean'] for f in fams], [b['phi'][f]['mean'] for f in fams])[0]) for a, b in itertools.combinations(R, 2)]
        S['rank_stability'] = {'families': fams, 'spearman_min': float(min(rk)), 'spearman_median': float(np.median(rk)), 'pairs': len(rk)}
        S['n_regions'] = len(R)
        S['sign_consistent'] = {f: int(sum(np.sign(r['phi'][f]['mean']) == np.sign(R[0]['phi'][f]['mean']) for r in R)) for f in fams}
        D.update({'shap_add_r2_min': min(r['additivity_r2'] for r in R), 'shap_alpha_r2_min': min(r['alpha_r2'] for r in R), 'shap_alpha_r2_max': max(r['alpha_r2'] for r in R),
                  'shap_int_sig': sum(r['n_interactions_sig'] for r in R), 'shap_int_pairs': sum(r['n_pairs'] for r in R), 'shap_coalitions': sum(2 ** len(r['players']) for r in R)})
    # ---------------- local maps
    if (RES / 'local_maps.json').exists():
        lm = load('local_maps.json'); V['local'] = {}
        for nm, st in lm.items():
            best = max(st['by_sigma'], key=lambda k: st['by_sigma'][k]['r_mean_map']); b = st['by_sigma'][best]; z = st['by_sigma']['0']
            V['local'][nm] = {'best_sigma': float(best), 'r_best': b['r_mean_map'], 'p_shift_best': b['p_shift'], 'null_95_best': b['null_abs_95'], 'r_unsmoothed': z['r_mean_map'],
                              'r_per_seed_mean': float(np.mean(b['r_per_seed'])), 'r_per_seed_sd': float(np.std(b['r_per_seed'], ddof=1)), 'r_per_seed_positive': int(np.sum(np.array(b['r_per_seed']) > 0)),
                              'seeds': len(b['r_per_seed']), 'r_no_tensor_field': st['r_no_tensor_field'], 'by_sigma': {k: v['r_mean_map'] for k, v in st['by_sigma'].items()}, 'by_family': st['by_family']}
        write('S_local_maps.csv', ['Tensor', 'Smoothing of the tensor map (grid points)', 'Correlation with the local alignment map', '95th percentile of absolute r under circular shifts', 'Shift-test P'],
              [[nm, k, f"{v['r_mean_map']:.3f}", f"{v['null_abs_95']:.3f}", _p(v['p_shift'])] for nm, st in lm.items() for k, v in st['by_sigma'].items()])
    # ---------------- resolution, domain, parameters
    if (RES / 'resolution_study.json').exists():
        rs = load('resolution_study.json'); runs = rs['runs']; cfgs = list(dict.fromkeys(r['config'] for r in runs)); base = 'N = 64, L = 32'
        order = ['N = 64, L = 32', 'N = 128, L = 32', 'N = 256, L = 32', 'N = 128, L = 64']; cfgs.sort(key=lambda c: (order.index(c) if c in order else 99, c)); X = V['resolution'] = {'configs': {}, 'refinement': rs['refinement']}; rows = []
        def col(c, n, k):
            a = [r for r in runs if r['config'] == c and r['name'] == n]; a.sort(key=lambda r: r['seed'])
            return np.array([r[k] for r in a if k in r], float)
        for c in cfgs:
            X['configs'][c] = {}
            for n in ('No tensor', 'Structure tensor', 'Full proposed'):
                q = col(c, n, 'Qobs'); e = col(c, n, 'E'); l = col(c, n, 'lam1'); fin = all(r['finite'] for r in runs if r['config'] == c and r['name'] == n)
                dq = sa.cliffs_delta(q, col(base, n, 'Qobs')) if c != base else 0.0
                X['configs'][c][n] = {'n': int(len(q)), 'Q': float(q.mean()), 'Q_sd': float(q.std(ddof=1)), 'E': float(e.mean()), 'E_sd': float(e.std(ddof=1)), 'lam1': float(l.mean()) if len(l) else float('nan'),
                                      'finite': bool(fin), 'defect': float(max(r['hermitian_defect'] for r in runs if r['config'] == c and r['name'] == n)), 'cliff_Q_vs_base': float(dq),
                                      'E_rel_base': float(e.mean() / col(base, n, 'E').mean() - 1)}
            d = sa.paired_row('ST - Full', col(c, 'Structure tensor', 'Qobs'), col(c, 'Full proposed', 'Qobs')); d0 = sa.paired_row('Full - none', col(c, 'Full proposed', 'Qobs'), col(c, 'No tensor', 'Qobs'))
            X['configs'][c]['st_minus_full'] = d; X['configs'][c]['full_minus_none'] = d0; g = X['configs'][c]
            rows.append([c, g['No tensor']['n'], f"{g['No tensor']['E']:.2f}", f"{g['No tensor']['lam1']:.3f}" if np.isfinite(g['No tensor']['lam1']) else '—', f"{g['Structure tensor']['Q']:.3f} ± {g['Structure tensor']['Q_sd']:.3f}",
                         f"{g['Full proposed']['Q']:.3f} ± {g['Full proposed']['Q_sd']:.3f}", _ci(d0['median_diff'], d0['ci_lo'], d0['ci_hi']), _ci(d['median_diff'], d['ci_lo'], d['ci_hi'])])
        write('S_resolution.csv', ['Setting', 'Seeds', 'Energy, no tensor', 'Largest exponent, no tensor', 'Q_obs, structure tensor', 'Q_obs, full proposed', 'Full minus no tensor [95% CI]', 'Structure tensor minus full [95% CI]'], rows)
        write('S_refinement.csv', ['Grid points per side', 'Energy at T = 2', 'Relative L² error against 256 points', 'Hermitian defect'],
              [[r['N'], f"{r['energy']:.9f}", f"{r['rel_L2_error']:.1e}" if r['rel_L2_error'] > 0 else 'reference', f"{r['hermitian_defect']:.0e}"] for r in rs['refinement']])
        grid = [c for c in cfgs if c.startswith('N =') and c.endswith('L = 32') and c != base]; par = [c for c in cfgs if not c.startswith('N =')]; C = X['configs']
        D.update({'res_all_finite': bool(all(C[c][n]['finite'] for c in cfgs for n in ('No tensor', 'Structure tensor', 'Full proposed'))),
                  'res_rank_kept': int(sum(C[c]['st_minus_full']['median_diff'] > 0 and C[c]['full_minus_none']['median_diff'] > 0 for c in cfgs)), 'res_n_configs': len(cfgs),
                  'res_E_grid_max': 100 * max(abs(C[c]['No tensor']['E_rel_base']) for c in grid), 'res_refine_64': rs['refinement'][0]['rel_L2_error'], 'res_refine_128': [r for r in rs['refinement'] if r['N'] == 128][0]['rel_L2_error'],
                  'res_lam_128': C['N = 128, L = 32']['No tensor']['lam1'], 'res_lam_64': C[base]['No tensor']['lam1'], 'res_lam_L64': C['N = 128, L = 64']['No tensor']['lam1']})
