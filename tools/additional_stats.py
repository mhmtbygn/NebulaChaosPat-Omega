"""Summary statistics of the additional robustness analyses (R1, R1M, R5) and Figure 11.

Reads results/revision/R1_*.json, R1M_*.json and R5_*.json and writes results/revision/additional_summary.json:
  * resolution-matched contrasts (R1) for the eleven held-out regions and the sixteen AllWISE fields
    (mean of the location values D1 = median over seeds of the paired difference; bootstrap over locations, then seeds;
    exact two-sided sign test over locations);
  * the same contrasts pooled over the 27 locations with a hierarchical bootstrap over 19 observations (Crab,
    Horsehead, W5 and each AllWISE field), locations within an observation and seeds within a location, and a sign test
    over the 19 observation medians;
  * the six alignment indices of Eq. (18), with Q3 and Q6 also restricted to pixels of non-zero observed gradient (R1M);
  * the number of pixels with zero observed gradient per location;
  * equivalence of the 20-seed Shapley interaction indices (R5) at the margins 0.005, 0.0075 and 0.01
    (90% percentile bootstrap interval over seeds inside the margin).
Usage: python tools/additional_stats.py
"""
import json, glob, math, itertools, pathlib, sys
import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]; REV = ROOT / 'results' / 'revision'; FIG = ROOT / 'figures'
QL = ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6')

CON = [('Aligned motif', 'Concentrated ST'), ('Aligned motif', 'Native concentrated ST'), ('Aligned motif (grid extraction)', 'Concentrated ST'),
       ('Aligned motif', 'Aligned motif (grid extraction)'), ('Native ST', 'Structure tensor'), ('Native multiscale ST', 'Structure tensor'),
       ('Native coherence-weighted ST', 'Coherence-weighted ST'), ('Native concentrated ST', 'Concentrated ST'), ('Hybrid', 'Structure tensor'),
       ('Hybrid', 'Native coherence-weighted ST'), ('Aligned motif', 'Native multiscale ST'), ('Full proposed', 'Structure tensor'),
       ('Full proposed (grid extraction)', 'Full proposed')]
DEC = [('Aligned motif', 'Concentrated ST'), ('Aligned motif', 'Native concentrated ST'), ('Aligned motif (grid extraction)', 'Concentrated ST'),
       ('Aligned motif', 'Aligned motif (grid extraction)'), ('Hybrid', 'Structure tensor'), ('Hybrid', 'Native coherence-weighted ST'),
       ('Full proposed', 'Structure tensor'), ('Structure tensor', 'No tensor'), ('Aligned motif', 'No tensor')]
FA = [('Aligned motif', 'Concentrated ST', 'Aligned motif − concentrated ST'),
      ('Aligned motif', 'Native concentrated ST', 'Aligned motif − native concentrated ST'),
      ('Aligned motif (grid extraction)', 'Concentrated ST', 'Aligned motif (grid) − concentrated ST'),
      ('Aligned motif', 'Aligned motif (grid extraction)', 'Aligned motif − aligned motif (grid)'),
      ('Native concentrated ST', 'Concentrated ST', 'Native − grid concentrated ST'),
      ('Hybrid', 'Structure tensor', 'Hybrid − ST'),
      ('Hybrid', 'Native coherence-weighted ST', 'Hybrid − native coherence-weighted ST'),
      ('Full proposed', 'Structure tensor', 'Full proposed − ST')]


def load(prefix):
    out = {}
    for f in sorted(glob.glob(str(REV / f'{prefix}_*.json'))):
        d = json.load(open(f)); tab = {}
        for r in d['runs']:
            tab.setdefault(r['name'], {})[r['seed']] = r
        out[d['tag']] = {'runs': tab, 'zero_gradient': d.get('zero_gradient')}
    return out


def observation(tag):
    o = tag.split('|')[0]
    return tag if o.startswith('AllWISE') else o.split(' ')[0]


def paired(L, tag, a, b, q):
    t = L[tag]['runs']
    return np.array([t[a][s][q] - t[b][s][q] for s in sorted(t[a])])


def sign_p(x):
    x = np.asarray(x); k = int((x > 0).sum()); n = int((x != 0).sum())
    return float(stats.binomtest(k, n, 0.5).pvalue) if n else 1.0


def location_contrast(L, tags, a, b, q, B=4000, seed=0):
    """Bootstrap over locations, then seeds (the scheme of Table S38)."""
    D = np.array([paired(L, t, a, b, q) for t in tags]); med = np.median(D, axis=1); n = len(med)
    r = np.random.default_rng(seed); li = r.integers(0, n, (B, n)); si = r.integers(0, D.shape[1], (B, n, D.shape[1]))
    bs = np.median(D[li[..., None], si], axis=2).mean(axis=1)
    return {'n': n, 'n_positive': int((med > 0).sum()), 'sign_P': sign_p(med), 'mean': float(med.mean()),
            'ci_lo': float(np.percentile(bs, 2.5)), 'ci_hi': float(np.percentile(bs, 97.5)), 'location_D1': med.tolist()}


def hierarchical_contrast(L, tags, a, b, q, B=10000, seed=0):
    """Hierarchical bootstrap: observations, locations within an observation, seeds within a location."""
    groups = {}
    for t in tags:
        groups.setdefault(observation(t), []).append(paired(L, t, a, b, q))
    rng = np.random.default_rng(seed); obs = list(groups); out = np.empty(B)
    for k in range(B):
        means = []
        for o in (obs[i] for i in rng.integers(0, len(obs), len(obs))):
            regs = groups[o]
            for j in rng.integers(0, len(regs), len(regs)):
                d = regs[j]; means.append(np.median(d[rng.integers(0, len(d), len(d))]))
        out[k] = np.mean(means)
    d1 = [np.median(d) for regs in groups.values() for d in regs]; om = [np.median([np.median(d) for d in regs]) for regs in groups.values()]
    return {'n_locations': len(d1), 'n_positive': int(sum(v > 0 for v in d1)), 'location_sign_P': sign_p(d1), 'mean': float(np.mean(d1)),
            'ci_lo': float(np.quantile(out, 0.025)), 'ci_hi': float(np.quantile(out, 0.975)),
            'n_observations': len(om), 'observations_positive': int(sum(v > 0 for v in om)), 'observation_sign_P': sign_p(om)}


def shapley_interactions(V, n):
    out = {}
    for i, j in itertools.combinations(range(n), 2):
        others = [k for k in range(n) if k not in (i, j)]; acc = 0
        for r in range(len(others) + 1):
            w = math.factorial(r) * math.factorial(n - r - 2) / math.factorial(n - 1)
            for S in itertools.combinations(others, r):
                m = sum(1 << k for k in S); acc = acc + w * (V[m | 1 << i | 1 << j] - V[m | 1 << i] - V[m | 1 << j] + V[m])
        out[(i, j)] = acc
    return out


def r5_margins(margins=(0.005, 0.0075, 0.01), B=10000, seed=0):
    rng = np.random.default_rng(seed); res = []
    for f in sorted(glob.glob(str(REV / 'R5_*.json'))):
        d = json.load(open(f)); V = np.array(d['values']); n = len(d['players']); I = shapley_interactions(V, n)
        idx = rng.integers(0, V.shape[1], (B, V.shape[1])); pairs = []
        for (i, j), x in I.items():
            lo, hi = np.quantile(x[idx].mean(1), [0.05, 0.95]); pairs.append({'pair': f"{d['players'][i]}|{d['players'][j]}", 'mean': float(x.mean()), 'ci90': [float(lo), float(hi)]})
        res.append({'tag': d['tag'], 'pairs': len(pairs), 'inside': {str(m): sum(1 for p in pairs if -m < p['ci90'][0] and p['ci90'][1] < m) for m in margins},
                    'max_abs_bound': max(max(abs(p['ci90'][0]), abs(p['ci90'][1])) for p in pairs), 'interactions': pairs})
    return res


def figure11(S, L):
    import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'Nimbus Roman', 'Times', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'savefig.dpi': 600})
    cols = {'Q1': '#2F6690', 'Q4': '#B23A48'}; mk = {'Q1': 'o', 'Q4': 's'}; off = {'Q1': -0.17, 'Q4': 0.17}
    fig = plt.figure(figsize=(5.7, 6.3)); gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.42, left=0.37, right=0.97, top=0.955, bottom=0.06)
    ax = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1]); ny = len(FA)
    for i, (a, b, lab) in enumerate(FA):
        y = ny - 1 - i
        for q in ('Q1', 'Q4'):
            c = S['pooled'][f'{a} - {b}'][q]; loc = S['location_D1_pooled'][f'{a} - {b}'][q]
            ax.scatter(loc, y + off[q] + np.random.default_rng(i * 7 + len(q)).uniform(-0.05, 0.05, len(loc)), s=5, color=cols[q], alpha=0.30, lw=0, zorder=1)
            ax.errorbar(c['mean'], y + off[q], xerr=[[c['mean'] - c['ci_lo']], [c['ci_hi'] - c['mean']]], fmt=mk[q], ms=4.5, mfc=cols[q], mec='black', mew=0.6,
                        ecolor='black', elinewidth=0.9, capsize=2, zorder=3)
    ax.axvline(0, color='0.45', lw=0.8, ls='--', zorder=0); ax.set_yticks(range(ny)); ax.set_yticklabels([f[2] for f in FA][::-1])
    ax.set_xlabel('Paired difference of alignment, D$_1$'); ax.set_title('(a) Resolution-matched contrasts (27 locations)', loc='left')
    h = [Line2D([], [], marker=mk[q], ls='', mfc=cols[q], mec='black', mew=0.6, ms=4.5, label=l) for q, l in (('Q1', 'Q1 = $Q_{\\mathrm{obs}}$'), ('Q4', 'Q4 = $Q_{\\mathrm{raw}}$'))]
    ax.legend(handles=h, loc='upper right', handletextpad=0.3, borderaxespad=0.1, ncol=2); ax.set_ylim(-0.6, ny + 0.3); ax.margins(x=0.04)
    HR = [FA[0], FA[1], FA[2], FA[5], FA[7], ('Structure tensor', 'No tensor', 'ST − no tensor')]
    qcols = ['Q1', 'Q2', 'Q3m', 'Q4', 'Q5', 'Q6m']
    M = np.array([[S['decomposition'][f'{a} - {b}'][q]['mean'] for q in qcols] for a, b, _ in HR]); vmax = 0.08
    im = axh.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; axh.text(j, i, f'{v:+.3f}'.replace('-', '−'), ha='center', va='center', fontsize=7, color='white' if abs(v) > 0.05 else 'black')
    axh.set_xticks(range(6)); axh.set_xticklabels(['Q1\nsmoothed, c', 'Q2\nsmoothed, |g|²', 'Q3\nraw, c', 'Q4\nraw, |g|²', 'Q5\nsmoothed, 1', 'Q6\nraw, 1'], fontsize=7)
    axh.set_yticks(range(len(HR))); axh.set_yticklabels([x[2] for x in HR])
    for s in axh.spines.values():
        s.set_visible(False)
    axh.tick_params(length=0); axh.set_title('(b) Mean D$_1$ by reference orientation and pixel weight', loc='left')
    out = FIG / 'Figure11.png'; fig.savefig(out, dpi=600); plt.close(fig)
    Image.open(out).convert('RGB').save(out, dpi=(600, 600))


def main():
    L = load('R1'); LM = load('R1M')
    if LM:
        for t in L:                                   # add the masked Q3 and Q6 of R1M to the R1 runs (Q1-Q6 are identical)
            for nm, runs in L[t]['runs'].items():
                for s, r in runs.items():
                    mr = LM[t]['runs'][nm][s]
                    assert all(abs(mr[q] - r[q]) < 1e-12 for q in QL)
                    r['Q3m'], r['Q6m'] = mr['Q3m'], mr['Q6m']
            L[t]['zero_gradient'] = LM[t]['zero_gradient']
    reg = sorted(t for t in L if not t.endswith('development') and not t.startswith('AllWISE')); fld = sorted(t for t in L if t.startswith('AllWISE')); locs = reg + fld
    QX = QL + (('Q3m', 'Q6m') if LM else ())
    S = {'sets': {'regions': len(reg), 'fields': len(fld), 'pooled': len(locs), 'observations': len({observation(t) for t in locs})},
         'regions': {}, 'fields': {}, 'pooled': {}, 'location_D1_pooled': {}, 'decomposition': {}}
    for a, b in CON:
        k = f'{a} - {b}'; S['regions'][k] = {}; S['fields'][k] = {}
        for q in ('Q1', 'Q4'):
            S['regions'][k][q] = location_contrast(L, reg, a, b, q); S['fields'][k][q] = location_contrast(L, fld, a, b, q)
    for a, b, _ in FA:
        k = f'{a} - {b}'; S['pooled'][k] = {}; S['location_D1_pooled'][k] = {}
        for q in ('Q1', 'Q4'):
            S['pooled'][k][q] = hierarchical_contrast(L, locs, a, b, q); S['location_D1_pooled'][k][q] = [float(np.median(paired(L, t, a, b, q))) for t in locs]
    for a, b in DEC:
        k = f'{a} - {b}'; S['decomposition'][k] = {}
        for q in QX:
            d1 = [float(np.median(paired(L, t, a, b, q))) for t in locs]
            S['decomposition'][k][q] = {'mean': float(np.mean(d1)), 'n_positive': int(sum(v > 0 for v in d1))}
    if LM:
        S['zero_gradient'] = {t: L[t]['zero_gradient'] for t in locs}
    S['shapley_equivalence'] = r5_margins()
    json.dump(S, open(REV / 'additional_summary.json', 'w'), indent=1)
    if LM:
        figure11(S, L)
    print('wrote', REV / 'additional_summary.json')


if __name__ == '__main__':
    main()
