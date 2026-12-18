"""Figures of the manuscript and of the supplementary material, drawn from result files only (600 dpi PNG)."""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
RES, FIG = ROOT / 'results', ROOT / 'figures'
import motif_extractor as mx

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
                     'axes.titlelocation': 'left', 'font.family': 'DejaVu Sans', 'lines.linewidth': 1.0, 'xtick.direction': 'out', 'ytick.direction': 'out'})
C = {'KS': '#4D4D4D', 'NITE': '#0072B2', 'NITE, mu = 0.1': '#D55E00', 'full': '#009E73', 'st': '#0072B2', 'm8': '#CC79A7', 'ctrl': '#8C8C8C', 'alarm': '#B2182B', 'fb': '#E69F00'}
MOTIF_COL = ['#FFFFFF', '#D55E00', '#0072B2', '#F0E442', '#CC79A7', '#009E73', '#000000', '#56B4E9', '#E69F00']
SHORT = {'No tensor': 'No tensor', 'Isotropic': 'Isotropic', 'Constant anisotropic': 'Constant anisotropic', 'Random tensor': 'Random', 'Structure tensor': 'Structure tensor', 'Original M8': 'Single-scale M8', 'Multiscale motif': 'Multiscale',
         'Graph-based motif': 'Graph-coupled', 'Adaptive motif': 'Adaptive', 'Full single-scale': 'Full, one scale', 'Full proposed': 'Full proposed', 'Shuffled full': 'Full, shuffled',
         'Phase-randomised full': 'Full, phase-randomised', 'Full + dynamic feedback': 'Full + feedback'}
ORDER = list(SHORT)


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def load(name):
    return json.load(open(RES / name))


def save(fig, name):
    FIG.mkdir(exist_ok=True); fig.savefig(FIG / name); return fig


def orientation_field(ax, A, step=3, color='k'):
    axx, axy, ayy = A; phi = 0.5 * np.arctan2(2 * axy, axx - ayy); an = 2 * np.sqrt(((axx - ayy) / 2) ** 2 + axy ** 2)
    n = axx.shape[0]; yy, xx = np.mgrid[0:n:step, 0:n:step]; s = an[::step, ::step] / an.max() * step * 0.9
    dx, dy = s * np.cos(phi[::step, ::step]), s * np.sin(phi[::step, ::step])
    ax.imshow(axx + ayy, cmap='Greys', origin='upper', alpha=0.55)
    for x0, y0, a, b in zip(xx.ravel(), yy.ravel(), dx.ravel(), dy.ravel()):
        ax.plot([x0 - a / 2, x0 + a / 2], [y0 - b / 2, y0 + b / 2], color=color, lw=0.5)
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- Figure 1: architecture
def fig1_architecture():
    mp = np.load(RES / 'explain_maps.npz'); fig = plt.figure(figsize=(7.2, 4.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis('off')
    boxes = [(2, 34, 16, 22, '#DCEAF7', '1  Observation', 'real astronomical image\n128 × 128 region'), (22, 34, 16, 22, '#FBE3D6', '2  Motifs, 3 scales', '8 families × 3 scales\npersistence, curvature,\nconsistency, entropy'),
             (42, 34, 16, 22, '#E2F0D9', '3  Motif graph', '24 nodes, 5 relations\nheat kernel exp(τG)\ncentrality'), (62, 34, 16, 22, '#FFF2CC', '4  PSD tensor', 'A = κ G₁ ∗ Σ wᵢ m̃ᵢ Tᵢ\ntrace-matched'),
             (82, 34, 16, 22, '#E4DFEC', '5  NITE-Ω', 'uₜ = −Δu − Δ²u − ½|∇u|²\n+ γ∇·(A∇u) − μu − ηu³')]
    for x, y, w, h, col, t, s in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=col, ec='#404040', lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, t, ha='center', va='top', fontsize=8, fontweight='bold'); ax.text(x + w / 2, y + 1.2, s, ha='center', va='bottom', fontsize=6.3, linespacing=1.25)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.add_patch(FancyArrowPatch((x, 45), (x + 2.8, 45), arrowstyle='-|>', mutation_scale=9, color='#404040', lw=1.0))
    from matplotlib.colors import ListedColormap
    ins = [(4.5, 40.2, lambda a: a.imshow(mp['roi'], cmap='inferno')), (24.5, 40.2, lambda a: a.imshow(mp['lab'][0], cmap=ListedColormap(MOTIF_COL), vmin=0, vmax=8, interpolation='nearest')),
           (44.5, 40.2, None), (64.5, 40.2, lambda a: orientation_field(a, tuple(mp['tensors'][5]), 4)), (84.5, 40.2, lambda a: a.imshow(mp['snaps'][-1], cmap='RdBu_r'))]
    g = load('explain.json')['graph']; W = np.array(g['W'])
    for x, y, f in ins:
        a = fig.add_axes([x / 100, y / 60, 0.11, 0.11 * 7.2 / 4.3]); a.set_xticks([]); a.set_yticks([])
        if f is None:
            n = len(W); th = np.linspace(0, 2 * np.pi, n, endpoint=False); px, py = np.cos(th), np.sin(th); cen = np.array(g['centrality'])
            for i in range(n):
                for j in range(i + 1, n):
                    if W[i, j] > 0.25:
                        a.plot([px[i], px[j]], [py[i], py[j]], color='#555555', lw=2.2 * W[i, j], alpha=0.5)
            a.scatter(px, py, s=6 + 30 * cen, c=[MOTIF_COL[1 + i % 8] for i in range(n)], edgecolors='k', linewidths=0.3, zorder=3); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25); a.axis('off')
        else:
            f(a)
    low = [(2, 5, 30, 20, '#F2F2F2', 'Numerical verification', f"{load('manuscript_values.json')['validation']['n_tests']} tests fixed beforehand\nexact Hermitian symmetry, Parseval,\nmean, energy, manufactured solution\nthree independent integrators, t = 5000"),
           (35, 5, 30, 20, '#F2F2F2', 'Controlled comparison', '14 configurations, 30 paired seeds\ntwo initial states, common reference\nleave-one-out, matched deletions\neleven independent regions'),
           (68, 5, 30, 20, '#F2F2F2', 'Secondary analyses', 'CCI-Ω against IAAFT surrogates\npersistent homology and transitions\nraw bits before conditioning')]
    for x, y, w, h, col, t, s in low:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=col, ec='#7F7F7F', lw=0.6))
        ax.text(x + w / 2, y + h - 1.6, t, ha='center', va='top', fontsize=8, fontweight='bold'); ax.text(x + w / 2, y + h / 2 - 2.2, s, ha='center', va='center', fontsize=6.3, linespacing=1.35)
    for x in (17, 50, 83):
        ax.add_patch(FancyArrowPatch((90, 33.2), (x, 26), arrowstyle='-|>', mutation_scale=8, color='#7F7F7F', lw=0.7, connectionstyle='arc3,rad=0.0'))
    return save(fig, 'Figure1.png')


# ---------------------------------------------------------------- Figure 2: Hermitian symmetry
def fig2_symmetry():
    d = np.load(RES / 'pitfall_series.npz'); fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0)); names = ['KS', 'NITE', 'NITE, mu = 0.1']
    lab = {'KS': 'KS', 'NITE': 'NITE', 'NITE, mu = 0.1': 'NITE, μ = 0.1'}
    for n in names:
        s = d[f'{n}|unprotected']; r = float(d[f'{n}|rate'][0]); ok = s[:, 1] > 0
        ax[0, 0].semilogy(s[ok, 0], s[ok, 1], color=C[n], label=f'{lab[n]} (σ = {r:.3f})')
        i = np.argmax(s[:, 1] > 1e2); t = s[i:, 0]; ax[0, 0].semilogy(t, s[i, 1] * np.exp(r * (t - t[0])), color=C[n], ls=':', lw=0.8)
        ax[0, 1].semilogy(s[:, 0], s[:, 2], color=C[n], label=f'{lab[n]}, Fourier sum'); ax[0, 1].semilogy(s[:, 0], s[:, 3], color=C[n], ls='--', lw=0.8)
        ax[1, 0].plot(s[:, 0], s[:, 4], color=C[n], lw=0.8); ax[1, 0].plot([s[-1, 0]], [s[-1, 4]], marker='x', color=C['alarm'], ms=5)
    ax[0, 0].set_ylabel('anti-Hermitian part on $k_x$ = 0'); ax[0, 0].set_xlabel('t'); ax[0, 0].legend(loc='lower right'); ax[0, 0].set_title('The invisible part grows at the linear rate σ')
    ax[0, 1].axhline(1e-8, color=C['alarm'], lw=0.7); ax[0, 1].text(880, 2.5e-8, 'collapse threshold', color=C['alarm'], ha='right', fontsize=7)
    ax[0, 1].set_ylabel('energy share above |k| = 2'); ax[0, 1].set_xlabel('t'); ax[0, 1].set_title('Fourier-space share (solid) falls; physical share (dashed) does not'); ax[0, 1].set_ylim(1e-30, 1e-1)
    ax[1, 0].set_xlabel('t'); ax[1, 0].set_ylabel('physical energy E'); ax[1, 0].set_title('Unprotected runs end in overflow (×)'); ax[1, 0].set_xlim(0, 900)
    z = np.load(RES / 'long_runs_series.npz', allow_pickle=True); nm = list(z['names']); sd = list(z['seeds'])
    for key, col, lb in (('KS', C['KS'], 'KS'), ('NITE (structure tensor)', C['NITE'], 'NITE'), ('NITE-Omega (M8, mu = 0.1)', C['NITE, mu = 0.1'], 'NITE-Ω, μ = 0.1'), ('Full proposed NITE', C['full'], 'Full proposed')):
        i = [j for j in range(len(nm)) if nm[j] == key and sd[j] == 1][0]; e = z['E'][i]; ax[1, 1].plot(np.arange(1, len(e) + 1)[::5], e[::5], color=col, lw=0.4, label=lb)
    ax[1, 1].set_xlabel('t'); ax[1, 1].set_ylabel('energy E'); ax[1, 1].set_title('With exact symmetry the runs stay bounded to t = 5000'); ax[1, 1].legend(ncol=2, loc='upper right'); ax[1, 1].set_ylim(0, 16)
    for a, s in zip(ax.ravel(), 'abcd'):
        letter(a, s)
    fig.tight_layout(); return save(fig, 'Figure4.png')


# ---------------------------------------------------------------- Figure 3: verification
def fig3_validation():
    v = {t['id']: t['metrics'] for t in load('validation.json')['tests']}; fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
    e = v['V11']['etdrk4_errors']; c = v['V11']['cnab2_errors']; x1 = np.array([float(k) for k in e]); y1 = np.array(list(e.values())); x2 = np.array([float(k) for k in c]); y2 = np.array(list(c.values()))
    ax[0, 0].loglog(x1, y1, 'o-', color=C['NITE'], ms=4, label=f"ETDRK4, order {v['V11']['etdrk4_order']:.2f}"); ax[0, 0].loglog(x2, y2, 's-', color=C['NITE, mu = 0.1'], ms=4, label=f"IMEX-CNAB2, order {v['V11']['cnab2_order']:.2f}")
    ax[0, 0].loglog(x1, y1[0] * (x1 / x1[0]) ** 4, ':', color='k', lw=0.7); ax[0, 0].loglog(x2, y2[0] * (x2 / x2[0]) ** 2, ':', color='k', lw=0.7)
    ax[0, 0].set_xlabel('time step Δt'); ax[0, 0].set_ylabel('relative L² error'); ax[0, 0].legend(); ax[0, 0].set_title('Manufactured solution: design orders are met')
    g = v['V10']['errors']; ax[0, 1].semilogy([int(k) for k in g], list(g.values()), 'o-', color=C['full'], ms=4); ax[0, 1].set_xlabel('grid points per side N'); ax[0, 1].set_ylabel('relative L² error'); ax[0, 1].set_title('Error decays spectrally with resolution'); ax[0, 1].set_xticks([int(k) for k in g])
    a = v['V14a']; lab = ['ETDRK4\nKS', 'ETDRK4\nfull', 'CNAB2\nKS', 'CNAB2\nfull']; val = [a['KS']['etdrk4_vs_reference'], a['full']['etdrk4_vs_reference'], a['KS']['cnab2_vs_reference'], a['full']['cnab2_vs_reference']]
    ax[1, 0].scatter(range(4), val, color=[C['NITE'], C['NITE'], C['NITE, mu = 0.1'], C['NITE, mu = 0.1']], s=22, zorder=3); ax[1, 0].vlines(range(4), 1e-13, val, color='#B0B0B0', lw=0.8); ax[1, 0].set_yscale('log'); ax[1, 0].set_xticks(range(4)); ax[1, 0].set_xticklabels(lab)
    ax[1, 0].axhline(1e-6, color=C['NITE'], ls='--', lw=0.6); ax[1, 0].axhline(1e-3, color=C['NITE, mu = 0.1'], ls='--', lw=0.6); ax[1, 0].set_ylabel('difference from FFT-free reference'); ax[1, 0].set_title('Integrators against the reference (T = 10)'); ax[1, 0].set_ylim(1e-13, 1e-2); ax[1, 0].set_xlim(-0.5, 3.5)
    b = v['V08']; keys = ['ST', 'M8', 'MS', 'GR', 'AD', 'FULL']; nm = ['Structure\ntensor', 'M8', 'Multi-\nscale', 'Graph-\ncoupled', 'Adaptive', 'Full\nproposed']
    for i, k in enumerate(keys):
        ax[1, 1].plot([i, i], [b[k]['lower'], b[k]['upper']], color='#B0B0B0', lw=3, solid_capstyle='butt'); ax[1, 1].plot(i, b[k]['lambda_max'], 'o', color=C['full'], ms=4)
    ax[1, 1].set_xticks(range(6)); ax[1, 1].set_xticklabels(nm, fontsize=6.5); ax[1, 1].set_ylabel('leading linear growth rate'); ax[1, 1].set_title('Leading rate (dots) inside the bounds (bars)'); ax[1, 1].set_ylim(0, 0.27); ax[1, 1].set_xlim(-0.5, 5.5)
    for a_, s in zip(ax.ravel(), 'abcd'):
        letter(a_, s, dx=-0.2)
    fig.tight_layout(); return save(fig, 'Figure3.png')


# ---------------------------------------------------------------- Figure 4: observation, motifs, graph, tensors
def fig4_motifs():
    from matplotlib.colors import ListedColormap
    mp = np.load(RES / 'explain_maps.npz'); g = load('explain.json')['graph']; fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9)); cm = ListedColormap(MOTIF_COL)
    ax[0, 0].imshow(mp['roi'], cmap='inferno'); ax[0, 0].set_title('Observation')
    for i, s in enumerate((1, 2, 4)):
        ax[0, 1 + i].imshow(mp['lab'][i], cmap=cm, vmin=0, vmax=8, interpolation='nearest'); ax[0, 1 + i].set_title(f'Labels, scale {s}')
    for a in ax[0]:
        a.set_xticks([]); a.set_yticks([])
    handles = [plt.Line2D([], [], marker='s', ls='', color=MOTIF_COL[i], markeredgecolor='k', markeredgewidth=0.3, ms=5, label=mx.MOTIFS[i]) for i in range(1, 9)]
    fig.legend(handles=handles, loc='upper center', ncol=8, bbox_to_anchor=(0.5, 1.045), handletextpad=0.2, columnspacing=0.9)
    F = np.array(g['family_matrix']); im = ax[1, 0].imshow(F, cmap='viridis'); ax[1, 0].set_xticks(range(8)); ax[1, 0].set_yticks(range(8)); ax[1, 0].set_xticklabels(mx.FAMILIES, rotation=90, fontsize=6); ax[1, 0].set_yticklabels(mx.FAMILIES, fontsize=6)
    ax[1, 0].set_title('Family weights'); plt.colorbar(im, ax=ax[1, 0], fraction=0.046, pad=0.03)
    im = ax[1, 1].imshow(mp['weights'].mean(0), cmap='magma', vmin=0); ax[1, 1].set_title('Adaptive weight'); ax[1, 1].set_xticks([]); ax[1, 1].set_yticks([]); plt.colorbar(im, ax=ax[1, 1], fraction=0.046, pad=0.03)
    orientation_field(ax[1, 2], tuple(mp['tensors'][0])); ax[1, 2].set_title('Structure tensor')
    orientation_field(ax[1, 3], tuple(mp['tensors'][5])); ax[1, 3].set_title('Full tensor')
    for a, s in zip(ax.ravel(), 'abcdefgh'):
        letter(a, s, dx=-0.16, dy=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); return save(fig, 'Figure2.png')


# ---------------------------------------------------------------- Figure 5: long-time dynamics
def fig5_dynamics():
    z = np.load(RES / 'long_runs_series.npz', allow_pickle=True); nm = list(z['names']); sd = list(z['seeds']); fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2))
    sel = [('KS', C['KS'], 'KS'), ('NITE (structure tensor)', C['NITE'], 'NITE, structure tensor'), ('Full proposed NITE', C['full'], 'Full proposed'), ('NITE-Omega (M8, mu = 0.1)', C['NITE, mu = 0.1'], 'NITE-Ω, μ = 0.1'),
           ('NITE + cubic saturation (eta = 0.1)', C['alarm'], 'NITE, η = 0.1')]
    for key, col, lb in sel:
        idx = [j for j in range(len(nm)) if nm[j] == key]; lam = z['lam'][idx]; w = 250; cs = np.cumsum(np.concatenate([np.zeros((len(idx), 1)), lam], axis=1), axis=1); sl = (cs[:, w:] - cs[:, :-w]) / w
        t = np.arange(w, lam.shape[1] + 1); ax[0, 0].plot(t[::10], sl.mean(0)[::10], color=col, label=lb); ax[0, 0].fill_between(t[::10], sl.min(0)[::10], sl.max(0)[::10], color=col, alpha=0.18, lw=0)
    ax[0, 0].axhline(0, color='k', lw=0.5); ax[0, 0].set_xlabel('t'); ax[0, 0].set_ylabel('largest exponent, 250-unit window'); ax[0, 0].set_title('Largest exponent in 250-unit windows'); ax[0, 0].legend(fontsize=6, ncol=2, loc='center', bbox_to_anchor=(0.55, 0.27), columnspacing=1.0, handlelength=1.4, labelspacing=0.25)
    for r in load('lyapunov_spectrum.json'):
        col = {'KS': C['KS'], 'NITE (structure tensor)': C['NITE'], 'NITE-Omega (M8, mu = 0.1)': C['NITE, mu = 0.1'], 'Full proposed NITE': C['full']}[r['name']]
        ax[0, 1].plot(np.arange(1, len(r['spectrum']) + 1), r['spectrum'], color=col, marker='.', ms=2.5, lw=0.6, label=f"{r['name'].split(' (')[0].replace(' NITE', '')}: $D_{{KY}}$ = {r['kaplan_yorke']:.1f}")
    ax[0, 1].axhline(0, color='k', lw=0.5); ax[0, 1].set_xlabel('index i'); ax[0, 1].set_ylabel('Lyapunov exponent $λ_i$'); ax[0, 1].set_title('Lyapunov spectrum (64 exponents)'); ax[0, 1].legend(fontsize=6.5)
    st = load('stabilisers.json'); names = list(dict.fromkeys(r['name'] for r in st)); rc = {'chaotic (finite-time)': C['NITE'], 'stationary': C['alarm'], 'regular': C['fb'], 'undetermined': '#8C8C8C', 'non-finite': 'k'}
    for i, n in enumerate(names):
        g = [r for r in st if r['name'] == n]; rng = np.random.default_rng(i)
        ax[1, 0].scatter([r['lam_100_1000'] for r in g], i + rng.uniform(-0.25, 0.25, len(g)), s=7, c=[rc[r['regime']] for r in g], linewidths=0)
    ax[1, 0].set_yticks(range(len(names))); ax[1, 0].set_yticklabels([n.replace('NITE + ', '+ ').replace('linear damping', 'damping').replace('low-wavenumber damping (0.3 on |k| < 0.5)', 'low-k damping').replace('energy feedback (kappa = 0.5, E0 = 2)', 'energy feedback').replace('mu', 'μ').replace('eta', 'η') for n in names], fontsize=6)
    ax[1, 0].axvline(0, color='k', lw=0.5); ax[1, 0].invert_yaxis(); ax[1, 0].set_xlabel('largest exponent, t = 100–1000'); ax[1, 0].set_title('Largest exponent under stabilisers (10 seeds)')
    ax[1, 0].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, ms=3.5, label=k.split(' (')[0]) for k, c in rc.items() if k != 'non-finite'], fontsize=6.3, loc='lower right')
    bc = load('bound_check.json')
    for amp, mk in ((0.1, 'o'), (5.0, '^')):
        g = [r for r in bc if r['initial_amplitude'] == amp]; ax[1, 1].loglog([r['eta'] for r in g], [r['E_max_after_100'] for r in g], mk, color=C['NITE'], ms=4, label=f'initial amplitude {amp}')
    g = [r for r in bc if r['initial_amplitude'] == 0.1 and np.isfinite(r['bound'])]; ax[1, 1].loglog([r['eta'] for r in g], [r['bound'] for r in g], '-', color=C['alarm'], label='bound of Proposition 5')
    ax[1, 1].axvline(g[0]['threshold'], color='k', ls=':', lw=0.7); ax[1, 1].text(g[0]['threshold'] * 1.08, ax[1, 1].get_ylim()[0] * 1.6, 'η = λ²/(64b)', fontsize=6.5)
    ax[1, 1].set_xlabel('cubic coefficient η'); ax[1, 1].set_ylabel('largest energy, t = 100–400'); ax[1, 1].set_title('Energy stays below the absorbing bound'); ax[1, 1].legend(fontsize=6.3, loc='upper right')
    for a, s in zip(ax.ravel(), 'abcd'):
        letter(a, s, dx=-0.2)
    fig.tight_layout(); return save(fig, 'Figure5.png')


# ---------------------------------------------------------------- Figure 6: tensor study
def fig6_tensors():
    ts = load('tensor_study.json'); V = load('manuscript_values.json'); fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1]); y = np.arange(len(ORDER))
    col = [C['ctrl'], C['ctrl'], C['ctrl'], C['ctrl'], C['st'], C['m8'], C['full'], C['full'], C['full'], C['full'], C['full'], C['ctrl'], C['ctrl'], C['fb']]
    for j, (key, ic, title) in enumerate((('Qobs', 'obs', 'Observed initial state'), ('Qobs', 'rand', 'Random initial state'), ('lam', 'obs', 'Largest exponent'))):
        ax = fig.add_subplot(gs[0, j])
        for i, n in enumerate(ORDER):
            x = np.array([r[key] for r in ts if r['name'] == n and r['ic'] == ic]); rng = np.random.default_rng(i)
            ax.scatter(x, i + rng.uniform(-0.28, 0.28, len(x)), s=3, color=col[i], alpha=0.55, linewidths=0); ax.plot([np.median(x)] * 2, [i - 0.38, i + 0.38], color='k', lw=1.1)
        ax.axvline(0, color='k', lw=0.4, ls=':'); ax.set_yticks(y); ax.set_yticklabels([SHORT[n] for n in ORDER] if j == 0 else [], fontsize=6.5); ax.invert_yaxis(); ax.set_title(title, fontsize=7.5); letter(ax, 'abc'[j], dx=-0.16 if j else -0.75)
        ax.set_xlabel({'Qobs': '$Q_{obs}$', 'lam': '$λ_1$'}[key])
    ax = fig.add_subplot(gs[1, :2]); rows = V['regions']['rows']; yy = np.arange(len(rows))
    for k, colr, off, lb in (('st_minus_none', C['st'], -0.2, 'structure tensor − no tensor'), ('full_minus_none', C['full'], 0.0, 'full proposed − no tensor'), ('m8_minus_none', C['m8'], 0.2, 'single-scale M8 − no tensor')):
        ax.errorbar([r[k]['median_diff'] for r in rows], yy + off, xerr=[[r[k]['median_diff'] - r[k]['ci_lo'] for r in rows], [r[k]['ci_hi'] - r[k]['median_diff'] for r in rows]], fmt='o', ms=3, color=colr, lw=0.8, label=lb)
    ax.axvline(0, color='k', lw=0.5); ax.set_yticks(yy); ax.set_yticklabels([f"{r['obs'].split(' (')[0].replace(' star-forming region', '')}, {r['region']}" for r in rows], fontsize=6.3); ax.invert_yaxis()
    ax.set_xlabel('paired difference of $Q_{obs}$ (median, bootstrap 95% CI; 10 seeds)'); ax.set_title('Development region and eleven test regions'); ax.legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, columnspacing=1.2); letter(ax, 'd', dx=-0.33)
    ax = fig.add_subplot(gs[1, 2]); an = V['anisotropy']; names = [n for n in ORDER if n != 'Full + dynamic feedback']; xa = np.array([an['alpha'][n] for n in names])
    for ic, mk, lb in (('obs', 'o', 'observed'), ('rand', 's', 'random')):
        ya = np.array([V['tensor'][ic]['mean']['Qobs'][n] for n in names]); f = an['fit'][ic]
        ax.scatter(xa, ya, s=14, marker=mk, c=[col[ORDER.index(n)] for n in names], edgecolors='k', linewidths=0.3, label=f"{lb} initial state, R² = {f['r2']:.2f}")
        xs = np.array([xa.min(), xa.max()]); ax.plot(xs, f['intercept'] + f['slope'] * xs, color='k', lw=0.6, ls='-' if ic == 'obs' else '--')
    if 'product' in V:
        P = V['product']; ax.scatter([P['alpha']] * 2, [P['obs']['mean'], P['rand']['mean']], s=42, marker='*', facecolors='none', edgecolors=C['alarm'], linewidths=0.8, label='product weights (exploratory)', zorder=4)
    ax.set_xlabel('aligned anisotropy α of the tensor'); ax.set_ylabel('mean $Q_{obs}$'); ax.set_title('Alignment against α'); ax.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=1); letter(ax, 'e', dx=-0.3)
    fig.tight_layout(); return save(fig, 'Figure6.png')


# ---------------------------------------------------------------- Figure 7: explanations
def fig7_explain():
    mp = np.load(RES / 'explain_maps.npz'); V = load('manuscript_values.json'); ex = load('explain.json'); fig = plt.figure(figsize=(7.2, 6.6), constrained_layout=True)
    g0 = fig.add_gridspec(3, 1, height_ratios=[0.62, 1, 1]); top = g0[0].subgridspec(1, 4); mid = g0[1].subgridspec(1, 2); bot = g0[2].subgridspec(1, 2); show = [0, 1, 6, 7]; axs = []
    for j, i in enumerate(show):
        ax = fig.add_subplot(top[0, j]); im = ax.imshow(mp['share'][i], cmap='magma', vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(mx.FAMILIES[i]); axs.append(ax)
        if j == 0:
            letter(ax, 'a', dx=-0.3, dy=1.02)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label('share of tensor trace', fontsize=7)
    ax = fig.add_subplot(mid[0, 0]); fam = mx.FAMILIES; cols = ['Pixel share', 'Trace share', 'Linear rate', 'Dissipation', 'Leave-one-out', 'Deletion', 'dQ/dw', 'PRCC']
    M = np.array([[ex['pixel_share_base_scale'][f], ex['mean_trace_share'][f], -ex['linear_rate_contribution'][f], ex['dissipation_share'][f], V['ablation']['lomo'][f]['median_diff'],
                   -V['ablation']['deletion'].get(f, {'signed': np.nan})['signed'], V['sens']['local'][f]['slope'], V['sens']['prcc'][f]['Q']] for f in fam])
    Z = M / np.nanmax(np.abs(M), axis=0, keepdims=True); im = ax.imshow(Z, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto'); ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.5, rotation=35, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(8)); ax.set_yticklabels(fam, fontsize=6.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f'{M[i, j]:.2f}' if abs(M[i, j]) >= 0.095 else f'{M[i, j]:.3f}', ha='center', va='center', fontsize=5.3, color='w' if abs(Z[i, j]) > 0.6 else 'k')
    ax.set_title('Motif-to-dynamics matrix'); cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label('column-normalised value', fontsize=7); letter(ax, 'b', dx=-0.3)
    ax = fig.add_subplot(mid[0, 1]); dele = V['ablation']['deletion']; fs = list(dele); kinds = ['area', 'energy', 'orientation', 'coherence', 'connectivity']; mk = ['o', 's', '^', 'D', 'v']
    for i, f in enumerate(fs):
        ax.errorbar(dele[f]['signed'], i, xerr=[[dele[f]['signed'] - dele[f]['ci_lo']], [dele[f]['ci_hi'] - dele[f]['signed']]], fmt='*', color=C['alarm'], ms=8, lw=0.8, zorder=3)
        for k, m in zip(kinds, mk):
            c = dele[f]['controls'][k]; ax.plot(c['median'], i + 0.13 * (kinds.index(k) - 2), m, ms=3.5, color=C['ctrl'], mfc=C['ctrl'] if c['P_holm'] < 0.05 else 'none')
    ax.axvline(0, color='k', lw=0.5); ax.set_yticks(range(len(fs))); ax.set_yticklabels([f"{f} ({dele[f]['pixels']} px)" for f in fs], fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel('change of $Q_{obs}$ after deletion'); ax.set_title('Family deletion and matched controls')
    ax.legend(handles=[plt.Line2D([], [], marker='*', ls='', color=C['alarm'], ms=7, label='family (95% CI)')] + [plt.Line2D([], [], marker=m, ls='', color=C['ctrl'], mfc='none', ms=3.5, label=f'{k}-matched') for k, m in zip(kinds, mk)],
              fontsize=6, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=3, columnspacing=1.0, handletextpad=0.3)
    letter(ax, 'c', dx=-0.42)
    tr = load('transfer_spectra.json')
    for j, (name, tt) in enumerate((('No tensor', 'Shell budget without tensor'), ('Full proposed', 'Shell budget with the full tensor'))):
        ax = fig.add_subplot(bot[0, j]); d = tr[name]; k = np.array(d['k'])
        ax.plot(k, d['linear'], 'o-', ms=2.5, color=C['NITE'], label='linear terms (a k² − b k⁴)'); ax.plot(k, d['nonlinear'], 's--', ms=2.5, color=C['alarm'], label='quadratic nonlinearity')
        if name != 'No tensor':
            ax.plot(k, d['tensor'], '^:', ms=2.5, color=C['full'], label='tensor term')
        ax.axhline(0, color='k', lw=0.5); ax.axvline(1.0, color='k', ls=':', lw=0.6); ax.set_xlim(0, 2.6); ax.set_xlabel('wavenumber |k|'); ax.set_ylabel('contribution to dE/dt'); ax.set_title(tt); ax.legend(fontsize=6.3, loc='lower right'); letter(ax, 'de'[j], dx=-0.2)
    return save(fig, 'Figure7.png')


# ---------------------------------------------------------------- Figure 8: CCI and bits
def fig8_attribution():
    V = load('manuscript_values.json'); S = V['shapley']['regions']; dv = S[0]; pl = dv['players']; n = len(pl); lm = load('local_maps.json'); mp = np.load(RES / 'local_maps.npz')
    fig = plt.figure(figsize=(7.2, 7.0), constrained_layout=True); g0 = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.95]); top = g0[0].subgridspec(1, 2); mid = g0[1].subgridspec(1, 2, width_ratios=[1, 1.15]); bot = g0[2].subgridspec(1, 3, width_ratios=[1, 1, 1.1])
    # a: Shapley values in the development region against the linear-response prediction
    ax = fig.add_subplot(top[0, 0]); y = np.arange(n)
    for i, f in enumerate(pl):
        q = dv['phi'][f]; ax.errorbar(q['mean'], i, xerr=[[q['mean'] - q['ci_lo']], [q['ci_hi'] - q['mean']]], fmt='o', ms=4, color=C['full'], lw=0.9, zorder=3)
        ax.plot(q['predicted'], i, 'D', ms=4.5, mfc='none', mec='k', mew=0.8, zorder=2)
    ax.axvline(0, color='k', lw=0.5); ax.set_yticks(y); ax.set_yticklabels(pl); ax.invert_yaxis(); ax.set_xlabel('contribution to $Q_{obs}$'); ax.set_title('Shapley values, development region')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=C['full'], ms=4, label='Shapley value (95% CI)'), plt.Line2D([], [], marker='D', ls='', mfc='none', mec='k', ms=4.5, label='k α of the family part')], fontsize=6.3, loc='lower right')
    letter(ax, 'a', dx=-0.3)
    # b: the same in four regions
    ax = fig.add_subplot(top[0, 1]); mk = ['o', 's', '^', 'D']; cl = [C['full'], C['NITE'], C['NITE, mu = 0.1'], C['m8']]
    for j, r in enumerate(S):
        fam = [f for f in pl if f in r['phi']]; lab = r['obs'].split(' (')[0].replace(' star-forming region', '').replace(' Nebula', '') + ', ' + r['region']
        ax.errorbar([r['phi'][f]['mean'] for f in fam], [pl.index(f) + 0.18 * (j - 1.5) for f in fam], xerr=[[r['phi'][f]['mean'] - r['phi'][f]['ci_lo'] for f in fam], [r['phi'][f]['ci_hi'] - r['phi'][f]['mean'] for f in fam]],
                    fmt=mk[j % 4], ms=3.2, color=cl[j % 4], lw=0.7, label=lab)
    ax.axvline(0, color='k', lw=0.5); ax.set_yticks(y); ax.set_yticklabels([]); ax.invert_yaxis(); ax.set_xlabel('Shapley value of $Q_{obs}$'); ax.set_title('Four regions of three observations'); ax.legend(fontsize=6, loc='lower right'); letter(ax, 'b', dx=-0.08)
    # c: coalition value against the aligned anisotropy of the coalition tensor
    ax = fig.add_subplot(mid[0, 0]); xa = np.array(dv['coalition_alpha']); ya = np.array(dv['coalition_value']); sz = np.array([bin(m).count('1') for m in range(len(xa))])
    sc = ax.scatter(xa, ya, s=10, c=sz, cmap='viridis', edgecolors='k', linewidths=0.25); xs = np.array([xa.min(), xa.max()]); pf = np.polyfit(xa, ya, 1); ax.plot(xs, np.polyval(pf, xs), 'k-', lw=0.7)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label('families in the coalition', fontsize=7)
    ax.set_xlabel('aligned anisotropy α of the coalition tensor'); ax.set_ylabel('mean $Q_{obs}$'); ax.set_title(f"All {len(xa)} coalitions (R² = {dv['alpha_r2']:.2f})"); letter(ax, 'c', dx=-0.24)
    # d: interaction matrix on the scale of the main effects
    ax = fig.add_subplot(mid[0, 1]); M = np.array(dv['I_matrix']); np.fill_diagonal(M, [dv['phi'][f]['mean'] for f in pl]); vm = np.abs(M).max()
    im = ax.imshow(M, cmap='RdBu_r', vmin=-vm, vmax=vm); ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(pl, rotation=35, ha='right', rotation_mode='anchor', fontsize=6.5); ax.set_yticklabels(pl, fontsize=6.5)
    for a in range(n):
        for b in range(n):
            sig = a != b and dv['interaction'].get(f'{pl[min(a, b)]}|{pl[max(a, b)]}', {'P_holm': 1})['P_holm'] < 0.05
            ax.text(b, a, f'{1000 * M[a, b]:+.0f}'.replace('-', '−') + ('*' if sig else ''), ha='center', va='center', fontsize=6.5, color='w' if abs(M[a, b]) > 0.6 * vm else 'k')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label('$Q_{obs}$', fontsize=7); ax.set_title('Shapley values (diagonal) and interactions, × 10⁻³'); letter(ax, 'd', dx=-0.34)
    # e, f: local maps for the full tensor
    a_map = mp['Full_proposed__tensor']; q_map = mp['Full_proposed']
    for j, (Z, tt, lb) in enumerate(((a_map, 'Tensor: local aligned anisotropy', 'e'), (q_map, 'Field: local alignment', 'f'))):
        ax = fig.add_subplot(bot[0, j]); v = np.quantile(np.abs(Z), 0.99); im = ax.imshow(Z, cmap='RdBu_r', vmin=-v, vmax=v); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tt); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); letter(ax, lb, dx=-0.12)
    # g: correlation against the smoothing of the tensor map
    ax = fig.add_subplot(bot[0, 2])
    for nm, col, mkr in (('Full proposed', C['full'], 'o'), ('Structure tensor', C['st'], 's')):
        st = lm[nm]['by_sigma']; sg = [float(k) for k in st]; ax.plot(sg, [st[k]['r_mean_map'] for k in st], mkr + '-', ms=3.5, color=col, label=SHORT.get(nm, nm))
        ax.plot(sg, [st[k]['null_abs_95'] for k in st], ':', color=col, lw=0.8)
    ax.plot([], [], 'k:', lw=0.8, label='95th percentile, shifted maps'); ax.axhline(0, color='k', lw=0.5); ax.set_xlabel('smoothing of the tensor map (grid points)'); ax.set_ylabel('correlation r'); ax.set_ylim(-0.03, 0.9); ax.set_title('Tensor map against field map')
    ax.legend(fontsize=6, loc='best'); letter(ax, 'g', dx=-0.3)
    return save(fig, 'Figure8.png')


def fig9_gating_robustness():
    V = load('manuscript_values.json'); fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True); g0 = fig.add_gridspec(2, 1, height_ratios=[1.15, 1]); top = g0[0].subgridspec(1, 3, width_ratios=[1.35, 1, 1]); bot = g0[1].subgridspec(1, 2, width_ratios=[1.7, 1])
    names = [('Full proposed - Structure tensor', 'Full − ST'), ('Full, product weights - Structure tensor', 'Product − ST'), ('Aligned motif - Structure tensor', 'Aligned motif − ST'), ('Concentrated ST - Structure tensor', 'Concentrated ST − ST'),
             ('Coherence-weighted ST - Structure tensor', 'Coherence − ST'), ('Hybrid - Structure tensor', 'Hybrid − ST'), ('Aligned motif (RMS-matched) - Structure tensor', 'Aligned motif (RMS) − ST'),
             ('Hybrid (RMS-matched) - Structure tensor', 'Hybrid (RMS) − ST'), ('Aligned motif - Concentrated ST', 'Aligned motif − concentrated ST')]
    rng = np.random.default_rng(3)
    for j, (key, tt) in enumerate((('Qobs', 'Smoothed orientation, $Q_{obs}$'), ('Qraw', 'Unsmoothed gradient, $Q_{raw}$'))):
        ax = fig.add_subplot(top[0, j]); CT = V['contrasts'][key]
        for i, (k, lb) in enumerate(names):
            c = CT[k]; med = np.array(list(c['region_medians'].values())); tg = list(c['region_medians'])
            col = [C['alarm'] if t.startswith('Crab') else (C['fb'] if t.startswith('Horsehead') else C['NITE']) for t in tg]
            jit = i + rng.uniform(-0.22, 0.22, len(med))
            for pre, mk_ in (('Crab', 'o'), ('Horsehead', 's'), ('W5', '^')):
                sel = [q for q, t in enumerate(tg) if t.startswith(pre)]
                ax.scatter(med[sel], jit[sel], s=8, c=[col[q] for q in sel], alpha=0.8, linewidths=0, marker=mk_)
            ax.errorbar(c['hier']['mean'], i, xerr=[[c['hier']['mean'] - c['hier']['ci_lo']], [c['hier']['ci_hi'] - c['hier']['mean']]], fmt='|', ms=11, color='k', lw=1.0, capsize=2, zorder=4)
        ax.axvline(0, color='k', lw=0.5); ax.set_yticks(range(len(names))); ax.set_yticklabels([lb for _, lb in names] if j == 0 else [], fontsize=6.3); ax.invert_yaxis(); ax.axhline(len(names) - 1.5, color='#B0B0B0', lw=0.5)
        ax.set_xlabel('median paired difference\nwithin each region ($D_1$)'); ax.set_title(tt); letter(ax, 'ab'[j], dx=-0.95 if j == 0 else -0.2)
        if j == 0:
            ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=C['alarm'], ms=3, label='Crab'), plt.Line2D([], [], marker='s', ls='', color=C['fb'], ms=3, label='Horsehead'), plt.Line2D([], [], marker='^', ls='', color=C['NITE'], ms=3, label='W5'),
                               plt.Line2D([], [], marker='|', ls='-', color='k', ms=8, label='mean, 95% CI')], fontsize=5.8, loc='upper center', bbox_to_anchor=(0.2, -0.3), ncol=4, columnspacing=0.8, handletextpad=0.2)
    ax = fig.add_subplot(top[0, 2]); lw_ = V['aligned']['law_regions']; f = V['anisotropy']['fit']['rand']; xa, ya = np.array(lw_['alpha']), np.array(lw_['Q'])
    ax.scatter(f['intercept'] + f['slope'] * xa, ya, s=8, color=C['full'], edgecolors='k', linewidths=0.2); lim = [min(0, ya.min()), max(ya.max(), (f['intercept'] + f['slope'] * xa).max()) * 1.05]; ax.plot(lim, lim, 'k--', lw=0.6)
    ax.set_xlabel('$Q_{obs}$ predicted from α'); ax.set_ylabel('measured $Q_{obs}$'); ax.set_title('Linear law, six new tensors'); letter(ax, 'c', dx=-0.3)
    # d: resolution, domain and parameters
    ax = fig.add_subplot(bot[0, 0]); X = V['resolution']['configs']; cf = list(X); xx = np.arange(len(cf))
    tick = lambda c: c.replace('N = ', 'N ').replace(', L = ', '\nL ').replace('lambda', 'λ').replace(' × ', '\n× ')
    for nm, col, mkr, off in (('Structure tensor', C['st'], 's', -0.12), ('Full proposed', C['full'], 'o', 0.0), ('No tensor', C['ctrl'], '^', 0.12)):
        ax.errorbar(xx + off, [X[c][nm]['Q'] for c in cf], yerr=[X[c][nm]['Q_sd'] for c in cf], fmt=mkr, ms=3.5, color=col, lw=0.8, label=SHORT.get(nm, nm))
    ax.axhline(0, color='k', lw=0.5); ax.axvline(3.5, color='#B0B0B0', lw=0.5); ax.set_xticks(xx); ax.set_xticklabels([tick(c) for c in cf], fontsize=6.5); ax.set_ylim(-0.03, 0.15); ax.set_ylabel('$Q_{obs}$ (mean ± SD over seeds)')
    ax.set_title('Resolution, domain and equation parameters'); ax.legend(fontsize=6.3, ncol=3, loc='upper left'); letter(ax, 'd', dx=-0.12)
    ax = fig.add_subplot(bot[0, 1]); rf = [r for r in V['resolution']['refinement'] if r['rel_L2_error'] > 0]
    ax.semilogy([r['N'] for r in rf], [r['rel_L2_error'] for r in rf], 'o-', ms=4, color=C['NITE']); ax.set_xticks([r['N'] for r in rf]); ax.set_xlabel('grid points per side'); ax.set_ylabel('relative L² error (T = 2)'); ax.set_title('Spatial refinement'); letter(ax, 'e', dx=-0.3)
    return save(fig, 'Figure9.png')


def fig10_fields():
    """Confirmation on the sixteen independent AllWISE fields: field medians of the paired contrasts for both outcomes."""
    V = load('manuscript_values.json'); F = V['fields']; fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True, gridspec_kw={'width_ratios': [1.55, 1]})
    names = [('Structure tensor - No tensor', 'ST − no tensor'), ('Full proposed - No tensor', 'Full − no tensor'), ('Full proposed - Structure tensor', 'Full − ST  (H3)'), ('Full, product weights - Structure tensor', 'Product − ST'),
             ('Aligned motif - Structure tensor', 'Aligned motif − ST'), ('Hybrid - Structure tensor', 'Hybrid − ST  (H2)'), ('Hybrid - Coherence-weighted ST', 'Hybrid − coherence ST'),
             ('Aligned motif - Fine-scale ST (rho = 1)', 'Aligned motif − fine-scale ST'), ('Aligned motif (RMS-matched) - Structure tensor', 'Aligned motif (RMS) − ST'), ('Aligned motif - Concentrated ST', 'Aligned motif − concentrated ST  (H1)')]
    names = [(k, lb) for k, lb in names if k in F['contrasts']['Qobs']]; rng = np.random.default_rng(5); prim = {'Qobs': ['Full proposed - Structure tensor'], 'Qraw': ['Aligned motif - Concentrated ST', 'Hybrid - Structure tensor']}
    for j, (key, tt) in enumerate((('Qobs', 'Smoothed orientation, $Q_{obs}$'), ('Qraw', 'Unsmoothed gradient, $Q_{raw}$'))):
        ax = axs[j]; CT = F['contrasts'][key]
        for i, (k, lb) in enumerate(names):
            c = CT[k]; med = np.array(list(c['region_medians'].values())); pr = k in prim[key]
            ax.scatter(med, i + rng.uniform(-0.2, 0.2, len(med)), s=8, color=C['full'] if pr else C['ctrl'], alpha=0.8, linewidths=0, marker='o' if pr else 's')
            ax.errorbar(c['hier']['mean'], i, xerr=[[c['hier']['mean'] - c['hier']['ci_lo']], [c['hier']['ci_hi'] - c['hier']['mean']]], fmt='|', ms=11, color='k', lw=1.0, capsize=2, zorder=4)
        ax.axvline(0, color='k', lw=0.5); ax.set_yticks(range(len(names))); ax.set_yticklabels([lb for _, lb in names] if j == 0 else [], fontsize=6.3); ax.invert_yaxis()
        ax.set_xlabel('median paired difference\nwithin each field ($D_1$)'); ax.set_title(tt); letter(ax, 'ab'[j], dx=-0.78 if j == 0 else -0.08)
    axs[0].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=C['full'], ms=3.5, label='hypothesis fixed beforehand'), plt.Line2D([], [], marker='s', ls='', color=C['ctrl'], ms=3.5, label='exploratory'),
                           plt.Line2D([], [], marker='|', ls='-', color='k', ms=8, label='mean, 95% CI')], fontsize=6, loc='upper center', bbox_to_anchor=(0.1, -0.27), ncol=3, columnspacing=0.8, handletextpad=0.2)
    return save(fig, 'Figure10.png')


def fig8_cci_bits():
    ci = load('cci_study.json'); bs = load('bits_study.json'); fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1]); classes = list(dict.fromkeys(r['class'] for r in ci))
    colr = lambda c: C['alarm'] if c.startswith('Real') else (C['NITE'] if ('filament' in c or 'chaotic' in c) else C['ctrl'])
    for j, (key, tt, xl) in enumerate((('cci_product_no_surrogate', 'Without surrogate reference, random fields score high', 'D × S'), ('cci_omega', 'CCI-Ω: structure in excess of IAAFT surrogates', 'CCI-Ω'))):
        ax = fig.add_subplot(gs[0, j])
        for i, c in enumerate(classes):
            x = np.array([r[key] for r in ci if r['class'] == c]); ax.scatter(x, i + np.random.default_rng(i).uniform(-0.2, 0.2, len(x)), s=10, color=colr(c), linewidths=0); ax.plot([x.mean()] * 2, [i - 0.33, i + 0.33], color='k', lw=1)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes if j == 0 else [], fontsize=6.3); ax.invert_yaxis(); ax.set_xlabel(xl); ax.set_title(tt, fontsize=7.5); letter(ax, 'ab'[j], dx=-0.62 if j == 0 else -0.06)
    ax = fig.add_subplot(gs[1, 0]); g = bs['tradeoff']; sp = sorted({r['space'] for r in g}); tm = sorted({r['time'] for r in g}); M = np.array([[next(r['lag1_corr'] for r in g if r['space'] == s and r['time'] == t) for t in tm] for s in sp])
    im = ax.imshow(np.abs(M), cmap='viridis', aspect='auto', vmin=0, vmax=1); ax.set_xticks(range(len(tm))); ax.set_xticklabels(tm); ax.set_yticks(range(len(sp))); ax.set_yticklabels(sp); ax.set_xlabel('frame spacing (time units)'); ax.set_ylabel('site spacing (length units)')
    for i in range(len(sp)):
        for j in range(len(tm)):
            ax.text(j, i, f'{abs(M[i, j]):.2f}', ha='center', va='center', fontsize=5.8, color='w' if abs(M[i, j]) < 0.6 else 'k')
    ax.set_title('|lag-1 correlation| of raw threshold bits'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); letter(ax, 'c', dx=-0.2)
    ax = fig.add_subplot(gs[1, 1])
    sc = ax.scatter([r['yield'] for r in g], [r['min_entropy_markov'] for r in g], s=12, c=[r['tests_passed_of_6'] for r in g], cmap='viridis', vmin=0, vmax=6, edgecolors='k', linewidths=0.3)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03); cb.set_label('tests passed of 6', fontsize=7)
    ax.set_xscale('log'); ax.set_xlabel('yield (bits per time unit per trajectory)'); ax.set_ylabel('Markov min-entropy (bits per bit)'); ax.set_title('Yield against min-entropy'); letter(ax, 'd', dx=-0.2)
    fig.tight_layout(); return save(fig, 'FigureS_secondary.png')


# ---------------------------------------------------------------- Supplementary figures
def figS1_snapshots():
    z = np.load(RES / 'long_runs_series.npz', allow_pickle=True); nm = list(z['names']); sd = list(z['seeds']); cps = [40, 160, 400, 520, 600, 1000, 1500, 3000, 5000]
    rows = [('KS', 'KS'), ('NITE (structure tensor)', 'NITE'), ('Full proposed NITE', 'Full proposed'), ('NITE + cubic saturation (eta = 0.1)', 'NITE, η = 0.1')]; fig, ax = plt.subplots(len(rows), len(cps), figsize=(7.2, 3.5))
    for i, (key, lb) in enumerate(rows):
        j0 = [j for j in range(len(nm)) if nm[j] == key and sd[j] == 1][0]
        for j, t in enumerate(cps):
            f = z['snaps'][j0][t // 10 - 1].astype(float); ax[i, j].imshow(f, cmap='RdBu_r', vmin=-np.abs(f).max(), vmax=np.abs(f).max()); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(f't = {t}', fontsize=7)
        ax[i, 0].set_ylabel(lb, fontsize=6.5)
    fig.tight_layout(pad=0.3); return save(fig, 'FigureS_snapshots.png')


def figS2_topology():
    import topology_analysis as ta
    z = np.load(RES / 'long_runs_series.npz', allow_pickle=True); nm = list(z['names']); sd = list(z['seeds']); fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.8))
    for j, (key, lb) in enumerate((('KS', 'KS'), ('Full proposed NITE', 'Full proposed'), ('NITE + cubic saturation (eta = 0.1)', 'NITE, η = 0.1'))):
        j0 = [i for i in range(len(nm)) if nm[i] == key and sd[i] == 1][0]; fr = z['snaps'][j0][:200].astype(float); b0, b1, lv = ta.transition_diagram(fr)
        for i, (b, tt) in enumerate(((b0, 'β₀ (components)'), (b1, 'β₁ (holes)'))):
            im = ax[i, j].imshow(b.T, aspect='auto', origin='lower', extent=[10, 2000, lv[0], lv[-1]], cmap='viridis'); ax[i, j].set_title(f'{lb}: {tt}', fontsize=7); plt.colorbar(im, ax=ax[i, j], fraction=0.046, pad=0.02)
            ax[i, j].set_xlabel('t'); ax[i, j].set_ylabel('level (standard deviations)')
    fig.tight_layout(); return save(fig, 'FigureS_topology.png')


def figS3_sensitivity():
    V = load('manuscript_values.json'); se = V['sens']; fam = mx.FAMILIES; fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    sl = [se['local'][f]['slope'] for f in fam]; ax[0].barh(range(8), sl, xerr=[[s - se['local'][f]['lo'] for s, f in zip(sl, fam)], [se['local'][f]['hi'] - s for s, f in zip(sl, fam)]], color=C['full'], error_kw={'lw': 0.7}); ax[0].set_yticks(range(8)); ax[0].set_yticklabels(fam, fontsize=6.5); ax[0].invert_yaxis(); ax[0].axvline(0, color='k', lw=0.5); ax[0].set_xlabel('local sensitivity d$Q_{obs}$/dw'); ax[0].set_title('Local (weights × 0.8, × 1.2)')
    ax[1].barh(np.arange(8) - 0.2, [se['prcc'][f]['Q'] for f in fam], height=0.4, color=C['full'], label='$Q_{obs}$'); ax[1].barh(np.arange(8) + 0.2, [se['prcc'][f]['E'] for f in fam], height=0.4, color=C['ctrl'], label='energy'); ax[1].set_yticks(range(8)); ax[1].set_yticklabels([]); ax[1].invert_yaxis(); ax[1].axvline(0, color='k', lw=0.5); ax[1].set_xlabel('partial rank correlation'); ax[1].set_title('Global (64 Latin-hypercube designs)'); ax[1].legend(fontsize=6.3)
    t = sorted((float(k), v) for k, v in se['tau'].items()); ax[2].plot([p[0] for p in t], [p[1] for p in t], 'o-', color=C['full'], ms=3.5, label='full tensor against τ'); ax[2].set_xlabel('graph diffusion time τ or coupling γ'); ax[2].set_ylabel('$Q_{obs}$'); ax[2].set_title('Graph diffusion and coupling')
    for n, colr in (('Structure tensor', C['st']), ('Full proposed', C['full'])):
        pts = sorted((float(k.split('=')[1]), v) for k, v in se['gamma'].items() if k.startswith(n)); ax[2].plot([p[0] for p in pts], [p[1] for p in pts], 's--', color=colr, ms=3.5, label=f'{SHORT[n]} against γ')
    ax[2].legend(fontsize=6)
    for a, s in zip(ax, 'abc'):
        letter(a, s, dx=-0.12)
    fig.tight_layout(); return save(fig, 'FigureS_sensitivity.png')


def figS4_graph():
    g = load('explain.json')['graph']; rel = g['relations_family'] if 'relations_family' in g else load('explain.json')['graph']['relations_family']; fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.9))
    for a, (k, R) in zip(ax, rel.items()):
        a.imshow(np.array(R), cmap='viridis', vmin=0); a.set_title(k, fontsize=7); a.set_xticks(range(8)); a.set_yticks(range(8)); a.set_xticklabels([m[:3] for m in mx.FAMILIES], rotation=90, fontsize=5.5); a.set_yticklabels([m[:6] for m in mx.FAMILIES] if a is ax[0] else [], fontsize=5.5)
    fig.tight_layout(pad=0.4); return save(fig, 'FigureS_graph.png')


def figS5_bits():
    bs = load('bits_study.json'); c = bs['correlation']; fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ax[0].plot(np.arange(len(bs['spatial_acf'])) * c['dx'], bs['spatial_acf'], 'o-', ms=3, color=C['NITE']); ax[0].axhline(np.exp(-1), color='k', ls=':', lw=0.6); ax[0].set_xlabel('separation (length units)'); ax[0].set_ylabel('spatial autocorrelation'); ax[0].set_title(f"Correlation length {c['xi']:.1f}")
    ax[1].plot(np.arange(len(bs['temporal_acf'])), bs['temporal_acf'], '-', color=C['NITE']); ax[1].axhline(np.exp(-1), color='k', ls=':', lw=0.6); ax[1].set_xlabel('lag (time units)'); ax[1].set_ylabel('temporal autocorrelation'); ax[1].set_title(f"Correlation time {c['tau_c']:.0f}")
    for a, s in zip(ax, 'ab'):
        letter(a, s, dx=-0.14)
    fig.tight_layout(); return save(fig, 'FigureS_bits.png')


ALL = [fig1_architecture, fig2_symmetry, fig3_validation, fig4_motifs, fig5_dynamics, fig6_tensors, fig7_explain, fig8_attribution, fig9_gating_robustness, fig10_fields, fig8_cci_bits, figS1_snapshots, figS2_topology, figS3_sensitivity, figS4_graph, figS5_bits]


def make_all():
    for f in ALL:
        plt.close(f())
