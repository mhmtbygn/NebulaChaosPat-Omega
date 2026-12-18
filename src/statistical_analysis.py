"""Paired statistics.  The seed is the unit of replication; windows of one image and time steps of one run are
never treated as independent observations.  Region-level analyses aggregate seeds within a region first."""
import numpy as np
from scipy import stats


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sign(a[:, None] - b[None, :]).mean())


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation (W+ - W-) / (W+ + W-) of paired differences d: the paired
    effect size, +1 when every non-zero difference is positive."""
    d = np.asarray(d, float); d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci_median(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    med = np.median(d[rng.integers(0, len(d), (n, len(d)))], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def wilcoxon_p(d):
    d = np.asarray(d, float)
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def paired_row(name, a, b):
    """Row for the paired contrast a - b."""
    d = np.asarray(a, float) - np.asarray(b, float); lo, hi = boot_ci_median(d)
    return {'comparison': name, 'n': int(len(d)), 'median_diff': float(np.median(d)), 'ci_lo': lo, 'ci_hi': hi, 'P': wilcoxon_p(d),
            'rank_biserial': rank_biserial(d), 'cliffs_delta': cliffs_delta(a, b), 'share_positive': float(np.mean(d > 0))}


def paired_table(ref_name, ref, others):
    """Contrasts ref - other for every entry of `others` (paired by seed), Holm-adjusted within the family."""
    rows = [paired_row(f'{ref_name} - {k}', ref, x) for k, x in others.items()]
    for r, a in zip(rows, holm([r['P'] for r in rows])):
        r['P_holm'] = float(a)
    return rows


def friedman(groups):
    """Friedman test over paired groups with Kendall's W as effect size."""
    g = [np.asarray(x, float) for x in groups]; st = stats.friedmanchisquare(*g)
    return {'chi2': float(st.statistic), 'P': float(st.pvalue), 'kendall_W': float(st.statistic / (len(g[0]) * (len(g) - 1))), 'k': len(g), 'n': len(g[0])}


def describe(x):
    x = np.asarray(x, float)
    return {'mean': float(x.mean()), 'sd': float(x.std(ddof=1)) if x.size > 1 else 0.0, 'median': float(np.median(x)),
            'q1': float(np.percentile(x, 25)), 'q3': float(np.percentile(x, 75)), 'n': int(x.size)}


def sign_test(d):
    """Exact two-sided sign test for a small number of units (regions)."""
    d = np.asarray(d, float); d = d[d != 0]
    if d.size == 0:
        return 1.0
    return float(stats.binomtest(int((d > 0).sum()), int(d.size), 0.5).pvalue)


def prcc(X, y):
    """Partial rank correlation coefficients of the columns of X with y (global sensitivity)."""
    R = np.column_stack([stats.rankdata(c) for c in X.T]); ry = stats.rankdata(y); out = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(ry)), np.delete(R, j, axis=1)])
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out.append(float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey))))
    return np.array(out)
