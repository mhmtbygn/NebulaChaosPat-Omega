"""The fifteen statistical tests of NIST SP 800-22 Rev. 1a, implemented from the formulas of the standard.

This is an independent implementation, not the NIST executable.  The functions are checked against the worked
examples of the standard in tests/test_nist.py.  Parameters follow the reference suite for sequences of 10^6
bits: block frequency M = 128, non-overlapping template m = 9 (148 aperiodic templates, 8 blocks), overlapping
template m = 9 (M = 1032, corrected class probabilities of sts-2.1.2), universal L = 7 and Q = 1280,
approximate entropy m = 10, serial m = 16, linear complexity M = 500.

`assess(streams)` applies the tests to m sequences and the two criteria of Section 4.2: the proportion of
sequences with P >= 0.01 must reach p - 3 sqrt(p (1 - p) / m) with p = 0.99, and the P-values must be uniform
(chi-square over ten bins, P_T >= 0.0001; assessed when at least 55 sequences enter the test).
"""
import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import norm

ALPHA = 0.01


def frequency(e):
    return float(erfc(abs(2.0 * e.sum() - e.size) / np.sqrt(e.size) / np.sqrt(2)))


def block_frequency(e, M=128):
    N = e.size // M; pi = e[:N * M].reshape(N, M).mean(1)
    return float(gammaincc(N / 2, 2 * M * ((pi - 0.5) ** 2).sum()))


def runs(e):
    n = e.size; pi = e.mean()
    if abs(pi - 0.5) >= 2 / np.sqrt(n):
        return 0.0
    v = 1 + np.count_nonzero(np.diff(e.astype(np.int8)))
    return float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * np.sqrt(2 * n) * pi * (1 - pi))))


def longest_run(e):
    n = e.size
    if n < 6272:
        M, cls, pi = 8, [1, 2, 3, 4], [0.2148, 0.3672, 0.2305, 0.1875]
    elif n < 750000:
        M, cls, pi = 128, [4, 5, 6, 7, 8, 9], [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    else:
        M, cls, pi = 10000, [10, 11, 12, 13, 14, 15, 16], [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    N = n // M; b = e[:N * M].reshape(N, M); run = np.zeros(N, np.int64); best = np.zeros(N, np.int64)
    for j in range(M):
        run = (run + 1) * b[:, j]; best = np.maximum(best, run)
    nu = np.bincount(np.clip(best, cls[0], cls[-1]) - cls[0], minlength=len(cls)); pi = np.array(pi)
    return float(gammaincc((len(cls) - 1) / 2, ((nu - N * pi) ** 2 / (N * pi)).sum() / 2))


def _rank_gf2(rows, m):
    rank = 0
    for bit in range(m - 1, -1, -1):
        piv = next((i for i in range(rank, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i] >> bit & 1:
                rows[i] ^= rows[rank]
        rank += 1
    return rank


def rank(e, M=32):
    N = e.size // (M * M)
    w = (1 << np.arange(M - 1, -1, -1)).astype(object)
    mats = e[:N * M * M].reshape(N, M, M).astype(object) @ w
    r = np.array([_rank_gf2(list(row), M) for row in mats])
    f = np.array([(r == M).sum(), (r == M - 1).sum(), (r < M - 1).sum()]); p = np.array([0.2888, 0.5776, 0.1336])
    return float(np.exp(-((f - N * p) ** 2 / (N * p)).sum() / 2))


def dft(e):
    n = e.size; mag = np.abs(np.fft.rfft(2.0 * e - 1))[: n // 2]
    n1 = np.count_nonzero(mag < np.sqrt(np.log(1 / 0.05) * n))
    return float(erfc(abs((n1 - 0.95 * n / 2) / np.sqrt(n * 0.95 * 0.05 / 4)) / np.sqrt(2)))


def _codes(e, m, wrap=False):
    x = np.concatenate([e, e[:m - 1]]) if wrap else e
    c = np.zeros(x.size - m + 1, np.int64)
    for k in range(m):
        c = (c << 1) | x[k:k + c.size]
    return c


def aperiodic_templates(m=9):
    out = []
    for v in range(2 ** m):
        b = [(v >> (m - 1 - i)) & 1 for i in range(m)]
        if all(b[j:] != b[:m - j] for j in range(1, m)):
            out.append(v)
    return out


_TEMPLATES = {}


def non_overlapping_template(e, m=9, N=8, templates=None):
    """P-value for every aperiodic template.  Occurrences of an aperiodic template cannot overlap, so the
    count of non-overlapping matches in a block equals the number of windows that carry its code."""
    if templates is None:
        templates = _TEMPLATES.setdefault(m, aperiodic_templates(m))
    M = e.size // N; c = _codes(e, m)
    W = np.array([np.bincount(c[i * M:i * M + M - m + 1], minlength=2 ** m)[templates] for i in range(N)])
    mu = (M - m + 1) / 2 ** m; var = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    return gammaincc(N / 2, ((W - mu) ** 2).sum(0) / var / 2)


def overlapping_template(e, m=9, M=1032):
    N = e.size // M; c = _codes(e, m) == 2 ** m - 1
    cnt = np.array([c[i * M:i * M + M - m + 1].sum() for i in range(N)])
    nu = np.bincount(np.minimum(cnt, 5), minlength=6); pi = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865])
    return float(gammaincc(2.5, ((nu - N * pi) ** 2 / (N * pi)).sum() / 2))


_EV = [0, 0.73264948, 1.5374383, 2.40160681, 3.31122472, 4.25342659, 5.2177052, 6.1962507, 7.1836656, 8.1764248, 9.1723243, 10.170032, 11.168765, 12.168070, 13.167693, 14.167488, 15.167379]
_VAR = [0, 0.690, 1.338, 1.901, 2.358, 2.705, 2.954, 3.125, 3.238, 3.311, 3.356, 3.384, 3.401, 3.410, 3.416, 3.419, 3.421]


def universal_statistic(e, L, Q):
    K = e.size // L - Q; b = e[:(Q + K) * L].reshape(Q + K, L) @ (1 << np.arange(L - 1, -1, -1))
    idx = np.arange(1, Q + K + 1); o = np.argsort(b, kind='stable'); prev = np.zeros(Q + K, np.int64)
    same = b[o][1:] == b[o][:-1]; prev[o[1:][same]] = idx[o[:-1][same]]
    return float(np.log2((idx - prev)[Q:]).sum() / K), K


def universal(e):
    n = e.size; L = 5
    for l, th in ((6, 387840), (7, 904960), (8, 2068480), (9, 4654080), (10, 10342400), (11, 22753280), (12, 49643520)):
        if n >= th:
            L = l
    Q = 10 * 2 ** L; fn, K = universal_statistic(e, L, Q)
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15; sigma = c * np.sqrt(_VAR[L] / K)
    return float(erfc(abs(fn - _EV[L]) / (np.sqrt(2) * sigma)))


def berlekamp_massey(s):
    """Linear complexity of every row of the 0/1 array s (rows are processed together)."""
    N, M = s.shape; C = np.zeros((N, M + 1), np.uint8); B = np.zeros((N, M + 1), np.uint8); C[:, 0] = 1; B[:, 0] = 1
    Lc = np.zeros(N, np.int64); s = s.astype(np.uint8)
    for n in range(M):
        B[:, 1:n + 2] = B[:, 0:n + 1].copy(); B[:, 0] = 0
        d = (C[:, :n + 1] & s[:, n::-1]).sum(1) & 1
        rows = np.flatnonzero(d)
        if rows.size:
            T = C[rows].copy(); C[rows] ^= B[rows]
            up = 2 * Lc[rows] <= n; ru = rows[up]
            B[ru] = T[up]; Lc[ru] = n + 1 - Lc[ru]
    return Lc


def linear_complexity(e, M=500):
    N = e.size // M; Lc = berlekamp_massey(e[:N * M].reshape(N, M))
    mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    T = (-1) ** M * (Lc - mu) + 2 / 9
    nu = np.bincount(np.clip(np.ceil(T + 2.5).astype(int), 0, 6), minlength=7)       # classes T <= -2.5, (-2.5, -1.5], ..., > 2.5
    pi = np.array([0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])
    return float(gammaincc(3.0, ((nu - N * pi) ** 2 / (N * pi)).sum() / 2))


def _psi2(e, m):
    if m <= 0:
        return 0.0
    c = np.bincount(_codes(e, m, wrap=True), minlength=2 ** m).astype(float)
    return float((c ** 2).sum() * 2 ** m / e.size - e.size)


def serial(e, m=16):
    p0, p1, p2 = _psi2(e, m), _psi2(e, m - 1), _psi2(e, m - 2)
    return float(gammaincc(2 ** (m - 2), (p0 - p1) / 2)), float(gammaincc(2 ** (m - 3), (p0 - 2 * p1 + p2) / 2))


def approximate_entropy(e, m=10):
    n = e.size

    def phi(mm):
        c = np.bincount(_codes(e, mm, wrap=True), minlength=2 ** mm) / n; c = c[c > 0]
        return float((c * np.log(c)).sum())
    return float(gammaincc(2 ** (m - 1), n * (np.log(2) - (phi(m) - phi(m + 1)))))


def cumulative_sums(e):
    n = e.size; x = 2 * e.astype(np.int64) - 1; out = []
    for seq in (x, x[::-1]):
        z = int(np.abs(np.cumsum(seq)).max()); tr = lambda a, b: int(a / b)                # C integer division
        k1 = np.arange(tr(-tr(n, z) + 1, 4), tr(tr(n, z) - 1, 4) + 1); k2 = np.arange(tr(-tr(n, z) - 3, 4), tr(tr(n, z) - 1, 4) + 1)
        s1 = (norm.cdf((4 * k1 + 1) * z / np.sqrt(n)) - norm.cdf((4 * k1 - 1) * z / np.sqrt(n))).sum()
        s2 = (norm.cdf((4 * k2 + 3) * z / np.sqrt(n)) - norm.cdf((4 * k2 + 1) * z / np.sqrt(n))).sum()
        out.append(float(1 - s1 + s2))
    return out[0], out[1]


def _walk(e):
    S = np.cumsum(2 * e.astype(np.int64) - 1); Sp = np.concatenate([[0], S, [0]])
    zeros = np.flatnonzero(Sp == 0); J = zeros.size - 1
    cyc = np.cumsum(Sp == 0) - 1                                   # cycle index of every position of S'
    return Sp, cyc, J


def random_excursions(e, min_cycles=500):
    """P-values for the states -4..-1, 1..4, or None when fewer than min_cycles cycles occur."""
    Sp, cyc, J = _walk(e)
    if J < max(0.005 * np.sqrt(e.size), min_cycles):
        return None
    out = []
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        visits = np.bincount(cyc[Sp == x], minlength=J)[:J]; nu = np.bincount(np.minimum(visits, 5), minlength=6)
        q = 1 - 1 / (2 * abs(x)); pi = np.array([q] + [q ** (k - 1) / (4 * x * x) for k in range(1, 5)] + [q ** 4 / (2 * abs(x))])
        out.append(float(gammaincc(2.5, ((nu - J * pi) ** 2 / (J * pi)).sum() / 2)))
    return out


def random_excursions_variant(e, min_cycles=500):
    Sp, cyc, J = _walk(e)
    if J < max(0.005 * np.sqrt(e.size), min_cycles):
        return None
    return [float(erfc(abs(np.count_nonzero(Sp == x) - J) / np.sqrt(2 * J * (4 * abs(x) - 2)))) for x in list(range(-9, 0)) + list(range(1, 10))]


FAMILIES = ['Frequency', 'BlockFrequency', 'CumulativeSums', 'Runs', 'LongestRun', 'Rank', 'FFT', 'NonOverlappingTemplate', 'OverlappingTemplate', 'Universal',
            'ApproximateEntropy', 'RandomExcursions', 'RandomExcursionsVariant', 'Serial', 'LinearComplexity']


def all_tests(e):
    """{family: list of P-values (one per sub-test)}; excursion families are None when not applicable."""
    e = np.asarray(e, np.uint8)
    return {'Frequency': [frequency(e)], 'BlockFrequency': [block_frequency(e)], 'CumulativeSums': list(cumulative_sums(e)), 'Runs': [runs(e)], 'LongestRun': [longest_run(e)],
            'Rank': [rank(e)], 'FFT': [dft(e)], 'NonOverlappingTemplate': non_overlapping_template(e).tolist(), 'OverlappingTemplate': [overlapping_template(e)],
            'Universal': [universal(e)], 'ApproximateEntropy': [approximate_entropy(e)], 'RandomExcursions': random_excursions(e),
            'RandomExcursionsVariant': random_excursions_variant(e), 'Serial': list(serial(e)), 'LinearComplexity': [linear_complexity(e)]}


def _seq_job(args):
    return all_tests(args)


def assess(bits, n_seq=100, n_bits=1_000_000, procs=2):
    """Applies the fifteen tests to n_seq consecutive sequences and the two decision criteria per sub-test."""
    import multiprocessing as mp
    seqs = [np.asarray(bits[i * n_bits:(i + 1) * n_bits], np.uint8) for i in range(n_seq)]
    with mp.get_context('fork').Pool(procs) as pool:
        res = pool.map(_seq_job, seqs, chunksize=2)
    out = {'families': {}, 'n_sequences': n_seq, 'n_bits': n_bits}; lines = passing = 0
    for fam in FAMILIES:
        rows = [r[fam] for r in res if r[fam] is not None]; m = len(rows)
        if m == 0:
            out['families'][fam] = {'sequences': 0, 'lines': 0, 'lines_passing': 0}; continue
        P = np.array(rows); need = 0.99 - 3 * np.sqrt(0.99 * 0.01 / m)
        prop = (P >= ALPHA).mean(0); chi = ((np.array([np.histogram(P[:, j], bins=10, range=(0, 1))[0] for j in range(P.shape[1])]) - m / 10) ** 2 / (m / 10)).sum(1)
        pt = gammaincc(4.5, chi / 2); ok = (prop >= need) & ((pt >= 1e-4) | (m < 55))
        out['families'][fam] = {'sequences': m, 'lines': int(P.shape[1]), 'lines_passing': int(ok.sum()), 'worst_proportion': float(prop.min()), 'min_PT': float(pt.min()), 'required_proportion': float(need)}
        lines += P.shape[1]; passing += int(ok.sum())
    out['lines_total'] = lines; out['lines_passing'] = passing
    out['families_all_lines_passing'] = int(sum(v['lines'] > 0 and v['lines'] == v['lines_passing'] for v in out['families'].values()))
    out['families_applicable'] = int(sum(v['lines'] > 0 for v in out['families'].values()))
    return out
