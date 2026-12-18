"""Raw-bit extraction from simulated fields and statistical assessment before any conditioning.

A deterministic system adds no entropy: every stream here is pseudorandom, and passing statistical tests is not
evidence of cryptographic security.  The tests follow NIST SP 800-22 Rev. 1a formulas (checked against its
worked examples in tests/test_randomness.py) and the SP 800-90B most-common-value and Markov estimators.
"""
import hashlib
import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import chi2


# ------------------------------------------------------------------ tests
def monobit(b):
    n = b.size
    return float(erfc(abs(2 * int(b.sum()) - n) / np.sqrt(n) / np.sqrt(2)))


def block_frequency(b, M=128):
    N = b.size // M
    if N == 0:
        return float('nan')
    pi = b[:N * M].reshape(N, M).mean(1)
    return float(gammaincc(N / 2, 4 * M * ((pi - 0.5) ** 2).sum() / 2))


def runs(b):
    n = b.size; pi = b.mean()
    if abs(pi - 0.5) >= 2 / np.sqrt(n):
        return 0.0
    v = 1 + np.count_nonzero(np.diff(b.astype(np.int8)))
    return float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * np.sqrt(2 * n) * pi * (1 - pi))))


def _phi(b, m):
    if m == 0:
        return 0.0
    n = b.size; e = np.concatenate([b, b[:m - 1]]).astype(np.int64); code = np.zeros(n, np.int64)
    for k in range(m):
        code = (code << 1) | e[k:k + n]
    c = np.bincount(code, minlength=2 ** m) / n; c = c[c > 0]
    return float((c * np.log(c)).sum())


def approximate_entropy(b, m=10):
    n = b.size
    return float(gammaincc(2 ** (m - 1), 2 * n * (np.log(2) - (_phi(b, m) - _phi(b, m + 1))) / 2))


def dft(b):
    n = b.size; mag = np.abs(np.fft.rfft(2.0 * b - 1))[: n // 2]
    n1 = np.count_nonzero(mag < np.sqrt(np.log(1 / 0.05) * n))
    return float(erfc(abs((n1 - 0.95 * n / 2) / np.sqrt(n * 0.95 * 0.05 / 4)) / np.sqrt(2)))


def byte_chi2(b):
    v = np.packbits(b[: b.size // 8 * 8]); e = v.size / 256
    return float(chi2.sf(((np.bincount(v, minlength=256) - e) ** 2 / e).sum(), 255))


def serial_corr(b, lag=1):
    x = b.astype(float)
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1]) if x.std() > 0 and x.size > lag + 2 else float('nan')


def mutual_information(b, lag=1):
    """Mutual information (bits) between b[i] and b[i + lag]."""
    c = np.bincount(2 * b[:-lag].astype(int) + b[lag:].astype(int), minlength=4).reshape(2, 2) / (b.size - lag)
    px, py = c.sum(1), c.sum(0); mi = 0.0
    for i in range(2):
        for j in range(2):
            if c[i, j] > 0:
                mi += c[i, j] * np.log2(c[i, j] / (px[i] * py[j]))
    return float(mi)


def mcv_min_entropy(b):
    """SP 800-90B 6.3.1 most-common-value estimate (bits per bit, 99 % upper bound on p)."""
    n = b.size; p = max(b.mean(), 1 - b.mean())
    return float(-np.log2(min(1.0, p + 2.576 * np.sqrt(p * (1 - p) / (n - 1)))))


def markov_min_entropy(b):
    """SP 800-90B 6.3.3 Markov estimate for binary data (bits per bit): most likely 128-bit sequence."""
    b = b.astype(int); n = b.size; p1 = b.mean(); p0 = 1 - p1
    c = np.bincount(2 * b[:-1] + b[1:], minlength=4).reshape(2, 2).astype(float)
    P = c / np.maximum(c.sum(1, keepdims=True), 1.0)
    with np.errstate(divide='ignore'):
        lp = np.log2(np.where(P > 0, P, 1e-300)); l0, l1 = np.log2(max(p0, 1e-300)), np.log2(max(p1, 1e-300))
    cand = [l0 + 127 * lp[0, 0], l0 + 64 * lp[0, 1] + 63 * lp[1, 0], l0 + lp[0, 1] + 126 * lp[1, 1],
            l1 + lp[1, 0] + 126 * lp[0, 0], l1 + 64 * lp[1, 0] + 63 * lp[0, 1], l1 + 127 * lp[1, 1]]
    return float(min(-max(cand) / 128.0, 1.0))


P_KEYS = ['p_monobit', 'p_block_frequency', 'p_runs', 'p_approximate_entropy', 'p_dft', 'p_byte_chi2']


def battery(b, alpha=0.01):
    b = np.asarray(b, np.uint8); n = b.size
    r = {'n_bits': int(n), 'ones_fraction': float(b.mean()), 'p_monobit': monobit(b), 'p_block_frequency': block_frequency(b, 128), 'p_runs': runs(b),
         'p_approximate_entropy': approximate_entropy(b, min(10, max(2, int(np.log2(n)) - 6))), 'p_dft': dft(b), 'p_byte_chi2': byte_chi2(b),
         'lag1_corr': serial_corr(b, 1), 'max_abs_corr_lag1_16': float(np.nanmax([abs(serial_corr(b, k)) for k in range(1, 17)])),
         'mutual_information_lag1': mutual_information(b, 1), 'min_entropy_mcv': mcv_min_entropy(b), 'min_entropy_markov': markov_min_entropy(b)}
    r['tests_passed_of_6'] = int(sum(r[k] >= alpha for k in P_KEYS))
    return r


# ------------------------------------------------------------------ extraction from stored frames
def correlation_scales(F, dx, dt):
    """1/e spatial correlation length and temporal correlation time of frames F[traj, t, y, x] (periodic in space)."""
    z = F - F.mean(axis=(2, 3), keepdims=True); var = np.mean(z * z)
    cs = np.array([np.mean(z * np.roll(z, l, axis=3)) / var for l in range(F.shape[3] // 2)])
    ct = np.array([np.mean(z[:, :F.shape[1] - l] * z[:, l:]) / var for l in range(min(F.shape[1] // 2, 200))])
    first = lambda c: float(np.argmax(c < np.exp(-1)) + 0.0) if (c < np.exp(-1)).any() else float('nan')
    return {'xi': first(cs) * dx, 'tau_c': first(ct) * dt, 'spatial': cs.tolist(), 'temporal': ct.tolist()}


def extract(F, method, space=1, time=1, shift=None):
    """Bit stream from frames F[traj, t, y, x], ordered trajectory by trajectory, frame by frame, row by row.
    threshold      u > 0 at sites every `space` points, every `time` frames
    ordinal        u(x) > u(x + shift) (local ordinal comparison; default shift = half the domain)
    return_order   u(x, t + time) > u(x, t) (order of consecutive returns to the same site)
    interleaved    threshold bits read across independent trajectories first (independent-trajectory extraction)"""
    S = F[:, ::time, ::space, ::space]
    if method == 'threshold':
        b = S > 0
    elif method == 'ordinal':
        sh = F.shape[2] // 2 if shift is None else shift
        b = S > np.roll(F, (sh, sh), axis=(2, 3))[:, ::time, ::space, ::space]
    elif method == 'return_order':
        b = S[:, 1:] > S[:, :-1]
    elif method == 'interleaved':
        b = np.moveaxis(S > 0, 0, -1)
    else:
        raise ValueError(method)
    return b.reshape(-1).astype(np.uint8)


def sha_counter_bits(nbits, tag=b'NebulaChaosPat-Omega|counter|'):
    """SHA-256 in counter mode on a 64-bit counter: a source with no entropy (control for conditioning)."""
    d = b''.join(hashlib.sha256(tag + i.to_bytes(8, 'big')).digest() for i in range(nbits // 256 + 1))
    return np.unpackbits(np.frombuffer(d, np.uint8))[:nbits]


def sha_condition(bits, tag=b'NebulaChaosPat-Omega|cond|'):
    """2:1 conditioning: each 512-bit block -> one SHA-256 digest."""
    by = np.packbits(bits[: bits.size // 512 * 512]).tobytes()
    d = b''.join(hashlib.sha256(tag + by[i:i + 64]).digest() for i in range(0, len(by), 64))
    return np.unpackbits(np.frombuffer(d, np.uint8))


# ------------------------------------------------------------------ official NIST sts-2.1.2 reports
def parse_official(path):
    """One row per line of finalAnalysisReport.txt.  A line passes when the suite flags neither its proportion
    nor its uniformity P-value; uniformity is assessed only when at least 55 sequences enter the line."""
    import re
    pat = re.compile(r'^\s*((?:\d+\s+){10})(\S+)\s*(\*?)\s+(\d+)\s*/\s*(\d+)\s*(\*?)\s+(\w+)\s*$'); rows = []
    for line in open(path, encoding='utf-8', errors='replace').read().splitlines():
        m = pat.match(line)
        if m:
            _, p, pflag, passed, total, propflag, test = m.groups(); total = int(total)
            rows.append({'test': test, 'passed': int(passed), 'total': total, 'proportion_ok': propflag != '*' and total > 0, 'uniformity_ok': (pflag != '*') if total >= 55 else True})
    return rows


def summarise_official(path):
    rows = parse_official(path); fam = {}
    for r in rows:
        f = fam.setdefault(r['test'], {'lines': 0, 'lines_passing': 0}); f['lines'] += 1; f['lines_passing'] += int(r['proportion_ok'] and r['uniformity_ok'])
    return {'families': fam, 'n_families': len(fam), 'families_all_lines_passing': int(sum(v['lines'] == v['lines_passing'] for v in fam.values())),
            'lines_total': len(rows), 'lines_passing': int(sum(r['proportion_ok'] and r['uniformity_ok'] for r in rows))}
