"""Compares the result files of two runs of the package (for example the archived results and a clean rerun).

usage: python tools/compare_rerun.py <reference results dir> <rerun results dir> [out.json]
Numeric leaves of every JSON file are compared; wall-clock entries are ignored."""
import json, math, pathlib, sys

IGNORE = ('seconds', 'fb_cost', 'time', 'elapsed')


def leaves(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f'{path}/{i}')
    else:
        yield path, x


def main(a, b, out=None):
    a, b = pathlib.Path(a), pathlib.Path(b); rep = {'files': {}, 'missing_in_rerun': [], 'completed': True}
    for f in sorted(a.glob('*.json')):
        if f.name in ('reference_check.json', 'manuscript_values.json'):
            continue
        g = b / f.name
        if not g.exists():
            rep['missing_in_rerun'].append(f.name); continue
        A = dict(leaves(json.load(open(f)))); B = dict(leaves(json.load(open(g)))); n = 0; worst = 0.0; where = ''; other = 0
        for k, v in A.items():
            if any(s in k for s in IGNORE):
                continue
            w = B.get(k, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(w, (int, float)) and not isinstance(w, bool):
                n += 1
                if math.isfinite(v) and math.isfinite(w):
                    d = abs(v - w)
                    if d > worst:
                        worst, where = d, k
                elif not (math.isnan(v) and math.isnan(w)) and v != w:
                    other += 1
            elif v != w:
                other += 1
        rep['files'][f.name] = {'numeric_values': n, 'max_abs_diff': worst, 'at': where, 'other_differences': other, 'same_keys': set(A) == set(B)}
    rep['max_abs_diff'] = max((v['max_abs_diff'] for v in rep['files'].values()), default=float('nan'))
    rep['identical_files'] = sum(v['max_abs_diff'] == 0 and v['other_differences'] == 0 for v in rep['files'].values())
    if out:
        json.dump(rep, open(out, 'w'), indent=1)
    for k, v in rep['files'].items():
        print(f"{k:32s} n={v['numeric_values']:7d} max|diff|={v['max_abs_diff']:.3g} other={v['other_differences']} keys={v['same_keys']}")
    print('missing:', rep['missing_in_rerun'], '| identical files:', rep['identical_files'], 'of', len(rep['files']))
    return rep


if __name__ == '__main__':
    main(*sys.argv[1:4])
