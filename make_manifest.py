"""Writes SHA256SUMS.txt (every file of the package) and reports/reproducibility_report.md."""
import hashlib, json, pathlib, platform, sys, time
ROOT = pathlib.Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name != 'SHA256SUMS.txt' and not p.name.endswith('_raw.docx') and p.name != 'fields_partial.json' and 'NIST-Statistical-Test-Suite' not in p.parts
                   and not (p.parent.name == 'nist' and p.suffix == '.txt'))          # the 10^8-bit text streams are regenerated, not archived
    import numpy, scipy, matplotlib, skimage, cv2, yaml
    ver = {'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': numpy.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__,
           'scikit-image': skimage.__version__, 'opencv': cv2.__version__, 'pyyaml': yaml.__version__}
    for m in ('gudhi', 'astropy', 'sympy', 'mpmath'):
        try:
            ver[m] = __import__(m).__version__
        except Exception:
            ver[m] = 'not installed'
    val = json.load(open(ROOT / 'results' / 'validation.json'))
    lines = ['# Reproducibility report', '', f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", '', '## Environment (manifest-generation host, not original simulation environment)', ''] + [f'- {k}: {v}' for k, v in ver.items()]
    lines += ['', '## One-command reproduction', '', '```bash', 'pip install -r requirements.txt', 'python -m pytest tests -q', 'python run_all_experiments.py        # validation gate, all experiments, tables, figures',
              'python manuscript/build_manuscript.py   # needs pandoc', 'python make_manifest.py', '```', '',
              'All random draws are seeded (config.yaml). Trajectories are deterministic for a fixed library build; on another build, round-off differences are amplified by the chaotic dynamics, so point values of single runs can differ while the statistics reported in the tables are expected to agree within their intervals.', '',
              '## Validation gate', '', f"- tests run: {len(val['tests'])}; passed: {sum(t['pass'] for t in val['tests'])}; mandatory tests all passed: {val['summary']['all_mandatory_pass']}", '',
              '| Test | Outcome | Check |', '|---|---|---|'] + [f"| {t['id']} | {'PASS' if t['pass'] else 'FAIL'} | {t['name']} |" for t in val['tests']]
    lines += ['', '## Result files', ''] + [f'- results/{p.name} ({p.stat().st_size} bytes)' for p in sorted((ROOT / 'results').glob('*.json'))]
    lines += ['', f'## File manifest', '', f'SHA256SUMS.txt lists {len(files)} files.']
    (ROOT / 'reports').mkdir(exist_ok=True); (ROOT / 'reports' / 'reproducibility_report.md').write_text('\n'.join(lines) + '\n')
    files = sorted(set(files) | {ROOT / 'reports' / 'reproducibility_report.md'})          # the report is written before it is hashed
    (ROOT / 'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}' for p in files) + '\n')
    print(len(files), 'files hashed')


if __name__ == '__main__':
    main()
