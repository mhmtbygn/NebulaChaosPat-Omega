"""Builds NebulaChaosPat_Omega_Source_Code_ULTIMATE.zip from the package (manifest first; bit streams and caches excluded)."""
import pathlib, subprocess, sys, zipfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / 'NebulaChaosPat_Omega_Source_Code_ULTIMATE.zip')
subprocess.run([sys.executable, str(ROOT / 'make_manifest.py')], check=True)
skip = lambda p: '__pycache__' in p.parts or '.pytest_cache' in p.parts or (p.parent.name == 'nist' and p.suffix == '.txt') or p.name.endswith('_raw.docx') or p.name == 'fields_partial.json'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    n = 0
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and not skip(p):
            z.write(p, pathlib.Path('NebulaChaosPat_Omega') / p.relative_to(ROOT)); n += 1
print(out, n, 'files', round(out.stat().st_size / 1e6, 1), 'MB')
