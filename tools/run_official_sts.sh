#!/bin/bash
# Builds the official NIST SP 800-22 suite (sts-2.1.2, public mirror of the NIST distribution) and runs it on
# results/nist/*.txt (100 sequences of 10^6 bits, ASCII).  Reports are copied to results/nist/official/.
set -e
cd "$(dirname "$0")"
[ -d NIST-Statistical-Test-Suite ] || git clone --depth 1 https://github.com/terrillmoore/NIST-Statistical-Test-Suite.git
( cd NIST-Statistical-Test-Suite && bash setup.sh >/dev/null && cd sts && make -s )
mkdir -p ../results/nist/official
for f in ../results/nist/*.txt; do
  name=$(basename "$f" .txt)
  ( cd NIST-Statistical-Test-Suite/sts && find experiments/AlgorithmTesting -name '*.txt' -delete
    printf '0\n%s\n1\n0\n100\n0\n' "$(realpath ../../$f)" | ./assess 1000000 >/dev/null 2>&1
    cp experiments/AlgorithmTesting/finalAnalysisReport.txt ../../../results/nist/official/${name}_finalAnalysisReport.txt )
done
cd .. && python - <<'PY'
import sys, json, pathlib
sys.path.insert(0, 'src'); import randomness_analysis as ra
out = {p.name.replace('_finalAnalysisReport.txt', ''): ra.summarise_official(p) for p in sorted(pathlib.Path('results/nist/official').glob('*_finalAnalysisReport.txt'))}
json.dump(out, open('results/nist_official_summary.json', 'w'), indent=1); print({k: (v['lines_passing'], v['lines_total']) for k, v in out.items()})
PY
