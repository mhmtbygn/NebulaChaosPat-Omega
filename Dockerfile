# Clean environment for the end-to-end rerun of NebulaChaosPat-Omega.
#   docker build -t nebulachaospat-omega .
#   docker run --rm -v "$PWD/out:/work/out" nebulachaospat-omega
# The archived original results were produced with requirements-lock.txt (default).  The additional robustness
# analyses (results/revision/) were produced with requirements-additional-lock.txt; build that environment with
#   docker build --build-arg LOCK=requirements-additional-lock.txt -t nebulachaospat-omega-additional .
# The default command runs the unit tests, every stage (validation gate, experiments, tables, figures), the manuscript
# build and the manifest, and copies results, tables, figures, reports and the two Word files to /work/out.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends pandoc && rm -rf /var/lib/apt/lists/*
WORKDIR /work
ARG LOCK=requirements-lock.txt
COPY requirements-lock.txt requirements-additional-lock.txt ./
RUN pip install --no-cache-dir -r ${LOCK}
COPY . .
CMD ["sh", "-c", "python -m pytest tests -q && python run_all_experiments.py && python manuscript/build_manuscript.py && python make_reports.py && python make_manifest.py && mkdir -p out && cp -r results tables figures reports manuscript/*.docx SHA256SUMS.txt out/"]
