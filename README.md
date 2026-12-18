# NebulaChaosPat-Ω

Source code, results and manuscript sources for the article *Multiscale motif-driven Kuramoto–Sivashinsky
dynamics: Hermitian symmetry, aligned anisotropy and exact Shapley attribution* by Mehmet Baygin, Sengul Dogan
and Turker Tuncer (corresponding author: Sengul Dogan).

An astronomical image is coded by eight geometric motif families at three scales. The families form an
interaction graph, the graph is lifted to a positive semidefinite diffusion tensor with explainable weights, and
the tensor is inserted into a Kuramoto–Sivashinsky equation (NITE-Ω). The numerical solver is verified first;
the effect of the tensor is then measured against controls on paired seeds.

## What the results do not claim

- The simulated fields are not models of nebular plasma. The image is used as a source of oriented geometry
  (observation-inspired nonlinear dynamics).
- Every Lyapunov exponent is a finite-time quantity over a stated window.
- Boundedness is proved only with cubic saturation above the threshold of Proposition 5; without it,
  boundedness is a numerical observation.
- The raw bits are deterministic and are not suitable for cryptographic use. Passing statistical tests is not a
  security proof; SHA-256 passes the same tests on a counter that has no entropy.

## Layout

| Path | Content |
|---|---|
| `config.yaml` | every parameter, tolerance, decision rule and seed list (fixed before the runs) |
| `run_all_experiments.py` | single entry point: validation gate, experiments, tables, figures |
| `src/spectral_solver.py` | Fourier–Galerkin ETDRK4 solver with exact Hermitian symmetry, tangent map, diagnostics |
| `src/reference_solver.py` | independent IMEX-CNAB2 solver and FFT-free high-accuracy reference |
| `src/validation_suite.py` | numerical validation tests with tolerances read from `config.yaml` |
| `src/motif_extractor.py`, `multiscale_tensor.py`, `motif_graph.py`, `adaptive_tensor.py` | motif coding, tensors, graph lift, adaptive weights |
| `src/chaos_analysis.py`, `topology_analysis.py`, `complexity_index.py`, `randomness_analysis.py` | Lyapunov analysis and regime classifier, persistent homology, CCI-Ω, raw bits |
| `src/nist_sp800_22.py` | independent implementation of the fifteen tests of NIST SP 800-22 with the two decision criteria |
| `src/explainability.py`, `statistical_analysis.py`, `experiments.py`, `analysis.py`, `visualization.py` | observables, controls, statistics, experiment drivers, tables, figures |
| `tests/` | unit tests (`python -m pytest tests -q`) |
| `data/` | working observations, acquisition log |
| `results/` | raw results (JSON, NPZ); `manuscript_values.json` holds every number used in the text |
| `tables/`, `figures/` | CSV tables and 600 dpi figures built from `results/` |
| `manuscript/` | text parts with value markers, reference builder, Word builders; the REV2 markup and build scripts are in `manuscript/revision/build_sources` (included in the Supplementary Software package; the public repository omits `manuscript/` until publication) |
| `reports/` | validation report, gate report, reproducibility report |
| `logs/` | console logs of the runs |
| `SHA256SUMS.txt` | SHA-256 digest of every file |

## Reproduction

```bash
pip install -r requirements.txt
python -m pytest tests -q
python run_all_experiments.py              # every stage, including the additional analyses; many hours on few cores
python manuscript/build_manuscript.py      # needs pandoc
python manuscript/build_manuscript.py short   # short manuscript (solver pitfall, imprint, linear law) from the same results
python make_manifest.py
```

Single stages can be named, for example `python run_all_experiments.py tensors tables figures`. The stages are
validation, timestep, pitfall, long, stabilisers, development, tensors, ablation, spectrum, regions, sensitivity,
matching, cci, bits, explain, bound, transfer, nist, product, resolution, shapley, local, aligned, finescale,
fields, additional, tables and figures. The experiment stages do not
start unless `results/validation.json` reports that every mandatory test passed.

The stages `resolution` (grids of 64, 128 and 256 points, a doubled domain, the parameters a, b and λ, and a
deterministic refinement test), `shapley` (exact Shapley values and interaction indices over all coalitions of the
motif families in four regions) and `local` (local maps of tensor and field) address robustness and attribution.
`aligned` is the test of motif gating whose decision rule is fixed in `config.yaml` (`aligned_motif_test`),
`finescale` its control for the integration scale, and `fields` the confirmation on sixteen independent AllWISE
fields with the three hypotheses of `config.yaml` (`confirmation_fields`). The `fields` stage is resumable: it
writes one checkpoint per field.

A clean environment is described by `Dockerfile` and two lock files (Python 3.13). `requirements-lock.txt` pins the
environment of the original analyses, and `requirements-additional-lock.txt` the environment of the additional
analyses (it differs only in OpenCV 5.1.0 and PyYAML 6.0.1). The same Dockerfile builds either one:

```bash
docker build -t nebulachaospat-omega .                                                   # original analyses
docker build --build-arg LOCK=requirements-additional-lock.txt -t nebulachaospat-omega-add .  # additional analyses
docker run --rm -v "$PWD/out:/work/out" nebulachaospat-omega
```

The `product` stage runs one exploratory variant (multiplicative instead of averaged weights) that was added
after the primary analysis; it is labelled exploratory in every table and in the manuscript.

Persistent homology uses GUDHI. Without GUDHI the code falls back to an exact union-find computation of H0 and
returns empty H1 diagrams, so the `explain` and `figures` stages should be run with GUDHI installed.

The frames used for the raw-bit study (about 0.5 GB) are regenerated by the `bits` stage and are not stored.
The fifteen tests of NIST SP 800-22 are implemented in `src/nist_sp800_22.py`, are checked against the worked
examples of the standard in `tests/test_nist.py` and are applied by the `nist` stage to 100 sequences of 10⁶
bits per stream. The executable distributed by NIST is not bundled and was not run;
`tools/run_official_sts.sh` builds it from a public mirror and runs it on the streams written to `results/nist/`
(two text streams of 10⁸ bits, regenerated by the `bits` and `nist` stages and not stored in the archive).

## Data

| Observation | File | Source |
|---|---|---|
| Crab Nebula, JWST NIRCam + MIRI release composite (luma, 8× area-averaged) | `data/observation_crab.npz` | NASA, ESA, CSA, STScI, T. Temim (Princeton University) |
| Horsehead Nebula, DSS2 red (UK Schmidt, SERC-ER) | `data/horsehead_dss2_red.fits` | STScI Digitized Sky Survey, copy in the astropy-data repository |
| W5 region, WISE 12 μm | `data/w5_wise_12um.fits` | NASA/IPAC WISE all-sky release, copy in the glue-example-data repository |
| Sixteen AllWISE W3 (12 μm) fields of 1°, one per nebula | `data/allwise/*.fits`, positions and digests in `data/allwise/fields.json` | AllWISE (NASA/IPAC); HiPS `CDS/P/allWISE/W3` through the hips2fits service of the CDS, Strasbourg |

`data/acquisition_log.json` records every access attempt, and `results/dataset_manifest.json` the digests,
regions and preprocessing. No synthetic image is used in place of an observation.

## Conventions

Array axis 0 is y and axis 1 is x. An orientation φ is measured from +x towards +y, e = (cos φ, sin φ) is the
local iso-intensity direction and n = (−sin φ, cos φ) its normal. The state of the solver is the half spectrum
`rfft2(u)`; leading axes are a batch of independent trajectories.

## Licence

The code is released under the MIT License (`LICENSE`), copyright 2026 Mehmet Baygin, Sengul Dogan and Turker
Tuncer. The observation files in `data/` are third-party products and are not covered by this licence; they
remain subject to the terms and credit requirements of their providers (see Data above).

## Post-hoc audit of the archived runs

`python tools/revision_audit.py` regenerates the finite-time sensitivity verification and the post-hoc field
robustness table (Section S1.7, Table S27) directly from the archived simulations. The same audit runs at the end
of `run_all_experiments.py`. The original experiment files are not changed.

## Additional robustness analyses (R1, R1M, R2–R7)

`src/experiments_revision.py` runs the robustness analyses that were specified after the original results were
known, so the manuscript reports them as robustness analyses and not as confirmatory tests (Table S46 registers the
status of every analysis). `tools/additional_stats.py` summarizes them (location and hierarchical bootstraps,
masked Q3/Q6, zero-gradient counts, Shapley equivalence margins) in `results/revision/additional_summary.json`
and draws Figure 11. Both run in the stage `additional` of `run_all_experiments.py`.

| Stage | Analysis | Output in `results/revision/` | Reported in |
|---|---|---|---|
| R1 | Native-resolution, coherence-weighted, multiscale and concentration-matched structure tensors; motif tensors extracted on the 64-point grid; six alignment indices Q1–Q6 (orientation × pixel weight) | `R1_*.json` (28 locations) | Section 3.9, Table 14, Figure 11, Tables S38–S39 |
| R1M | Q3 and Q6 restricted to pixels with non-zero observed gradient (same mask in numerator and denominator), with zero-gradient counts | `R1M_*.json` | Sections 2.6 and 3.9, Table S39 |
| R2 | Trace-spectrum-matched IAAFT surrogate of the full tensor (trace and complex deviator) beside the phase-randomized and block-shuffled surrogates, with spectral errors | `R2_surrogates.json` | Table S40, Figure S7 |
| R3 | Time step 0.05, 0.1 and 0.2 for six models in four regions | `R3_timestep.json` | Section 3.10, Table S41 |
| R4 | Grids of 64, 128 and 256 points for six models | `R4_resolution.json` | Section 3.10, Table S42 |
| R5 | Exact Shapley values and interaction indices with 20 seeds in four regions | `R5_*.json` | Section 3.5, Tables S43 and S44 |
| R6 | Proposition 8 with a real motif tensor at N = 64 | `R6_response.json` | Table S45 |
| R7 | Unprotected runs checked every time unit | `R7_unprotected.json` | Section 3.2, Table 5 |

```bash
python src/experiments_revision.py ALL     # R1 R1M R2 R3 R4 R5 R6 R7; about 4 h on 4 cores
python tools/additional_stats.py
```

These runs used Python 3.13.18 with `requirements-additional-lock.txt`. The archived `results/*.json` files of the
original analysis were not changed.
