# Reproducibility report

Generated 2026-12-18 07:22 UTC.

## Environment (manifest-generation host, not original simulation environment)

- python: 3.13.18
- platform: Linux-6.18.44-fc-v2836-x86_64-with-glibc2.39
- numpy: 2.5.3
- scipy: 1.18.1
- matplotlib: 3.11.2
- scikit-image: 0.26.0
- opencv: 5.1.0
- pyyaml: 6.0.1
- gudhi: 3.13.0
- astropy: 8.0.3
- sympy: 1.14.0
- mpmath: 1.3.0

## One-command reproduction

```bash
pip install -r requirements.txt
python -m pytest tests -q
python run_all_experiments.py        # validation gate, all experiments, tables, figures
python manuscript/build_manuscript.py   # needs pandoc
python make_manifest.py
```

All random draws are seeded (config.yaml). Trajectories are deterministic for a fixed library build; on another build, round-off differences are amplified by the chaotic dynamics, so point values of single runs can differ while the statistics reported in the tables are expected to agree within their intervals.

## Validation gate

- tests run: 20; passed: 20; mandatory tests all passed: True

| Test | Outcome | Check |
|---|---|---|
| V01 | PASS | Fourier differentiation (both axes, Laplacian, band edge) |
| V02 | PASS | Hermitian symmetry at the initial state, the ETDRK4 stages and every step (2000 steps) |
| V03 | PASS | Parseval identity and physical against Fourier energy |
| V04 | PASS | Mean conservation (ETDRK4, T = 200; IMEX-CNAB2, T = 20) |
| V05 | PASS | Energy balance: budget terms against <u u_t> and against dE/dt |
| V06 | PASS | Anisotropic diffusion: mode decay and Gaussian covariance Sigma0 + 2 gamma A t |
| V07 | PASS | Constant-tensor dispersion relation at four modes |
| V08 | PASS | Variable-tensor spectral bound, operator symmetry and dissipativity of the tensor term |
| V09 | PASS | Manufactured solution of the full equation (variable tensor, damping, cubic term) |
| V10 | PASS | Grid convergence (N = 12, 16, 24, 32; spectral decay) |
| V11 | PASS | Time-step convergence: observed order of ETDRK4 and IMEX-CNAB2 |
| V12 | PASS | Rotational consistency: transposition, reflection and 90-degree rotation of field and tensor (T = 20) |
| V14a | PASS | Independent solver agreement, trajectories (T = 10): ETDRK4, IMEX-CNAB2 and the FFT-free DOP853 reference |
| V15 | PASS | Nonlinear aliasing: quadratic term (2/3 rule) and cubic term (3N/2 padding) against a 4N grid |
| V16 | PASS | ETDRK4 coefficients: real, accurate against 40-digit evaluation, bounded propagator |
| V17 | PASS | Unprotected half-spectrum integration: anti-Hermitian ghost grows at the linear rate and triggers a spurious collapse flag |
| V19 | PASS | Largest exponent: tangent map against finite differences |
| V20 | PASS | Positive semidefinite tensors, trace matching, non-negative mass-conserving graph kernel, dynamic tensor |
| V13 | PASS | Long-term numerical stability to t = 5000 (KS, NITE with structure tensor, NITE-Omega with M8 and mu = 0.1; seed 1) |
| V14b | PASS | Independent solver agreement, statistics over t = 100-1100 (four seeds): energy and shell spectrum (|k| <= 1.4) |

## Result files

- results/ablation.json (520735 bytes)
- results/aligned_study.json (410793 bytes)
- results/bits_study.json (17079 bytes)
- results/bound_check.json (2991 bytes)
- results/cci_study.json (89821 bytes)
- results/dataset_manifest.json (7271 bytes)
- results/development_feedback.json (11797 bytes)
- results/explain.json (26616 bytes)
- results/fields_study.json (668694 bytes)
- results/finescale_study.json (108499 bytes)
- results/local_maps.json (11026 bytes)
- results/long_runs.json (255843 bytes)
- results/lyapunov_spectrum.json (205370 bytes)
- results/manuscript_values.json (439107 bytes)
- results/matching_study.json (76021 bytes)
- results/nist_sp800_22.json (9733 bytes)
- results/product_study.json (89856 bytes)
- results/reference_check.json (38341 bytes)
- results/region_study.json (163854 bytes)
- results/resolution_study.json (101466 bytes)
- results/revision_audit.json (4585 bytes)
- results/sensitivity.json (190037 bytes)
- results/shapley_study.json (106532 bytes)
- results/stabilisers.json (102295 bytes)
- results/tensor_study.json (313236 bytes)
- results/timestep_study.json (5008 bytes)
- results/transfer_spectra.json (5416 bytes)
- results/validation.json (16693 bytes)
- results/validation_quick.json (11040 bytes)

## File manifest

SHA256SUMS.txt lists 254 files.
