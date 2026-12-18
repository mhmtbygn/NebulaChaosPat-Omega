# Validation report

Tolerances were written to `config.yaml` before the suite was run and were not changed afterwards.

Tests run: 20. Passed: 20. Mandatory tests all passed: True. Run time: 582 s.

| Test | Outcome | Check | Tolerance |
|---|---|---|---|
| V01 | PASS | Fourier differentiation (both axes, Laplacian, band edge) | `1e-12` |
| V02 | PASS | Hermitian symmetry at the initial state, the ETDRK4 stages and every step (2000 steps) | `1e-14` |
| V03 | PASS | Parseval identity and physical against Fourier energy | `1e-12` |
| V04 | PASS | Mean conservation (ETDRK4, T = 200; IMEX-CNAB2, T = 20) | `1e-12` |
| V05 | PASS | Energy balance: budget terms against <u u_t> and against dE/dt | `[1e-12, 1e-06]` |
| V06 | PASS | Anisotropic diffusion: mode decay and Gaussian covariance Sigma0 + 2 gamma A t | `[1e-08, 1e-06]` |
| V07 | PASS | Constant-tensor dispersion relation at four modes | `1e-06` |
| V08 | PASS | Variable-tensor spectral bound, operator symmetry and dissipativity of the tensor term | `[1e-10, 1e-10]` |
| V09 | PASS | Manufactured solution of the full equation (variable tensor, damping, cubic term) | `1e-06` |
| V10 | PASS | Grid convergence (N = 12, 16, 24, 32; spectral decay) | `1e-06` |
| V11 | PASS | Time-step convergence: observed order of ETDRK4 and IMEX-CNAB2 | `[[3.7, 4.5], [1.8, 2.3]]` |
| V12 | PASS | Rotational consistency: transposition, reflection and 90-degree rotation of field and tensor (T = 20) | `1e-09` |
| V14a | PASS | Independent solver agreement, trajectories (T = 10): ETDRK4, IMEX-CNAB2 and the FFT-free DOP853 reference | `[1e-06, 0.001]` |
| V15 | PASS | Nonlinear aliasing: quadratic term (2/3 rule) and cubic term (3N/2 padding) against a 4N grid | `1e-12` |
| V16 | PASS | ETDRK4 coefficients: real, accurate against 40-digit evaluation, bounded propagator | `1e-12` |
| V17 | PASS | Unprotected half-spectrum integration: anti-Hermitian ghost grows at the linear rate and triggers a spurious collapse flag | `0.02` |
| V19 | PASS | Largest exponent: tangent map against finite differences | `0.001` |
| V20 | PASS | Positive semidefinite tensors, trace matching, non-negative mass-conserving graph kernel, dynamic tensor | `1e-12` |
| V13 | PASS | Long-term numerical stability to t = 5000 (KS, NITE with structure tensor, NITE-Omega with M8 and mu = 0.1; seed 1) | `{"T": 5000, "hermitian": 1e-14, "parseval": 1e-12, "mean": 1e-10, "energy_max_over_median": 10.0}` |
| V14b | PASS | Independent solver agreement, statistics over t = 100-1100 (four seeds): energy and shell spectrum (|k| <= 1.4) | `{"mean_energy_rel": 0.05, "energy_std_rel": 0.25, "spectrum_dex": 0.15}` |

## Metrics

### V01 Fourier differentiation (both axes, Laplacian, band edge)

```json
{
 "max_error": 2.0448270590671848e-13
}
```

### V02 Hermitian symmetry at the initial state, the ETDRK4 stages and every step (2000 steps)

```json
{
 "initial": 0.0,
 "worst": 0.0,
 "nyquist_max": 0.0,
 "out_of_band_max": 0.0
}
```

### V03 Parseval identity and physical against Fourier energy

```json
{
 "parseval_defect": 1.1277523772937233e-16,
 "energy_rel_diff": 0.0
}
```

### V04 Mean conservation (ETDRK4, T = 200; IMEX-CNAB2, T = 20)

```json
{
 "etdrk4_max_mean": 2.0816681711721685e-17,
 "cnab2_mean": 3.2959746043559335e-17,
 "cnab2_max_imag_rel": 1.3794398943150167e-15
}
```

### V05 Energy balance: budget terms against <u u_t> and against dE/dt

```json
{
 "identity_rel": 9.607933698983177e-17,
 "time_derivative_rel": 4.125646730343376e-14,
 "terms": {
  "production": 0.025022823226494545,
  "hyperdissipation": -0.01089755009161033,
  "nonlinear": 0.00041160309759039835,
  "tensor": -0.0018086652247478,
  "damping": -0.0064261492846185465,
  "cubic": -0.0005709965099306658
 }
}
```

### V06 Anisotropic diffusion: mode decay and Gaussian covariance Sigma0 + 2 gamma A t

```json
{
 "mode_rel_error": 1.7515673603523627e-14,
 "covariance_rel_error": 1.7786819927219149e-10
}
```

### V07 Constant-tensor dispersion relation at four modes

```json
{
 "max_abs_error": 5.484057652438423e-12,
 "modes": [
  [
   3,
   0,
   0.039839783192874345,
   0.03983978319288395
  ],
  [
   0,
   4,
   0.04381847195630015,
   0.0438184719562919
  ],
  [
   2,
   3,
   0.013134927099135829,
   0.013134927099144881
  ],
  [
   5,
   -4,
   -1.1971388445034932,
   -1.1971388445089772
  ]
 ]
}
```

### V08 Variable-tensor spectral bound, operator symmetry and dissipativity of the tensor term

```json
{
 "ST": {
  "lambda_max": 0.229425176368273,
  "lower": 0.07812754354305279,
  "upper": 0.24997785246983956,
  "a_min": 8.272062464814711e-05,
  "a_max": 0.87652731297349,
  "symmetry_defect": 3.8817865875782227e-16,
  "tensor_quadratic_form": -3.4402957992498564,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 },
 "M8": {
  "lambda_max": 0.22060830107781146,
  "lower": 0.13588265192163604,
  "upper": 0.249921518895816,
  "a_min": 0.00030751951789581566,
  "a_max": 0.5240262503519046,
  "symmetry_defect": 3.3459524368204646e-16,
  "tensor_quadratic_form": -3.2765795345150224,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 },
 "MS": {
  "lambda_max": 0.21878773421382836,
  "lower": 0.1302754770129977,
  "upper": 0.24929456876003547,
  "a_min": 0.002809361431673485,
  "a_max": 0.5551291348117521,
  "symmetry_defect": 4.481586213756977e-16,
  "tensor_quadratic_form": -3.0724693193364496,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 },
 "GR": {
  "lambda_max": 0.21337308465534408,
  "lower": 0.14751216962149727,
  "upper": 0.24016437373858182,
  "a_min": 0.039243366756830406,
  "a_max": 0.46369644562668455,
  "symmetry_defect": 3.645819418097875e-16,
  "tensor_quadratic_form": -3.105096972143365,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 },
 "AD": {
  "lambda_max": 0.2198848102356749,
  "lower": 0.10326019638378325,
  "upper": 0.24918672343227266,
  "a_min": 0.0032397177643443964,
  "a_max": 0.7135532244042245,
  "symmetry_defect": 3.9133617661318216e-16,
  "tensor_quadratic_form": -3.1247440106473015,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 },
 "FULL": {
  "lambda_max": 0.21499660630212566,
  "lower": 0.12176008698244123,
  "upper": 0.2420137644562727,
  "a_min": 0.031863380776430396,
  "a_max": 0.6042122649563006,
  "symmetry_defect": 3.1248438079394295e-16,
  "tensor_quadratic_form": -3.1451814393738484,
  "n_modes": 1848,
  "n_unstable": 68,
  "orthonormality_defect": 2.5396351688300456e-15
 }
}
```

### V09 Manufactured solution of the full equation (variable tensor, damping, cubic term)

```json
{
 "rel_L2_error": 5.591014151834857e-13
}
```

### V10 Grid convergence (N = 12, 16, 24, 32; spectral decay)

```json
{
 "errors": {
  "12": 0.002589818486542472,
  "16": 2.124702128201112e-05,
  "24": 9.366057767816014e-08,
  "32": 1.1712756792911202e-11
 }
}
```

### V11 Time-step convergence: observed order of ETDRK4 and IMEX-CNAB2

```json
{
 "etdrk4_errors": {
  "0.1": 5.63742455841694e-09,
  "0.05": 3.5080297497578396e-10,
  "0.025": 2.1877290490230573e-11,
  "0.0125": 1.3646886341064705e-12
 },
 "etdrk4_order": 4.003990105155473,
 "cnab2_errors": {
  "0.02": 1.9293394495427874e-05,
  "0.01": 4.818593558856353e-06,
  "0.005": 1.204051158527549e-06,
  "0.0025": 3.0093796735938086e-07
 },
 "cnab2_order": 2.0008206578306704
}
```

### V12 Rotational consistency: transposition, reflection and 90-degree rotation of field and tensor (T = 20)

```json
{
 "transpose": 9.361240795408985e-16,
 "reflection": 6.808175123933808e-16,
 "rotation_90": 7.020930596556739e-16
}
```

### V14a Independent solver agreement, trajectories (T = 10): ETDRK4, IMEX-CNAB2 and the FFT-free DOP853 reference

```json
{
 "KS": {
  "etdrk4_vs_reference": 2.0757253109809913e-10,
  "cnab2_vs_reference": 9.57920422075399e-07,
  "reference_rhs_evaluations": 1802,
  "cnab2_max_imag_rel": 4.2661828861292677e-16
 },
 "full": {
  "etdrk4_vs_reference": 3.3424370813191574e-12,
  "cnab2_vs_reference": 4.244562758665584e-08,
  "reference_rhs_evaluations": 1226,
  "cnab2_max_imag_rel": 4.386732779532151e-16
 }
}
```

### V15 Nonlinear aliasing: quadratic term (2/3 rule) and cubic term (3N/2 padding) against a 4N grid

```json
{
 "quadratic_rel_error": 6.365414129432533e-16,
 "cubic_padded_rel_error": 8.73862195268549e-16,
 "cubic_unpadded_rel_error_negative_control": 0.22605309017769512
}
```

### V16 ETDRK4 coefficients: real, accurate against 40-digit evaluation, bounded propagator

```json
{
 "max_rel_error": 4.48652022005294e-13,
 "all_real": true,
 "max_exp_L_dt": 1.0053252861606272,
 "expected_max": 1.0053252861606272
}
```

### V17 Unprotected half-spectrum integration: anti-Hermitian ghost grows at the linear rate and triggers a spurious collapse flag

```json
{
 "KS": {
  "largest_linear_rate_kx0": 0.23634601321651288,
  "fitted_ghost_rate": 0.23634601321651347,
  "spurious_collapse_flag": {
   "t": 210,
   "highk_unweighted_fourier": 5.287157703731039e-10,
   "highk_physical": 0.0001584477184354328,
   "energy_physical": 7.236292065688623
  },
  "last_finite_t": 340
 },
 "NITE-ST": {
  "largest_linear_rate_kx0": 0.19627827747035978,
  "fitted_ghost_rate": 0.19627827747035775,
  "spurious_collapse_flag": {
   "t": 250,
   "highk_unweighted_fourier": 1.0212940039622451e-09,
   "highk_physical": 5.8719344269784045e-05,
   "energy_physical": 5.687511557651711
  },
  "last_finite_t": 420
 },
 "NITE-ST mu=0.1": {
  "largest_linear_rate_kx0": 0.09627827747035977,
  "fitted_ghost_rate": 0.09627827747035898,
  "spurious_collapse_flag": {
   "t": 480,
   "highk_unweighted_fourier": 5.789705758231535e-09,
   "highk_physical": 2.3442445571195856e-05,
   "energy_physical": 3.1700452246867554
  },
  "last_finite_t": 840
 }
}
```

### V19 Largest exponent: tangent map against finite differences

```json
{
 "tangent": [
  -0.02429388654630086,
  -0.02816658484569593
 ],
 "finite_difference": [
  -0.024293886815028767,
  -0.028166584963550102
 ],
 "max_abs_diff": 2.6872790798160295e-10
}
```

### V20 Positive semidefinite tensors, trace matching, non-negative mass-conserving graph kernel, dynamic tensor

```json
{
 "ST": {
  "min_eigenvalue": 8.272062464814711e-05,
  "mean_trace": 0.349371443975267
 },
 "M8": {
  "min_eigenvalue": 0.00030751951789581566,
  "mean_trace": 0.349371443975267
 },
 "MS": {
  "min_eigenvalue": 0.002809361431673485,
  "mean_trace": 0.349371443975267
 },
 "GR": {
  "min_eigenvalue": 0.039243366756830406,
  "mean_trace": 0.34937144397526687
 },
 "AD": {
  "min_eigenvalue": 0.0032397177643443964,
  "mean_trace": 0.3493714439752669
 },
 "FULL": {
  "min_eigenvalue": 0.031863380776430396,
  "mean_trace": 0.349371443975267
 },
 "random": {
  "min_eigenvalue": 0.0356436509212846,
  "mean_trace": 0.34937144397526687
 },
 "shuffled": {
  "min_eigenvalue": 0.031863380776430396,
  "mean_trace": 0.349371443975267
 },
 "phase-randomised": {
  "min_eigenvalue": -5.551115123125783e-17,
  "mean_trace": 0.349371443975267
 },
 "heat_kernel": {
  "min_entry": 0.0,
  "max_column_sum_error": 4.440892098500626e-16
 },
 "dynamic": {
  "min_eigenvalue": 0.02504434577350456,
  "max_trace": 0.3492395277451089
 }
}
```

### V13 Long-term numerical stability to t = 5000 (KS, NITE with structure tensor, NITE-Omega with M8 and mu = 0.1; seed 1)

```json
{
 "checkpoints": {
  "40": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 0.0,
   "mean_abs_max": 8.326672684688674e-17,
   "E": [
    5.62718549500606,
    4.328032236509651,
    1.4570582148194609
   ],
   "umax": 9.25697599739318,
   "highk": [
    0.00017466268214088806,
    0.0001254774853818866,
    1.076358958684474e-05
   ]
  },
  "160": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 1.5204835146528692e-16,
   "mean_abs_max": 5.551115123125783e-17,
   "E": [
    6.71208784466913,
    6.929363753870627,
    2.920710455393852
   ],
   "umax": 11.141713373350992,
   "highk": [
    0.00014827767791133833,
    7.137818514990851e-05,
    3.3531438102179976e-05
   ]
  },
  "400": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 1.9461984444650728e-16,
   "mean_abs_max": 1.1102230246251565e-16,
   "E": [
    5.155460068036742,
    6.160724003768536,
    2.281829024748419
   ],
   "umax": 9.75009370151249,
   "highk": [
    0.00019825312104592457,
    7.781509765866437e-05,
    2.4326940420628456e-05
   ]
  },
  "520": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 0.0,
   "mean_abs_max": 5.551115123125783e-17,
   "E": [
    7.279222728078237,
    4.837182525866655,
    1.5677990144988772
   ],
   "umax": 10.184337107446847,
   "highk": [
    0.00015340223150715225,
    0.00010589853069928162,
    1.8821870854019087e-05
   ]
  },
  "600": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 0.0,
   "mean_abs_max": 6.938893903907228e-17,
   "E": [
    6.24265138874027,
    6.2317132053145095,
    2.8654652493861965
   ],
   "umax": 10.266200340573064,
   "highk": [
    0.00016526782846010981,
    7.829740493288342e-05,
    2.538038796839116e-05
   ]
  },
  "1000": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 2.782192127415455e-16,
   "mean_abs_max": 5.551115123125783e-17,
   "E": [
    7.217433903207793,
    6.065857960066268,
    3.192369106892728
   ],
   "umax": 10.427406263093633,
   "highk": [
    0.0001666644880059999,
    7.824692116913276e-05,
    3.0850882552199844e-05
   ]
  },
  "1500": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 2.543728319100844e-16,
   "mean_abs_max": 2.7755575615628914e-17,
   "E": [
    6.983280510192834,
    6.2634260841181515,
    2.725606776495493
   ],
   "umax": 9.234560716591975,
   "highk": [
    0.00010687319546268402,
    8.509113406116323e-05,
    3.5608420525740276e-05
   ]
  },
  "3000": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 1.8963560738611557e-16,
   "mean_abs_max": 5.551115123125783e-17,
   "E": [
    5.951293582381513,
    4.683605742310369,
    2.20622827523206
   ],
   "umax": 9.59314975148573,
   "highk": [
    0.0001423556128417622,
    0.00010190865170493599,
    1.4528189139810619e-05
   ]
  },
  "5000": {
   "finite": true,
   "hermitian_defect": 0.0,
   "nyquist_max": 0.0,
   "out_of_band_max": 0.0,
   "parseval_defect": 1.548811050955674e-16,
   "mean_abs_max": 1.1102230246251565e-16,
   "E": [
    5.11644212624689,
    5.734582143845668,
    2.4550038403390966
   ],
   "umax": 8.19960144485076,
   "highk": [
    0.00021763351667236733,
    8.281217562732168e-05,
    4.210915652526809e-05
   ]
  }
 },
 "energy_max_over_median": [
  1.7848365556673582,
  2.034935572845509,
  1.6376464626362617
 ],
 "energy_median": [
  6.479888960055083,
  5.703598777657464,
  2.4146931202659454
 ]
}
```

### V14b Independent solver agreement, statistics over t = 100-1100 (four seeds): energy and shell spectrum (|k| <= 1.4)

```json
{
 "KS": {
  "mean_energy_etdrk4": 6.616236006345925,
  "mean_energy_cnab2": 6.662798446383736,
  "mean_energy_rel_diff": 0.007037602647963329,
  "energy_std_rel_diff": 0.020885328117789096,
  "spectrum_max_dex": 0.011381004112449643,
  "cnab2_max_imag_rel": 1.2581974254532835e-15
 },
 "NITE-ST": {
  "mean_energy_etdrk4": 5.944221415046382,
  "mean_energy_cnab2": 6.021076733108057,
  "mean_energy_rel_diff": 0.012929417108712328,
  "energy_std_rel_diff": 0.024957389225809447,
  "spectrum_max_dex": 0.01029959243350074,
  "cnab2_max_imag_rel": 1.2649958166290122e-15
 }
}
```

## Execution notes

The following events occurred while the suite was being brought into operation. No tolerance was changed in response to a result.

1. V11 (time-step convergence). In the first execution the step sizes were 0.08, 0.04, 0.02 and 0.01. The step 0.08 does not divide the comparison time T = 1, so that run ended at t = 0.96 and its error (1.1e-2) was a property of the test, not of the scheme; the fitted order was 10.6 and the test was recorded as FAIL. The other three errors (1.4e-10, 9.0e-12, 5.6e-13) had ratios of 16.0. The step list was replaced by 0.1, 0.05, 0.025 and 0.0125, which all divide T, and the test was repeated with the unchanged acceptance interval [3.7, 4.5]; the observed order is reported above.
2. V17 (unprotected integration). The growth rate of the anti-Hermitian part is fitted where its amplitude lies between 1e2 and 1e10, that is, after the fastest mode has become dominant. Fitting from t = 50 mixes two modes for the variable-tensor case and gave 0.186 against 0.196 in an exploratory run.
3. V08 (spectral bound). An iterative eigen-solver did not converge within several minutes in the first execution and was replaced, before any result was obtained, by the dense matrix of the operator in the real Fourier basis, which also gives the symmetry defect of the whole matrix and the number of unstable modes.
4. V21 (time-step study) was added to the suite before the production runs, with the statistical tolerances of V14; it selects the production step.
5. The fifteen tests of NIST SP 800-22 were implemented independently (src/nist_sp800_22.py) and checked against the worked examples of the standard (tests/test_nist.py). The executable of NIST, the SP 800-90B reference tool, TestU01 and PractRand were not executed (see the gate report).
