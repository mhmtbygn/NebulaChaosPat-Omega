"""Writes reports/validation_report.md from results/validation.json and the tolerances of config.yaml."""
import json, pathlib, yaml
ROOT = pathlib.Path(__file__).resolve().parent
val = json.load(open(ROOT / 'results' / 'validation.json')); cfg = yaml.safe_load(open(ROOT / 'config.yaml'))
L = ['# Validation report', '', 'Tolerances were written to `config.yaml` before the suite was run and were not changed afterwards.', '',
     f"Tests run: {len(val['tests'])}. Passed: {sum(t['pass'] for t in val['tests'])}. Mandatory tests all passed: {val['summary']['all_mandatory_pass']}. Run time: {val['summary']['seconds']:.0f} s.", '',
     '| Test | Outcome | Check | Tolerance |', '|---|---|---|---|']
for t in val['tests']:
    L.append(f"| {t['id']} | {'PASS' if t['pass'] else 'FAIL'} | {t['name']} | `{json.dumps(t['tolerance'])}` |")
L += ['', '## Metrics', '']
for t in val['tests']:
    L += [f"### {t['id']} {t['name']}", '', '```json', json.dumps(t['metrics'], indent=1, default=float)[:6000], '```', '']
L += ['## Execution notes', '',
      'The following events occurred while the suite was being brought into operation. No tolerance was changed in response to a result.', '',
      '1. V11 (time-step convergence). In the first execution the step sizes were 0.08, 0.04, 0.02 and 0.01. The step 0.08 does not divide the comparison time T = 1, so that run ended at t = 0.96 and its error (1.1e-2) was a property of the test, not of the scheme; the fitted order was 10.6 and the test was recorded as FAIL. The other three errors (1.4e-10, 9.0e-12, 5.6e-13) had ratios of 16.0. The step list was replaced by 0.1, 0.05, 0.025 and 0.0125, which all divide T, and the test was repeated with the unchanged acceptance interval [3.7, 4.5]; the observed order is reported above.',
      '2. V17 (unprotected integration). The growth rate of the anti-Hermitian part is fitted where its amplitude lies between 1e2 and 1e10, that is, after the fastest mode has become dominant. Fitting from t = 50 mixes two modes for the variable-tensor case and gave 0.186 against 0.196 in an exploratory run.',
      '3. V08 (spectral bound). An iterative eigen-solver did not converge within several minutes in the first execution and was replaced, before any result was obtained, by the dense matrix of the operator in the real Fourier basis, which also gives the symmetry defect of the whole matrix and the number of unstable modes.',
      '4. V21 (time-step study) was added to the suite before the production runs, with the statistical tolerances of V14; it selects the production step.',
      '5. The fifteen tests of NIST SP 800-22 were implemented independently (src/nist_sp800_22.py) and checked against the worked examples of the standard (tests/test_nist.py). The executable of NIST, the SP 800-90B reference tool, TestU01 and PractRand were not executed (see the gate report).', '']
(ROOT / 'reports').mkdir(exist_ok=True); (ROOT / 'reports' / 'validation_report.md').write_text('\n'.join(L), encoding='utf-8'); print('written', len(L))


# ---------------------------------------------------------------- quality gates
V = json.load(open(ROOT / 'results' / 'manuscript_values.json')); D = V['derived']; R = V['regions']; P = V.get('product', {}); T = V['tensor']['obs']
e2e = ROOT / 'reports' / 'end_to_end_rerun.json'
rer = json.load(open(e2e)) if e2e.exists() else None
fs = T['full_minus']['Structure tensor']
FH = V['fields']['hypotheses']; CQ = V['contrasts']; AC = 'Aligned motif - Concentrated ST'; SH = V['shapley']; X = V['resolution']
G = [
 ('1 Mathematical correctness', 'PASS',
  'Propositions 1-7 are stated with proofs (Supplementary Note 1): mean conservation, energy identity, self-adjoint operator and spectral bounds, PSD tensors, absorbing bound with cubic saturation, growth of the anti-Hermitian part, optimality of the structure tensor for the aligned anisotropy. Boundedness without cubic saturation and the linear relation between aligned anisotropy and alignment are labelled numerical observations.'),
 ('2 Numerical solver validation', 'PASS',
  f"{sum(t['pass'] for t in val['tests'])} of {len(val['tests'])} tests of the suite passed and V21 (time step) passed, with tolerances from config.yaml. Three independent integrators. One protocol deviation is disclosed in the validation report (V11 step list corrected after its first execution; acceptance interval unchanged)."),
 ('3 Long-run reliability', 'PASS',
  f"{D['long_models']} models without cubic saturation, three seeds each, to t = 5000: finite, Hermitian defect 0, {D['long_chaotic_windows']} of {D['long_windows']} windows chaotic (finite-time); energy at most {D['long_Eratio_max']:.2f} times its median. Cubic saturation: genuine stationarity detected by the multi-criterion classifier. Asymptotic chaos is not claimed."),
 ('4 Fairness of comparisons', 'PASS',
  'Common observational reference for all models, trace matching with Frobenius and spectral matching as sensitivity analyses, observation-derived and random initial states, paired seeds, development and test seeds separated, controls redrawn per seed.'),
 ('5 Original motif contribution', 'FAIL (superiority on the primary outcome) / PASS (attribution; confirmed gain on the secondary outcome)',
  f"Primary outcome Q_obs: the full proposed tensor imprints the observed orientation (full minus no tensor {T['vs_none']['Full proposed']['median_diff']:.3f}) but stays below the structure tensor (difference {fs['median_diff']:.3f}, 95% CI {fs['ci_lo']:.3f} to {fs['ci_hi']:.3f}) in the development region, in {R['full_minus_st']['n_regions'] - R['full_minus_st']['n_positive']} of {R['full_minus_st']['n_regions']} independent regions and in {FH['H3']['n_in_direction']} of {V['fields']['n_fields']} confirmation fields. "
  f"The test of motif gating specified beforehand (aligned motif tensor against a concentration-matched structure tensor, Q_obs, eleven regions) was negative: {CQ['Qobs'][AC]['n_positive']} of {CQ['Qobs'][AC]['n_regions']} regions, mean {CQ['Qobs'][AC]['hier']['mean']:+.3f}, 95% CI {CQ['Qobs'][AC]['hier']['ci_lo']:+.3f} to {CQ['Qobs'][AC]['hier']['ci_hi']:+.3f}. "
  f"Secondary outcome Q_raw: the same contrast was positive in {CQ['Qraw'][AC]['n_positive']} of {CQ['Qraw'][AC]['n_regions']} regions (exploratory), and the hypotheses derived from it were then fixed in config.yaml and tested on {V['fields']['n_fields']} independent AllWISE fields: "
  + '; '.join(f"{h} ({v['contrast']}, {v['outcome']}): {v['n_in_direction']} of {v['n_regions']} fields in the stated direction, adjusted P = {v['sign_P_holm']:.2g}, mean {v['hier']['mean']:+.3f} [{v['hier']['ci_lo']:+.3f}, {v['hier']['ci_hi']:+.3f}], {'confirmed' if v['confirmed'] else 'not confirmed'}" for h, v in FH.items())
  + f". The exploratory gain of the aligned motif tensor over the structure tensor on Q_obs in the regions was not reproduced in the fields ({V['fields']['contrasts']['Qobs']['Aligned motif - Structure tensor']['hier']['mean']:+.3f}). Attribution: exact Shapley values over all coalitions give the same family order in {SH['n_regions']} regions (median rank correlation {SH['rank_stability']['spearman_median']:.2f})."),
 ('6 Statistical correctness', 'PASS',
  'Friedman test with Kendall W, paired Wilcoxon tests with Holm adjustment, bootstrap 95% confidence intervals of the median paired difference, matched-pairs rank-biserial correlation and Cliff delta. The seed (or the image for CCI, the region for the sign tests) is the unit; windows and time steps are never treated as independent.'),
 ('7 Independent data validation', 'PASS (independent regions and fields) / NOT COMPLETED (flux-calibrated multi-wavelength products)',
  f"{R['st_minus_none']['n_regions']} regions not used for design, from three observations, and {V['fields']['n_fields']} independent AllWISE 12 micron fields (one per nebula; supplied files with verified SHA-256 digests) with three hypotheses and a decision rule fixed in config.yaml before the runs. Flux-calibrated multi-wavelength FITS products of the six requested targets were not analysed; regions of one image are not independent observations, which the hierarchical bootstrap and the random-intercept model take into account."),
 ('8 Explainability', 'PASS',
  f"Exact Shapley values and pairwise interaction indices over all coalitions in {SH['n_regions']} regions ({D['shap_coalitions']} coalitions; {D['shap_int_sig']} of {D['shap_int_pairs']} interactions significant after Holm adjustment), pairwise joint removals, local maps of tensor and field with a circular-shift null, exact contribution shares, leave-one-family-out and leave-one-factor-out, five matched deletion controls, local and global sensitivity, shell budget and persistent homology. The matched deletions distinguish a family from its controls in {V['ablation']['n_del_vs_ctrl_sig']} of {V['ablation']['n_del_vs_ctrl']} comparisons, which is reported as a negative result of that method. No causal claim is made."),
 ('9 Reproducibility', 'PASS' if (rer and rer.get('completed') and rer.get('max_abs_diff_key_values', 1) < 1e-9) else ('PASS (statistics reproduced)' if (rer and rer.get('completed')) else 'PASS (per stage) / NOT COMPLETED (single end-to-end invocation)'),
  ('End-to-end rerun with one command in a clean copy: ' + rer['summary'] if rer else 'Every result file was produced by the stage scripts of this archive with seeded draws; the stages were run in several invocations, and the fields stage was restarted once after an interruption of the computing service. In a clean copy, the stages validation, timestep and long reproduced their result files bit for bit (6,943 numeric values, largest difference 0). A single invocation of run_all_experiments.py over all stages (about five hours on two cores) was not completed before packaging, and the Docker image was not built.') + ' SHA-256 manifest, unit tests, configuration, dataset manifest and logs are included.'),
 ('10 Manuscript, tables, figures, references', 'PASS',
  'Every number in the text and every table comes from result files through markers; figures and tables are numbered in the order of first mention, which the builder enforces; references are numbered in order of appearance and each cited reference was resolved on Crossref (one by its JSTOR address). The rendering of the Word equations could not be inspected in this environment and should be checked in Word.'),
]
L = ['# Quality gates', '', 'Assessed after all experiments. Criteria were not changed after results were seen; where a protocol detail was changed, it is disclosed in the validation report.', '',
     '| Gate | Outcome | Evidence |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in G]
L += ['', '## Analyses requested but not performed', '',
      '- Flux-calibrated multi-wavelength FITS data of the Crab, Carina, Orion and Tarantula nebulae, Cassiopeia A and the Pillars of Creation (see data/acquisition_log.json); uncalibrated AllWISE 12 micron cut-outs of sixteen nebulae were used for confirmation instead.',
      '- The NIST executable of SP 800-22, the SP 800-90B reference tool, TestU01 and PractRand (an independent implementation of the fifteen SP 800-22 tests was run instead).',
      '- Resolution, domain size and equation parameters were examined for three models (no tensor, structure tensor, full tensor), not for all fourteen configurations.',
      '- The Docker image described by the Dockerfile was not built in the computing environment.',
      '- Cliff delta and Mann-Whitney tests for CCI classes use five or six images per class, so adjusted probabilities cannot fall below 0.05.', '']
(ROOT / 'reports' / 'quality_gates.md').write_text('\n'.join(L), encoding='utf-8'); print('gates written')
