# Final revision audit

## Newly executed checks

- All 31 unit tests passed on the revision host (see `logs/revision_pytest.log`); this includes three new tests.
- The finite-time tensor directional derivative was checked for three seeds and four perturbation sizes. At step size 0.0001 the maximum relative state error was 1.411e-10 and the maximum absolute alignment derivative error was 4.951e-13.
- Existing field data were reanalysed by matched seed, alternative median aggregation, leave-one-field-out and leave-one-seed-out; see `results/revision_audit.json` and Table S27. This is post-hoc robustness, not new data collection.
- All original archived result files were compared byte-for-byte with the input archive: 32 unchanged.
- Both Word documents were rebuilt from the manuscript sources and rendered via LibreOffice. Page-level visual overview and targeted inspection were performed; native Word equation objects and the original template were preserved.
- The manuscript builder registered 19 equations, 10 main figures, 12 main tables, 6 supplementary figures, 34 supplementary tables and 55 references.

## Remaining scientific and submission limits

- No new long-duration or flux-calibrated multi-wavelength simulation was performed; the full tensor remains below the structure tensor on the original primary outcome. No infinite-time linear-response law or new motif superiority is claimed.
- Docker was not available; the original exact environment lock was not installed. GUDHI and Astropy are missing on the revision host. The archived full experiment results were not independently rerun in one invocation. `original_environment_report.md` preserves the original reported environment; the current manifest report identifies the revision host.
- The 55 references were retained and their numbering was rebuilt, but external DOI metadata was not independently reverified in this revision.
- Author contributions and funding still require author confirmation. The AI-use disclosure was edited to reflect assistance. The source licence and public repository deposit remain author decisions.
