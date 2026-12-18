"""Single entry point.  `python run_all_experiments.py` runs every stage in order; stage names may be given.

Stages: validation, timestep, pitfall, long, stabilisers, development, tensors, ablation, spectrum, regions, sensitivity, matching,
cci, bits, explain, bound, transfer, nist, product, resolution, shapley, local, aligned, finescale, fields, additional, tables, figures, revision_audit.
The stage `additional` runs the additional robustness analyses R1, R1M and R2-R7 of src/experiments_revision.py (results/revision/)
and their summary tools/additional_stats.py (Figure 11),
so that one command reproduces every result of the article and its supplement.  The experiment stages refuse to start unless results/validation.json
reports that all mandatory tests passed.
"""
import sys, json, time, pathlib, subprocess
ROOT = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT / 'src'))
ORDER = ['validation', 'timestep', 'pitfall', 'long', 'stabilisers', 'development', 'tensors', 'ablation', 'spectrum', 'regions', 'sensitivity', 'matching', 'cci', 'bits', 'explain', 'bound', 'transfer', 'nist', 'product', 'resolution', 'shapley', 'local', 'aligned', 'finescale', 'fields', 'additional', 'tables', 'figures', 'revision_audit']


def gate():
    f = ROOT / 'results' / 'validation.json'
    if not f.exists() or not json.load(open(f))['summary']['all_mandatory_pass']:
        raise SystemExit('validation gate closed: run the validation stage and resolve every failure first')


def main(stages):
    import yaml
    for d in ('results', 'results/nist', 'tables', 'figures', 'logs'):          # a clean checkout has none of these
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    for st in stages:
        t0 = time.time(); print(f'=== {st}', flush=True)
        if st == 'validation':
            r = subprocess.run([sys.executable, str(ROOT / 'src' / 'validation_suite.py')])
            if r.returncode:
                raise SystemExit('validation failed')
            continue
        gate()
        import experiments as E, observation as ob, analysis as an
        cfg = yaml.safe_load(open(ROOT / 'config.yaml'))
        if st in ('long', 'stabilisers', 'development', 'tensors', 'ablation', 'spectrum', 'sensitivity', 'matching', 'product', 'resolution', 'local', 'aligned'):
            x, lab = ob.load_crab(); ctx = E.make_context(x, cfg['observation']['development_roi'], lab)
        if st == 'timestep': an.timestep_study()
        elif st == 'pitfall': an.pitfall_series()
        elif st == 'long': E.e1_long(ctx)
        elif st == 'stabilisers': E.e2_stabilisers(ctx)
        elif st == 'development': E.e0_development(ctx)
        elif st == 'tensors': E.e3_tensors(ctx, E.make_context(x, cfg['observation']['development_roi'], lab, scales=(1.0,)))
        elif st == 'ablation': E.e4_ablation(ctx)
        elif st == 'spectrum': E.e5_spectrum(ctx)
        elif st == 'regions': E.e6_regions(an.region_contexts())
        elif st == 'sensitivity': E.e7_sensitivity(ctx)
        elif st == 'matching': E.e8_matching(ctx)
        elif st == 'cci': an.cci_study()
        elif st == 'bits': an.bits_study()
        elif st == 'explain': an.explain_study()
        elif st == 'bound': an.bound_check()
        elif st == 'transfer': an.transfer_spectra()
        elif st == 'nist': an.nist_study()
        elif st == 'product': E.e9_product(ctx, an.region_contexts(write=False))
        elif st in ('resolution', 'shapley', 'local', 'aligned', 'finescale', 'fields'):
            import experiments_extra as X
            if st == 'resolution': X.e10_resolution(ctx)
            elif st == 'local': X.e12_local(ctx)
            elif st == 'aligned': X.e13_aligned(ctx, an.region_contexts(write=False))
            elif st == 'finescale': X.e14_finescale(an.region_contexts(write=False))
            elif st == 'fields': X.e15_fields()
            else:
                rc = an.region_contexts(write=False); pick = {('Crab', 'development'): range(1, 11), ('Crab', 'test 1'): range(1, 9), ('Horsehead', 'test 1'): range(1, 9), ('W5', 'test 1'): range(1, 9)}
                X.e11_shapley([(o, l, c, list(sd)) for o, l, c in rc for (k, lab), sd in pick.items() if o.startswith(k) and l == lab])
        elif st == 'additional':
            subprocess.run([sys.executable, str(ROOT / 'src' / 'experiments_revision.py'), 'ALL'], check=True)
            subprocess.run([sys.executable, str(ROOT / 'tools' / 'additional_stats.py')], check=True)
        elif st == 'revision_audit':
            subprocess.run([sys.executable, str(ROOT / 'tools' / 'revision_audit.py')], check=True)
        elif st == 'tables': an.make_tables()
        elif st == 'figures':
            import visualization as vz; vz.make_all()
        print(f'=== {st} done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ORDER)
