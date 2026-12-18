"""Post-hoc robustness audit of archived fields and new finite-time sensitivity check."""
import json, sys, pathlib, csv, hashlib
import numpy as np
from scipy.stats import binomtest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from spectral_solver import NITE
from finite_response import step_tensor_response, alignment_response
from explainability import q_obs


def fields():
    source=ROOT/'results/fields_study.json'; x=json.loads(source.read_text()); lookup={}
    for r in x['runs']:
        key=(r['tag'],r['name'],r['seed'])
        if key in lookup or not r['finite']: raise ValueError(f'invalid run {key}')
        lookup[key]=r
    tags=sorted({k[0] for k in lookup}); seeds=list(range(1,11)); assert len(tags)==16
    contrasts=[('H1','Aligned motif','Concentrated ST','Qraw',1),('H2','Hybrid','Structure tensor','Qraw',1),('H3','Full proposed','Structure tensor','Qobs',-1)]
    out={}; rows=[]
    for name,a,b,q,sgn in contrasts:
        A=np.array([[lookup[t,a,s][q] for s in seeds] for t in tags]); B=np.array([[lookup[t,b,s][q] for s in seeds] for t in tags]); assert np.isfinite(A).all() and np.isfinite(B).all()
        d=sgn*(A-B); fm=sgn*(np.median(A,axis=1)-np.median(B,axis=1)); pm=np.median(d,axis=1)
        loo=(fm.sum()-fm)/(len(fm)-1)
        # Leave out one common seed across all fields; preserve field as the unit.
        los=[sgn*(np.median(np.delete(A,j,axis=1),axis=1)-np.median(np.delete(B,j,axis=1),axis=1)) for j in range(10)]
        n=int((fm>0).sum()); ci=binomtest(n,len(fm)).proportion_ci(confidence_level=.95,method='exact')
        out[name]={'field_direction_count':n,'paired_median_direction_count':int((pm>0).sum()),'paired_run_direction_count':int((d>0).sum()),'paired_run_total':int(d.size),'mean_directional_field_median_difference':float(fm.mean()),'leave_one_field_mean_min':float(loo.min()),'leave_one_field_mean_max':float(loo.max()),'leave_one_seed_min_direction_count':int(min((v>0).sum() for v in los)),'leave_one_seed_mean_min':float(min(v.mean() for v in los)),'leave_one_seed_mean_max':float(max(v.mean() for v in los)),'exact_field_sign_ci':[ci.low,ci.high]}
        for t,f,p,r in zip(tags,fm,pm,d): rows.append([name,t.split("|")[-1],f"{f:.4f}",f"{p:.4f}",int((r>0).sum())])
    with (ROOT/'tables/S_revision_field_robustness.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['Hypothesis','Field','Directional difference of medians','Median directional paired difference','Paired seeds in direction']);wr.writerows(rows)
    return {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'post_hoc':True,'hypotheses':out}


def response():
    N=16; y,x=np.mgrid[0:N,0:N]*2*np.pi/N; z=np.zeros_like(x); one=np.ones_like(x)
    A=(.4*one,.03*np.sin(x+y),.3*one); B=(.1*np.cos(x),.05*np.sin(y),-.1*np.cos(x)); phi=.5*np.sin(x); weight=.5+.4*np.cos(y)**2
    s=NITE(N=N,L=16,gamma=.5,dt=.05,tensor=A,workers=1); ref={'phi':phi,'coh':weight}; runs=[]
    for seed in (1,2,3):
        initial=s.initial(None,[seed],delta=.25); v=initial.copy(); w=np.zeros_like(v)
        for _ in range(20): v,w=step_tensor_response(s,v,w,B)
        ux,uy=s.grad(v); dx,dy=s.grad(w); exact=float(alignment_response(ux,uy,dx,dy,weight,phi).item()); errs=[]
        for h in (1e-2,1e-3,1e-4,1e-5):
            sol=[NITE(N=N,L=16,gamma=.5,dt=.05,tensor=tuple(a+sign*h*b for a,b in zip(A,B)),workers=1) for sign in (1,-1)]
            vp,vm=[t.advance(initial.copy(),1.) for t in sol]; fd=(vp-vm)/(2*h); qfd=float(((q_obs(*s.grad(vp),ref)-q_obs(*s.grad(vm),ref))/(2*h)).item()); errs.append({'h':h,'state_relative_error':float(np.linalg.norm(fd-w)/np.linalg.norm(w)),'alignment_absolute_error':abs(qfd-exact)})
        assert errs[2]['state_relative_error']<1e-6 and errs[2]['alignment_absolute_error']<1e-8
        runs.append({'seed':seed,'directional_alignment_derivative':exact,'errors':errs})
    return {'N':N,'L':16,'T':1.,'dt':.05,'runs':runs,'passed':True}

if __name__=='__main__':
    out={'field_robustness':fields(),'finite_response':response()}; (ROOT/'results/revision_audit.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
