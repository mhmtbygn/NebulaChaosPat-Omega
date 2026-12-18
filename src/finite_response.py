"""Exact directional derivative of the static-tensor ETDRK4 map at fixed mean trace.
Not an infinite-time linear response estimator. B is a symmetric trace-preserving direction.
"""
import numpy as np


def step_tensor_response(s, v, w, B):
    if s.beta or s.efb[0] or s.forcing is not None or not s.enforce:
        raise ValueError('requires static protected solver, without feedback or forcing')
    if not np.isclose(np.mean(B[0] + B[2]), 0, atol=1e-13, rtol=0):
        raise ValueError('B must preserve mean trace (fixed ETDRK4 splitting)')
    def dn(z, dz):
        ux, uy = s.grad(z)
        fx, fy = B[0]*ux+B[1]*uy, B[1]*ux+B[2]*uy
        p = s.gamma*(1j*s.KX*s.to_hat(fx)+1j*s.KY*s.to_hat(fy))
        return s.project(s.tangent_nonlinear(s._base(z), dz)+p)
    n = s.nonlinear(v); d = dn(v,w)
    a = s.E2*v+s.Q*n; da = s.E2*w+s.Q*d
    na = s.nonlinear(a); dna = dn(a,da)
    b = s.E2*v+s.Q*na; db = s.E2*w+s.Q*dna
    nb = s.nonlinear(b); dnb = dn(b,db)
    c = s.E2*a+s.Q*(2*nb-n); dc = s.E2*da+s.Q*(2*dnb-d)
    nc = s.nonlinear(c); dnc = dn(c,dc)
    return (s.project(s.E*v+s.f1*n+2*s.f2*(na+nb)+s.f3*nc),
            s.project(s.E*w+s.f1*d+2*s.f2*(dna+dnb)+s.f3*dnc))


def alignment_response(ux, uy, dx, dy, weight, phi):
    """Directional derivative of Q for fixed observational weight and orientation."""
    c, s = np.cos(phi), np.sin(phi)
    a, b = c*ux+s*uy, -s*ux+c*uy
    da, db = c*dx+s*dy, -s*dx+c*dy
    den = np.sum(weight*(a*a+b*b), axis=(-2,-1))
    if np.any(den <= 0):
        raise ValueError('alignment denominator must be positive')
    q = np.sum(weight*(b*b-a*a), axis=(-2,-1))/den
    return 2*np.sum(weight*(b*db-a*da-q[...,None,None]*(a*da+b*db)), axis=(-2,-1))/den
