"""NITE-Omega: Fourier-Galerkin ETDRK4 solver with exact Hermitian symmetry.

Equation on the periodic square [0, L)^2 (u real, <.> spatial mean):

    u_t = -a Lap u - b Lap^2 u - (lam/2)(|grad u|^2 - <|grad u|^2>) + gamma div(A grad u)
          - mu (u - <u>) - eta (u^3 - <u^3>) - m_low P_low u - kappa max(0, E/E0 - 1)(u - <u>) + f

A = (1 - beta) A_obs(x) + beta tau_fb A_dyn[u](x, t) is positive semidefinite (PSD); A_dyn is the smooth
structure tensor of the simulated field (see `dynamic_tensor`).  gamma = mu = eta = 0 gives Kuramoto-Sivashinsky.

Conventions.  Array axis -2 is y (rows), axis -1 is x (columns); the state is the half spectrum rfft2(u) with
shape (..., N, N//2 + 1); leading axes are a batch of independent trajectories, and gamma, mu, eta and the
tensor may differ per trajectory.

Hermitian symmetry.  In the half-spectrum layout the columns kx = 0 and kx = N/2 hold both k and -k.  Their
anti-Hermitian part c(ky) - conj(c(-ky)) is invisible to irfft2 but is propagated by exp(L dt), so on linearly
unstable ky it grows from round-off at the linear rate.  Here every nonlinear output and every state is
projected onto the Hermitian subspace (`project`), the Nyquist lines are removed and the state is confined to
the 2/3-dealiased band, which keeps the symmetry exact to the bit.  `enforce_hermitian=False` reproduces the
unprotected integration for the demonstration in the validation suite.
"""
import numpy as np
from scipy import fft as sfft


def tensor_from(coh, phi):
    """A = c e e^T for orientation phi (from +x towards +y) and coherence c >= 0."""
    c, s = np.cos(phi), np.sin(phi)
    return coh * c * c, coh * c * s, coh * s * s


def _col(x):
    x = np.asarray(x, float)
    return x.reshape(x.shape + (1, 1)) if x.ndim else float(x)


class NITE:
    def __init__(self, N=64, L=32.0, a=1.0, b=1.0, lam=1.0, gamma=0.0, mu=0.0, eta=0.0, tensor=None, dt=0.05,
                 lowk=(0.0, 0.0), efb=(0.0, 1.0), beta=0.0, fb_rho=1.0, fb_eps=1e-3, fb_trace=0.0,
                 enforce_hermitian=True, cubic_pad=True, contour_points=64, forcing=None, workers=2):
        self.N, self.L, self.dt, self.a, self.b, self.lam = N, L, dt, a, b, lam
        self.gamma, self.mu, self.eta = _col(gamma), _col(mu), _col(eta)
        self.lowk, self.efb, self.beta = lowk, efb, beta
        self.fb_eps, self.fb_trace = fb_eps, fb_trace
        self.enforce, self.cubic_pad, self.forcing, self.workers = enforce_hermitian, cubic_pad, forcing, workers
        self.ky = 2 * np.pi / L * sfft.fftfreq(N, 1.0 / N)
        self.kx = 2 * np.pi / L * sfft.rfftfreq(N, 1.0 / N)
        self.KY, self.KX = np.meshgrid(self.ky, self.kx, indexing='ij')
        self.K2 = self.KX ** 2 + self.KY ** 2
        ny, nx = np.meshgrid(sfft.fftfreq(N, 1.0 / N), sfft.rfftfreq(N, 1.0 / N), indexing='ij')
        self.Kcut = (N - 1) // 3                                   # 3 K < N: exact for quadratic products
        self.mask = ((np.abs(ny) <= self.Kcut) & (np.abs(nx) <= self.Kcut)).astype(float)
        self.M = 2 * ((4 * self.Kcut + 3) // 2 + 1) if cubic_pad else N   # M > 4 K: exact for cubic products
        self.M = max(self.M, 3 * N // 2 + (3 * N // 2) % 2) if cubic_pad else N
        self._neg = (-np.arange(N)) % N
        self.pw = np.where((nx == 0) | (nx == N // 2), 1.0, 2.0)   # Parseval weights of the half spectrum
        if tensor is None:
            z = np.zeros((N, N)); tensor = (z, z, z)
        self.Axx, self.Axy, self.Ayy = [(1.0 - beta) * np.asarray(t, float) for t in tensor]
        self.abar = np.mean(self.Axx + self.Ayy, axis=(-2, -1), keepdims=True) / 2.0 + beta * fb_trace / 2.0
        if np.ndim(self.abar) and self.abar.shape[:-2] == ():
            self.abar = float(np.asarray(self.abar).item())
        nz = (self.K2 > 0)
        self.Lin = (a * self.K2 - b * self.K2 ** 2 - self.gamma * self.abar * self.K2 - self.mu * nz
                    - lowk[0] * (nz & (self.K2 < lowk[1] ** 2)))
        self.has_tensor = bool(np.any(self.gamma != 0))
        self.has_cubic = bool(np.any(self.eta != 0))
        if beta:
            x = np.minimum(np.arange(N), N - np.arange(N)) * (L / N)
            g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * fb_rho ** 2)); g /= g.sum()
            self._ghat = sfft.rfft2(g).real                        # DFT of a non-negative periodic kernel
        self._coeffs(contour_points)

    # ------------------------------------------------------------------ ETDRK4 coefficients
    def _coeffs(self, M):
        """Kassam-Trefethen contour means; L is real, so the upper half circle and the real part suffice."""
        h = self.dt
        z, inv = np.unique(h * self.Lin, return_inverse=True)
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = z[:, None] + r[None, :]
        back = lambda q: (h * np.real(np.mean(q, axis=1)))[inv].reshape(np.shape(self.Lin))
        self.E, self.E2 = np.exp(h * self.Lin), np.exp(h * self.Lin / 2)
        self.Q = back((np.exp(LR / 2) - 1) / LR)
        self.f1 = back((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3)
        self.f2 = back((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3)
        self.f3 = back((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3)

    # ------------------------------------------------------------------ transforms and projection
    def to_hat(self, u):
        return sfft.rfft2(u, workers=self.workers)

    def to_real(self, v):
        return sfft.irfft2(v, s=(self.N, self.N), workers=self.workers)

    def project(self, v):
        """Galerkin band, zero Nyquist lines, zero mean-mode imaginary part, exact Hermitian kx = 0 column."""
        if not self.enforce:
            return v
        v = v * self.mask
        c = v[..., :, 0]
        v[..., :, 0] = 0.5 * (c + np.conj(c[..., self._neg]))
        return v

    def hermitian_defect(self, v):
        """max |c(ky) - conj(c(-ky))| / 2 on the kx = 0 and kx = N/2 columns, relative to max |v|."""
        d = 0.0
        for j in (0, -1):
            c = v[..., :, j]
            d = max(d, float(np.abs(0.5 * (c - np.conj(c[..., self._neg]))).max()))
        return d / max(float(np.abs(v).max()), 1e-300)

    def grad(self, v):
        """(u_x, u_y) with x = axis -1 and y = axis -2."""
        return self.to_real(1j * self.KX * v), self.to_real(1j * self.KY * v)

    def _pad(self, v):
        N, M = self.N, self.M
        if M == N:
            return self.to_real(v)
        w = np.zeros(v.shape[:-2] + (M, M // 2 + 1), complex); h = N // 2
        w[..., :h, :h] = v[..., :h, :h]; w[..., -h + 1:, :h] = v[..., -h + 1:, :h]
        return sfft.irfft2(w, s=(M, M), workers=self.workers) * (M / N) ** 2

    def _unpad(self, f):
        N, M = self.N, self.M
        if M == N:
            return self.to_hat(f)
        w = sfft.rfft2(f, workers=self.workers) * (N / M) ** 2; h = N // 2
        v = np.zeros(f.shape[:-2] + (N, N // 2 + 1), complex)
        v[..., :h, :h] = w[..., :h, :h]; v[..., -h + 1:, :h] = w[..., -h + 1:, :h]
        return v

    def cube_hat(self, v):
        """Galerkin projection of u^3 (exact with padding, collocation without)."""
        return self._unpad(self._pad(v) ** 3)

    # ------------------------------------------------------------------ tensor
    def dynamic_tensor(self, ux, uy):
        """tau_fb (tr(J) I - J) / (tr(J) + eps <tr J>),  J = G_rho * (grad u grad u^T).

        G_rho is a non-negative periodic kernel, so J is a non-negative average of rank-one PSD matrices and
        the result is PSD with trace below tau_fb; its principal axis is the local iso-line direction of u."""
        sm = lambda f: self.to_real(self.to_hat(f) * self._ghat)
        jxx, jxy, jyy = sm(ux * ux), sm(ux * uy), sm(uy * uy)
        tr = jxx + jyy
        s = self.fb_trace / (tr + self.fb_eps * tr.mean(axis=(-2, -1), keepdims=True) + 1e-300)
        return s * jyy, -s * jxy, s * jxx

    def tensor_now(self, ux=None, uy=None):
        if not self.beta:
            return self.Axx, self.Axy, self.Ayy
        dxx, dxy, dyy = self.dynamic_tensor(ux, uy)
        return self.Axx + self.beta * dxx, self.Axy + self.beta * dxy, self.Ayy + self.beta * dyy

    # ------------------------------------------------------------------ right-hand side
    def nonlinear(self, v, t=0.0):
        ux, uy = self.grad(v)
        out = self.to_hat(-0.5 * self.lam * (ux * ux + uy * uy))
        if self.has_tensor:
            axx, axy, ayy = self.tensor_now(ux, uy)
            fx = (axx - self.abar) * ux + axy * uy
            fy = axy * ux + (ayy - self.abar) * uy
            out = out + self.gamma * (1j * self.KX * self.to_hat(fx) + 1j * self.KY * self.to_hat(fy))
        if self.has_cubic:
            out = out - self.eta * self.cube_hat(v)
        if self.efb[0]:
            E = self.energy(v)[..., None, None]
            out = out - self.efb[0] * np.maximum(0.0, E / self.efb[1] - 1.0) * v
        if self.forcing is not None:
            out = out + self.to_hat(self.forcing(t))
        out[..., 0, 0] = 0.0
        if self.enforce:
            return self.project(out)
        return out * self.mask

    def linear_operator(self, v):
        """Linear part with the static tensor: (a k^2 - b k^4 - mu) u^ + gamma P div(A grad u)."""
        ux, uy = self.grad(v)
        fx = (self.Axx - self.abar) * ux + self.Axy * uy
        fy = self.Axy * ux + (self.Ayy - self.abar) * uy
        out = self.Lin * v + self.gamma * (1j * self.KX * self.to_hat(fx) + 1j * self.KY * self.to_hat(fy))
        out[..., 0, 0] = 0.0
        return self.project(out)

    def rhs(self, v, t=0.0):
        return self.Lin * v + self.nonlinear(v, t)

    def step(self, v, t=0.0):
        h = self.dt
        Nv = self.nonlinear(v, t); a = self.E2 * v + self.Q * Nv
        Na = self.nonlinear(a, t + h / 2); b = self.E2 * v + self.Q * Na
        Nb = self.nonlinear(b, t + h / 2); c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self.nonlinear(c, t + h)
        return self.project(self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3)

    def stage_defects(self, v):
        """Hermitian defect of the three ETDRK4 stages and of the new state (diagnostic)."""
        Nv = self.nonlinear(v); a = self.E2 * v + self.Q * Nv
        Na = self.nonlinear(a); b = self.E2 * v + self.Q * Na
        Nb = self.nonlinear(b); c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self.nonlinear(c)
        new = self.project(self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3)
        return [self.hermitian_defect(x) for x in (a, b, c, new)]

    def advance(self, v, T, t0=0.0):
        for i in range(int(round(T / self.dt))):
            v = self.step(v, t0 + i * self.dt)
        return v

    def initial(self, field, seeds, eps=0.1, delta=0.01):
        """eps * standardised field + delta * band-limited Gaussian noise, zero mean; one state per seed."""
        seeds = np.atleast_1d(seeds)
        z = 0.0 if field is None else (field - field.mean()) / (field.std() + 1e-12)
        xi = np.stack([np.random.default_rng(int(s)).standard_normal((self.N, self.N)) for s in seeds])
        v = self.to_hat(eps * z + delta * self.to_real(self.to_hat(xi) * self.mask))
        v[..., 0, 0] = 0.0
        return self.project(v) if self.enforce else v

    # ------------------------------------------------------------------ tangent dynamics (static tensor)
    def tangent_nonlinear(self, base, dv):
        ux, uy, u2p = base
        dx, dy = self.grad(dv)
        out = self.to_hat(-self.lam * (ux * dx + uy * dy))
        if self.has_tensor:
            fx = (self.Axx - self.abar) * dx + self.Axy * dy
            fy = self.Axy * dx + (self.Ayy - self.abar) * dy
            out = out + self.gamma * (1j * self.KX * self.to_hat(fx) + 1j * self.KY * self.to_hat(fy))
        if self.has_cubic:
            out = out - 3.0 * self.eta * self._unpad(u2p * self._pad(dv))
        out[..., 0, 0] = 0.0
        return self.project(out) if self.enforce else out * self.mask

    def _base(self, v):
        ux, uy = self.grad(v)
        return ux, uy, (self._pad(v) ** 2 if self.has_cubic else None)

    def step_tangent(self, v, w):
        """One ETDRK4 step of the state v and of tangent vectors w (exact derivative of the discrete map).
        w has the shape of v or an extra leading axis of k vectors sharing the base state."""
        if self.beta or self.efb[0] or self.forcing is not None:
            raise NotImplementedError('tangent dynamics are implemented for the static-tensor model')
        tn = self.tangent_nonlinear
        Nv = self.nonlinear(v); dNv = tn(self._base(v), w)
        a = self.E2 * v + self.Q * Nv; da = self.E2 * w + self.Q * dNv
        Na = self.nonlinear(a); dNa = tn(self._base(a), da)
        b = self.E2 * v + self.Q * Na; db = self.E2 * w + self.Q * dNa
        Nb = self.nonlinear(b); dNb = tn(self._base(b), db)
        c = self.E2 * a + self.Q * (2 * Nb - Nv); dc = self.E2 * da + self.Q * (2 * dNb - dNv)
        Nc = self.nonlinear(c); dNc = tn(self._base(c), dc)
        v1 = self.project(self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3)
        w1 = self.project(self.E * w + dNv * self.f1 + 2 * (dNa + dNb) * self.f2 + dNc * self.f3)
        return v1, w1

    # ------------------------------------------------------------------ diagnostics
    def mean2(self, v, w=None):
        """<u w> from the half spectrum (Parseval), per trajectory."""
        w = v if w is None else w
        return np.sum(self.pw * (v * np.conj(w)).real, axis=(-2, -1)) / self.N ** 4

    def energy(self, v):
        """E = <(u - <u>)^2> / 2."""
        e = self.pw * np.abs(v) ** 2
        return 0.5 * (e.sum(axis=(-2, -1)) - e[..., 0, 0]) / self.N ** 4

    def highk_fraction(self, v, kc=2.0):
        """Share of the fluctuation energy above |k| = kc (Parseval-weighted, physical)."""
        e = self.pw * np.abs(v) ** 2; e[..., 0, 0] = 0.0
        return (e * (self.K2 > kc * kc)).sum(axis=(-2, -1)) / np.maximum(e.sum(axis=(-2, -1)), 1e-300)

    def parseval_defect(self, v):
        u = self.to_real(v)
        p = np.mean(u * u, axis=(-2, -1)); q = self.mean2(v)
        return float(np.max(np.abs(p - q) / np.maximum(np.abs(p), 1e-300)))

    def spectral_entropy(self, v):
        """Shannon entropy of the normalised fluctuation spectrum divided by log(number of retained modes)."""
        e = self.pw * np.abs(v) ** 2 * self.mask; e[..., 0, 0] = 0.0
        p = e / np.maximum(e.sum(axis=(-2, -1), keepdims=True), 1e-300)
        return -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)).sum(axis=(-2, -1)) / np.log(self.pw[self.mask > 0].sum() - 1)

    def rel_rate(self, v, t=0.0):
        """||u_t|| / ||u - <u>||: zero for a stationary state."""
        r = self.rhs(v, t)
        return np.sqrt(self.mean2(r) / np.maximum(2 * self.energy(v), 1e-300))

    def energy_budget(self, v, t=0.0):
        """Terms of dE/dt, E = <u^2>/2 for mean-free u; their sum equals <u u_t> of the Galerkin system."""
        ux, uy = self.grad(v)
        u = self.to_real(v)
        lap = self.to_real(-self.K2 * v)
        m = lambda f: np.mean(f, axis=(-2, -1))
        g = lambda x: np.squeeze(x, axis=(-2, -1)) if np.ndim(x) else x
        axx, axy, ayy = self.tensor_now(ux, uy)
        out = {'production': self.a * m(ux ** 2 + uy ** 2), 'hyperdissipation': -self.b * m(lap ** 2),
               'nonlinear': -0.5 * self.lam * m(u * (ux ** 2 + uy ** 2)),
               'tensor': -g(self.gamma) * m(axx * ux * ux + 2 * axy * ux * uy + ayy * uy * uy),
               'damping': -g(self.mu) * 2 * self.energy(v),
               'cubic': -g(self.eta) * self.mean2(v, self.cube_hat(v) * self.mask) if self.has_cubic else 0.0 * m(u)}
        if self.lowk[0]:
            e = self.pw * np.abs(v) ** 2 * ((self.K2 > 0) & (self.K2 < self.lowk[1] ** 2))
            out['lowk'] = -self.lowk[0] * e.sum(axis=(-2, -1)) / self.N ** 4
        if self.efb[0]:
            E = self.energy(v); out['energy_feedback'] = -self.efb[0] * np.maximum(0.0, E / self.efb[1] - 1.0) * 2 * E
        if self.forcing is not None:
            out['forcing'] = m(u * self.forcing(t))
        return out

    def monitor(self, v):
        """Numerical-health record used at the checkpoints of production runs."""
        u = self.to_real(v)
        fin = bool(np.isfinite(u).all())
        return {'finite': fin, 'hermitian_defect': self.hermitian_defect(v) if fin else float('nan'),
                'nyquist_max': float(max(np.abs(v[..., self.N // 2, :]).max(), np.abs(v[..., :, -1]).max())) if fin else float('nan'),
                'out_of_band_max': float(np.abs(v * (1 - self.mask)).max()) if fin else float('nan'),
                'parseval_defect': self.parseval_defect(v) if fin else float('nan'),
                'mean_abs_max': float(np.abs(u.mean(axis=(-2, -1))).max()) if fin else float('nan'),
                'E': np.atleast_1d(self.energy(v)).tolist(), 'umax': float(np.abs(u).max()) if fin else float('nan'),
                'highk': np.atleast_1d(self.highk_fraction(v)).tolist()}
