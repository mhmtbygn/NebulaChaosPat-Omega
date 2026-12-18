"""Two integrators that share no code with spectral_solver.NITE and solve the same Galerkin system.

IMEXCNAB2      full complex FFT (fft2/ifft2), Crank-Nicolson for -b Lap^2 + a Lap - mu, Adams-Bashforth 2 for
               every other term (the whole tensor term is explicit), real-field projection after each step.
RealModeReference   FFT-free: real cos/sin coefficients, dense synthesis/analysis matrices, DOP853 with tight
               tolerances.  Affordable for N <= 32 and used as the high-accuracy reference.
"""
import numpy as np
from scipy.integrate import solve_ivp


class IMEXCNAB2:
    def __init__(self, N=64, L=32.0, a=1.0, b=1.0, lam=1.0, gamma=0.0, mu=0.0, eta=0.0, tensor=None, dt=0.01, forcing=None):
        self.N, self.L, self.dt, self.lam, self.forcing = N, L, dt, lam, forcing
        col = lambda x: np.asarray(x, float).reshape(np.shape(x) + (1, 1)) if np.ndim(x) else float(x)
        self.gamma, self.eta = col(gamma), col(eta)
        n = np.fft.fftfreq(N, 1.0 / N); k = 2 * np.pi / L * n
        self.kx, self.ky = k[None, :], k[:, None]
        k2 = self.kx ** 2 + self.ky ** 2
        K = (N - 1) // 3
        self.band = ((np.abs(n)[None, :] <= K) & (np.abs(n)[:, None] <= K)).astype(float)
        self.lin = a * k2 - b * k2 ** 2 - col(mu) * (k2 > 0)
        z = np.zeros((N, N))
        self.A = [np.asarray(t, float) for t in (tensor if tensor is not None else (z, z, z))]
        self.M = 3 * N // 2 + (3 * N // 2) % 2
        self.max_imag = 0.0

    def _real(self, v):
        w = np.fft.ifft2(v)
        self.max_imag = max(self.max_imag, float(np.abs(w.imag).max() / max(np.abs(w.real).max(), 1e-300)))
        return w.real

    def _cube(self, v):
        N, M, h = self.N, self.M, self.N // 2
        w = np.zeros(v.shape[:-2] + (M, M), complex)
        for sy in (slice(0, h), slice(-h + 1, None)):
            for sx in (slice(0, h), slice(-h + 1, None)):
                w[..., sy, sx] = v[..., sy, sx]
        c = np.fft.fft2(np.fft.ifft2(w).real ** 3 * (M / N) ** 6) * (N / M) ** 2
        out = np.zeros(v.shape, complex)
        for sy in (slice(0, h), slice(-h + 1, None)):
            for sx in (slice(0, h), slice(-h + 1, None)):
                out[..., sy, sx] = c[..., sy, sx]
        return out

    def explicit(self, v, t=0.0):
        ux, uy = self._real(1j * self.kx * v), self._real(1j * self.ky * v)
        out = np.fft.fft2(-0.5 * self.lam * (ux * ux + uy * uy))
        if np.any(self.gamma != 0):
            axx, axy, ayy = self.A
            out = out + self.gamma * (1j * self.kx * np.fft.fft2(axx * ux + axy * uy) + 1j * self.ky * np.fft.fft2(axy * ux + ayy * uy))
        if np.any(self.eta != 0):
            out = out - self.eta * self._cube(v)
        if self.forcing is not None:
            out = out + np.fft.fft2(self.forcing(t))
        out = out * self.band
        out[..., 0, 0] = 0.0
        return out

    def from_real(self, u):
        return np.fft.fft2(u) * self.band

    def to_real(self, v):
        return np.fft.ifft2(v).real

    def advance(self, v, T, t0=0.0):
        dt = self.dt; Ap = 1 + 0.5 * dt * self.lin; Bm = 1.0 / (1 - 0.5 * dt * self.lin)
        n_prev = self.explicit(v, t0)
        v = (Ap * v + dt * n_prev) * Bm
        for i in range(1, int(round(T / dt))):
            n_now = self.explicit(v, t0 + i * dt)
            v = (Ap * v + dt * (1.5 * n_now - 0.5 * n_prev)) * Bm
            v = self.from_real(self._real(v))                  # real-field projection
            n_prev = n_now
        return v

    def energy(self, v):
        u = self.to_real(v); u = u - u.mean(axis=(-2, -1), keepdims=True)
        return 0.5 * np.mean(u * u, axis=(-2, -1))


class RealModeReference:
    """u = c0 + sum_{k in H} (c_k cos(k.x) + s_k sin(k.x)),  H = half plane of the Galerkin band."""

    def __init__(self, N=24, L=32.0, a=1.0, b=1.0, lam=1.0, gamma=0.0, mu=0.0, eta=0.0, tensor=None):
        self.N, self.L, self.lam, self.gamma, self.eta = N, L, lam, gamma, eta
        K = (N - 1) // 3; self.K = K
        H = [(nx, ny) for nx in range(0, K + 1) for ny in range(-K, K + 1) if nx > 0 or ny > 0]
        self.H = np.array(H); q = 2 * np.pi / L
        self.kx, self.ky = q * self.H[:, 0], q * self.H[:, 1]
        k2 = self.kx ** 2 + self.ky ** 2
        lin = a * k2 - b * k2 ** 2 - mu
        self.lin = np.concatenate([[0.0], lin, lin])
        self.n = 1 + 2 * len(H)

        def synth(M):
            x = np.arange(M) * (L / M); X, Y = np.meshgrid(x, x)          # rows are y, columns are x
            ph = np.outer(X.ravel(), self.kx) + np.outer(Y.ravel(), self.ky)
            c, s = np.cos(ph), np.sin(ph)
            S = np.hstack([np.ones((M * M, 1)), c, s])
            Sx = np.hstack([np.zeros((M * M, 1)), -s * self.kx, c * self.kx])
            Sy = np.hstack([np.zeros((M * M, 1)), -s * self.ky, c * self.ky])
            w = np.concatenate([[1.0], np.full(2 * len(H), 2.0)]) / (M * M)
            return S, Sx, Sy, (S * w).T
        self.S, self.Sx, self.Sy, self.An = synth(N)
        self.Mpad = 3 * N // 2 + (3 * N // 2) % 2
        self.Sp, _, _, self.Anp = synth(self.Mpad)
        z = np.zeros(N * N)
        self.A = [np.asarray(t, float).ravel() for t in tensor] if tensor is not None else [z, z, z]
        m = len(H)
        self.dx = lambda c: np.concatenate([[0.0], self.kx * c[1 + m:], -self.kx * c[1:1 + m]])
        self.dy = lambda c: np.concatenate([[0.0], self.ky * c[1 + m:], -self.ky * c[1:1 + m]])

    def rhs(self, t, c):
        ux, uy = self.Sx @ c, self.Sy @ c
        out = self.lin * c + self.An @ (-0.5 * self.lam * (ux * ux + uy * uy))
        if self.gamma:
            axx, axy, ayy = self.A
            out = out + self.gamma * (self.dx(self.An @ (axx * ux + axy * uy)) + self.dy(self.An @ (axy * ux + ayy * uy)))
        if self.eta:
            out = out - self.eta * (self.Anp @ (self.Sp @ c) ** 3)
        out[0] = 0.0
        return out

    def from_half_spectrum(self, v):
        N = self.N; nx, ny = self.H[:, 0], self.H[:, 1] % N
        return np.concatenate([[v[0, 0].real], 2 * v[ny, nx].real, -2 * v[ny, nx].imag]) / N ** 2

    def to_field(self, c):
        return (self.S @ c).reshape(self.N, self.N)

    def integrate(self, c0, T, rtol=1e-12, atol=1e-14):
        sol = solve_ivp(self.rhs, (0.0, T), c0, method='DOP853', rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1], sol.nfev
