"""Gaussian weights on pairs of integers: exact lattice sums, the Mellin transform of the dilation profile, zeta zeros.

Weights exp(-t Q(v - m)) on Z^2 \\ {0}.  Q is the quadratic form of a bivariate Gaussian of standard deviation sigma
(both variables) and correlation r, Q(a, c) = (a^2 - 2 r a c + c^2)/(1 - r^2), with t = 1/(2 sigma^2); its discriminant
is -D with D = 4/(1 - r^2), and the integral of the weight over the plane is A = 2 pi/(t sqrt D).

    G(x)  = sum_{u != 0} exp(-t Q(x u - m))        (x > 0),          Gt(s) = int_0^inf G(x) x^(s-1) dx,
    N_prim(t, m) = sum_d mu(d) G(d) = A/zeta(2) + 2 E0 + sum_rho Gt(rho)/zeta'(rho) + sum_k Gt(-2k)/zeta'(-2k),

E0 = exp(-t Q(m)).  Gt is computed by quadrature in u = ln x:
    Gt(s) = int_0^1 H x^(s-1) dx + A/(s-2) - E0/s + int_1^inf G x^(s-1) dx,
with H = G - A/x^2 + E0 evaluated on the Poisson side, where it is flat at x = 0.
"""
import os, json, math
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ZEROS = os.path.join(HERE, '..', 'data', 'zeta_zeros.json')


def load_zeros(n=1000):
    """Ordinates of the first n nontrivial zeros of zeta (cached in data/zeta_zeros.json; recomputed if absent)."""
    if os.path.exists(ZEROS):
        g = json.load(open(ZEROS))
        if len(g) >= n: return g[:n]
    mp.mp.dps = 15
    g = [float(mp.im(mp.zetazero(k))) for k in range(1, n+1)]
    json.dump(g, open(ZEROS, 'w'))
    return g


def forms(sig, r):
    t = 1/(2*sig**2); M = np.array([[1, -r], [-r, 1]])/(1-r*r); Minv = np.array([[1, r], [r, 1]])
    D = 4*np.linalg.det(M); A = 2*math.pi/(t*math.sqrt(D))
    return t, M, Minv, D, A


def Nprim_direct(sig, r, m):
    """Exact sums over the lattice: (weight of primitive vectors, weight of all nonzero vectors)."""
    t, M, Minv, D, A = forms(sig, r)
    R = int(math.hypot(*m) + 12*sig/math.sqrt(1-abs(r))) + 2
    a = np.arange(-R, R+1); X, Y = np.meshgrid(a, a, indexing='ij'); dx, dy = X-m[0], Y-m[1]
    w = np.exp(-t*(M[0, 0]*dx*dx + 2*M[0, 1]*dx*dy + M[1, 1]*dy*dy)); w[R, R] = 0
    return math.fsum(w[np.gcd(X, Y) == 1].ravel()), math.fsum(w.ravel())


def window_fraction(s1, s2, r, m):
    """Coprime fraction of the nonzero pairs weighted by the Gaussian of widths (s1, s2), correlation r and centre m,
    summed over a window of 12 conditional widths around the centre (for centres far from the origin)."""
    R1 = int(12*s1/math.sqrt(1-abs(r))) + 2; R2 = int(12*s2/math.sqrt(1-abs(r))) + 2
    a = np.arange(round(m[0])-R1, round(m[0])+R1+1); c = np.arange(round(m[1])-R2, round(m[1])+R2+1)
    X, Y = np.meshgrid(a, c, indexing='ij'); x, y = (X-m[0])/s1, (Y-m[1])/s2
    w = np.exp(-(x*x - 2*r*x*y + y*y)/(2*(1-r*r))); w[(X == 0) & (Y == 0)] = 0
    return float(w[np.gcd(X, Y) == 1].sum()/w.sum())


def simpson(f, h):
    """Composite Simpson 1/3 rule on an odd number of equally spaced points."""
    assert len(f) % 2 == 1, "Simpson's rule needs an even number of intervals"
    return h/3*(f[0] + f[-1] + 4*f[1:-1:2].sum() + 2*f[2:-1:2].sum())


def make_Gt(sig, r, m, nu=40001):
    """Mellin transform Gt(s) of the dilation profile, as a function of complex s; also returns A, E0, t."""
    t, M, Minv, D, A = forms(sig, r); m = np.array(m, float); Qm = m@M@m; E0 = math.exp(-t*Qm)
    Rm = math.hypot(*m) + 12*sig/math.sqrt(1-abs(r)); R = int(Rm) + 2
    U = np.array([(i, j) for i in range(-R, R+1) for j in range(-R, R+1) if (i, j) != (0, 0) and math.hypot(i, j) <= Rm+1], float)
    QU = np.einsum('ni,ij,nj->n', U, M, U); BU = U@M@m
    u = np.linspace(0, math.log(Rm+2), nu); x = np.exp(u); G = np.zeros(nu)
    for c in range(0, nu, 500):
        xx = x[c:c+500, None]; G[c:c+500] = np.exp(-t*(xx**2*QU - 2*xx*BU) - t*Qm).sum(1)
    ul = np.linspace(-6, 0, 6001); xl = np.exp(ul)
    xi = np.array([(i, j) for i in range(-6, 7) for j in range(-6, 7) if (i, j) != (0, 0)], float)
    Qs = np.einsum('ni,ij,nj->n', xi, Minv, xi); ph = xi@m
    with np.errstate(under='ignore'):
        H = (A/xl**2)*(np.cos(2*np.pi*ph/xl[:, None])*np.exp(-np.pi**2*Qs/(t*xl[:, None]**2))).sum(1)
    simp = simpson

    def Gt(s):
        s = complex(s)
        return simp(G*np.exp(s*u), u[1]-u[0]) + simp(H*np.exp(s*ul), ul[1]-ul[0]) + A/(s-2) - E0/s
    return Gt, A, E0, t


_ZP = {}


def zprime(g):
    """zeta'(1/2 + i g)."""
    if g not in _ZP:
        _ZP[g] = complex(mp.zeta(mp.mpc(0.5, g), derivative=1))
    return _ZP[g]


def zero_terms(Gt, gammas, lam=1.0):
    """Contributions of the pairs of zeros 1/2 +- i gamma (assumed simple, on the critical line)."""
    return np.array([2*((lam**complex(0.5, g))*Gt(complex(0.5, g))/zprime(g)).real for g in gammas])


def triv_terms(Gt, K, lam=1.0):
    return sum((lam**(-2*k)*Gt(-2*k)/complex(mp.zeta(-2*k, derivative=1))).real for k in range(1, K+1))


def E_series(tau, s, N=40):
    """Real-analytic Eisenstein series E(tau, s) = sum' y^s/|m + n tau|^(2s) by the Chowla-Selberg expansion."""
    x, y = mp.re(tau), mp.im(tau)
    t1 = 2*mp.zeta(2*s)*y**s; t2 = 2*mp.sqrt(mp.pi)*mp.gamma(s-0.5)*mp.rgamma(s)*mp.zeta(2*s-1)*y**(1-s); t3 = 0
    for n in range(1, N+1):
        sg = sum(mp.mpf(d)**(1-2*s) for d in range(1, n+1) if n % d == 0)
        t3 += mp.mpf(n)**(s-0.5)*sg*mp.besselk(s-0.5, 2*mp.pi*n*y)*mp.cos(2*mp.pi*n*x)
    return t1 + t2 + 8*mp.pi**s*mp.sqrt(y)*mp.rgamma(s)*t3


def ZQ(s, r):
    """Epstein zeta function of Q(a, c) = (a^2 - 2 r a c + c^2)/(1 - r^2) = A |a + c tau|^2."""
    Ac = 1/(1-mp.mpf(r)**2); tau = mp.mpc(-r, mp.sqrt(1-mp.mpf(r)**2))
    return (Ac*mp.im(tau))**(-s)*E_series(tau, s)
