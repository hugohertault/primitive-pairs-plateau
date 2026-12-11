"""Two lattice O(3) sigma models on a periodic L x L square lattice, coupled by a hard constraint.

Fields phi, psi : (Z_L)^2 -> S^2.  Each plaquette is cut into two triangles; a triangle t carries the signed areas
A_phi(t), A_psi(t) of the spherical triangles spanned by the images of its vertices (Berg-Luscher).  The ensemble is

    d mu  ~  prod_t Theta(A_phi(t) + A_psi(t))  exp( beta sum_<ij> (phi_i.phi_j + psi_i.psi_j) )  prod_i dphi_i dpsi_i .

Metropolis updates on four sublattices (sites with the same parities of both coordinates share no triangle); a move is
a Gaussian kick of width eps renormalised to the sphere, rejected if it violates the constraint on any of the six
triangles that contain the site.  `sweep(hard=False)` is the relaxation used to reach the constrained set from random
fields: it accepts a move if it does not increase the number of violated triangles around the site.
"""
import numpy as np


def tri(a, b, c):
    """Signed area of the spherical triangle (a, b, c), in (-2 pi, 2 pi)."""
    num = np.einsum('...i,...i', a, np.cross(b, c))
    den = 1 + np.einsum('...i,...i', a, b) + np.einsum('...i,...i', b, c) + np.einsum('...i,...i', c, a)
    return 2*np.arctan2(num, den)


def areas(S):
    """Signed areas of the two triangles of every plaquette."""
    s2 = np.roll(S, -1, 0); s3 = np.roll(s2, -1, 1); s4 = np.roll(S, -1, 1)
    return tri(S, s2, s3), tri(S, s3, s4)


def r2(A, a, b):
    return np.roll(np.roll(A, a, 0), b, 1)


def per_site(V1, V2):
    """Sum of a triangle quantity over the six triangles containing each site."""
    return V1 + r2(V1, 1, 0) + r2(V1, 1, 1) + V2 + r2(V2, 1, 1) + r2(V2, 0, 1)


def nbsum(S):
    return np.roll(S, 1, 0) + np.roll(S, -1, 0) + np.roll(S, 1, 1) + np.roll(S, -1, 1)


class Sim:
    def __init__(self, L, beta, eps=0.6, seed=0):
        self.beta, self.eps = beta, eps
        self.rng = np.random.default_rng(seed)
        self.F = [self.rand((L, L)), self.rand((L, L))]
        X, Y = np.meshgrid(np.arange(L), np.arange(L), indexing='ij')
        self.masks = [(X % 2 == a) & (Y % 2 == b) for a in (0, 1) for b in (0, 1)]

    def rand(self, shape):
        v = self.rng.normal(size=shape+(3,))
        return v/np.linalg.norm(v, axis=-1, keepdims=True)

    def viol(self):
        A1p, A2p = areas(self.F[0]); A1q, A2q = areas(self.F[1])
        return (A1p+A1q <= 0).astype(int), (A2p+A2q <= 0).astype(int)

    def nviol(self):
        V1, V2 = self.viol()
        return int(V1.sum()+V2.sum())

    def sweep(self, hard=True):
        for k in (0, 1):
            for m in self.masks:
                S = self.F[k]
                prop = S + self.eps*self.rng.normal(size=S.shape)
                prop /= np.linalg.norm(prop, axis=-1, keepdims=True)
                vo = per_site(*self.viol())
                self.F[k] = np.where(m[..., None], prop, S); vn = per_site(*self.viol()); self.F[k] = S
                ok_c = (vn == 0) if hard else (vn <= vo)
                dE = -self.beta*np.einsum('...i,...i', prop-S, nbsum(S))
                acc = m & ok_c & (self.rng.random(dE.shape) < np.exp(-np.clip(dE, -50, 50)))
                self.F[k] = np.where(acc[..., None], prop, S)

    def charges(self):
        """Charge densities per plaquette of the two fields (they sum to integers over the torus)."""
        return [sum(areas(S))/(4*np.pi) for S in self.F]
