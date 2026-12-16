#!/usr/bin/env python3
"""Absolute convergence in groups of the sum over zeros (Section 7 of the paper, Proposition 3).

The sum over zeros of the explicit formula is grouped between heights T_n in [n, n+1].  A group equals the
contour integral of Gt/zeta around the rectangle [-1, 2] x [T_n, T_{n+1}], hence is O(exp(C log^2 n - theta n)) for
every theta < pi/4: the groups converge absolutely, unconditionally.  Term-by-term absolute convergence would follow
from J_{-1/2}(T) = sum_{0 < gamma <= T} 1/|zeta'(rho)| = O(exp(cT)) with c < pi/4, which is not known; the obstruction
is close pairs of zeros.  Checks: the identity block = contour integral, the size of 1/zeta at well-chosen heights,
and the negative moments on the first 1000 zeros.     Run: python3 block_convergence.py   (about a minute)
"""
import sys, os, math
import numpy as np, mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_pairs import load_zeros, make_Gt, zprime

res = []


def check(n, ok):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ")+n)


mp.mp.dps = 20
g = np.array(load_zeros())
# 1. block = contour integral
Gt, A, E0, t = make_Gt(5, 0.0, (3.3, 1.7))
Ta, Tb = 0.5*(g[0]+g[1]), 0.5*(g[7]+g[8])            # block containing the zeros number 2 to 8


def seg(z0, z1, n):
    x, w = np.polynomial.legendre.leggauss(n); s = z0 + (z1-z0)*(x+1)/2
    return sum(wi*Gt(si)/complex(mp.zeta(mp.mpc(si.real, si.imag))) for si, wi in zip(s, w))*(z1-z0)/2


corners = [complex(2, Ta), complex(2, Tb), complex(-1, Tb), complex(-1, Ta)]
I = sum(seg(corners[i], corners[(i+1) % 4], 160) for i in range(4))/(2j*math.pi)
R = sum(Gt(complex(0.5, gg))/zprime(gg) for gg in g[1:8])
check(f"a group of seven zeros (gamma = {g[1]:.1f}..{g[7]:.1f}) equals the contour integral of Gt/zeta around [-1,2] x [T_a,T_b]: "
      f"|difference| = {abs(I-R):.1e} on |group| = {abs(R):.2e}", abs(I-R) < 1e-6*max(1, abs(R)) + 1e-9)
# 2. 1/zeta at good heights in [n, n+1]
mp.mp.dps = 15
worst = 0; rows = []
for n in (50, 100, 200, 400, 700, 1000, 1400):
    best = 0
    for T in np.linspace(n, n+1, 21):
        mn = min(abs(complex(mp.zeta(mp.mpc(sg, T)))) for sg in np.linspace(-1, 2, 31))
        best = max(best, mn)
    C = math.log(1/best)/math.log(n)**2 if best < 1 else 0; worst = max(worst, C); rows.append((n, best))
print("   n : max over 21 heights T in [n, n+1] of min over 31 abscissae -1 <= sigma <= 2 of |zeta(sigma + iT)|:", ", ".join(f"{n}: {b:.3f}" for n, b in rows))
check(f"in every window [n, n+1] tested (n = 50..1400), on a grid of 21 heights and 31 abscissae, there is a height with "
      f"|zeta(sigma+iT)| >= {min(b for _, b in rows):.2f} at all sampled -1 <= sigma <= 2 (that is exp(-C log^2 T) with C <= {worst:.3f})", worst < 0.1)
# 3. negative moments on the first 1000 zeros
mp.mp.dps = 20
zp = np.array([abs(zprime(gg)) for gg in g])
J12 = np.cumsum(1/zp); J1 = np.cumsum(1/zp**2)
a = max(math.log(1/z)/math.log(gg) for z, gg in zip(zp, g) if z < 1)
check(f"first 1000 zeros: J_(-1/2)(T)/T = {J12[-1]/g[-1]:.3f} and J_(-1)(T)/T = {J1[-1]/g[-1]:.3f} at T = {g[-1]:.0f} (conjecture for J_(-1): "
      f"3/pi^3 = {3/math.pi**3:.3f}); smallest |zeta'(rho)| = {zp.min():.3f}; no sign of the growth exp(pi T/4) that would break "
      f"term-by-term absolute convergence", J12[-1]/g[-1] < 2 and a < 1)
i = int(np.argmin(np.diff(g))); typ = np.median(zp[max(0, i-50):i+50])
check(f"the obstruction is close pairs: the closest pair (gamma = {g[i]:.2f}, {g[i+1]:.2f}, gap {g[i+1]-g[i]:.3f}) has |zeta'| = {zp[i]:.3f}, {zp[i+1]:.3f}, "
      f"against a local median {typ:.2f}", max(zp[i], zp[i+1]) < typ)
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
sys.exit(0 if all(res) else 1)
