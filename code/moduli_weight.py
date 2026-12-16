#!/usr/bin/env python3
"""Semiclassical weight of the splittings (a, N - a) from the volumes of moduli spaces (Section 6 of the paper).

The pairs of holomorphic maps T^2 -> CP^1 of degrees (a, N - a) form H_a x H_{N-a}; its weight is taken to be its
L^2 volume.  Input (not re-derived here): the L^2 volume of the space H_d of degree-d holomorphic maps from a compact
Riemann surface of genus g and area A to CP^(n-1) with a Fubini-Study form of area pi*tau,

     Vol H_d = n^g (pi tau A)^q / q!,     q = n(d + 1 - g) + g - 1,     d >= 2g

(conjectured by Baptista, verified by Speight for degree-one maps from the sphere, proved in general in a preprint of
Liu).  Torus and CP^1: g = 1, n = 2, q = 2d.  Proposition 1 of the paper is checked on exact integer weights.
Run: python3 moduli_weight.py   (seconds)
"""
import sys, os, math, glob, gzip, json
from math import comb, gcd, sqrt, pi
import numpy as np, sympy as sp
res = []


def check(name, ok):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)


d, g, n, A, tau = sp.symbols('d g n A tau', positive=True)
q = n*(d+1-g) + g - 1
check("torus, CP^1: the complex dimension of H_d is 2d", sp.simplify(q.subs({g: 1, n: 2}) - 2*d) == 0)


def vol(dd, gg=1, nn=2, AA=A, tt=tau):
    qq = nn*(dd+1-gg) + gg - 1
    return nn**gg*(sp.pi*tt*AA)**qq/sp.factorial(qq)


N = 9
ratios = [sp.simplify(vol(a)*vol(N-a)/(vol(2)*vol(N-2))) for a in range(2, N-1)]
check("weight of (a, N-a) relative to (2, N-2) is C(2N,2a)/C(2N,4): independent of the area and of the target normalisation",
      all(sp.simplify(r - sp.Rational(comb(2*N, 2*a), comb(2*N, 4))) == 0 for r, a in zip(ratios, range(2, N-1))))
check("consistency with the sphere: degree-1 maps, domain of area pi, target of area pi: volume pi^6/6",
      sp.simplify(vol(1, 0, 2, sp.pi, 1) - sp.pi**6/6) == 0)


def law(N):
    w = {a: comb(2*N, 2*a) for a in range(2, N-1)}; Z = sum(w.values())
    return {a: v/Z for a, v in w.items()}


def stats(N):
    p = law(N); m = sum(a*v for a, v in p.items()); sd = sqrt(sum((a-m)**2*v for a, v in p.items()))
    P = sum(v for a, v in p.items() if gcd(a, N) == 1); F = sum(1 for a in range(1, N+1) if gcd(a, N) == 1)/N
    return m, sd, P, F


print(" N   sd(a|N)  sd/(sqrt(N)/2)  P_prim  phi(N)/N")
for N in (8, 10, 11, 12, 16, 20, 30, 38, 50, 100, 101, 202):
    m, sd, P, F = stats(N); print(f"{N:3d}  {sd:6.3f}   {sd/(sqrt(N)/2):6.3f}       {P:.4f}  {F:.4f}")
check("the law is centred on N/2 (exactly, by the symmetry a <-> N-a)", all(abs(stats(N)[0] - N/2) < 1e-12 for N in range(5, 80)))
check("its width is sqrt(2N)/4 within 0.5% for 12 <= N <= 300",
      all(abs(stats(N)[1]/(sqrt(2*N)/4) - 1) < 5e-3 for N in range(12, 301)))
check("small volumes: P(10) < 0.2 and P(11) = 1", stats(10)[2] < 0.2 and abs(stats(11)[2] - 1) < 1e-12)
# fixed N: no limit.  N = 2p: P ~ 1/2 - p(N/2);  N = p: P = 1
twop = [(2*p, stats(2*p)) for p in (53, 101, 211, 307)]
print("N = 2p:", ", ".join(f"N={N}: P={s[2]:.4f}, 1/2 - w(N/2) = {0.5 - law(N)[N//2]:.4f}, phi(N)/N={s[3]:.4f}" for N, s in twop))
check("fixed N = 2p (p = 53..307): P = 1/2 - w(N/2) within 1e-6, well below phi(N)/N",
      all(abs(s[2] - (0.5 - law(N)[N//2])) < 1e-6 and s[2] < s[3] - 0.03 for N, s in twop))
check("fixed N prime (N = 11..97): every admissible splitting is primitive", all(abs(stats(p)[2] - 1) < 1e-12 for p in (11, 13, 47, 97)))
# Proposition 1 (uses Lemma 2 of the paper): normalisation, largest weight, and the bound |P_N - phi(N)/N| <= 2^omega(N) * 4/sqrt(pi N)
check("normalisation: sum_{a=2}^{N-2} C(2N,2a) = 2^(2N-1) - 2 - 2 C(2N,2) >= 2^(2N-2) for 4 <= N <= 400",
      all(sum(comb(2*N, 2*a) for a in range(2, N-1)) == 2**(2*N-1) - 2 - 2*comb(2*N, 2) >= 2**(2*N-2) for N in range(4, 401)))


def omega(k):
    c, p = 0, 2
    while p*p <= k:
        if k % p == 0:
            c += 1
            while k % p == 0: k //= p
        p += 1
    return c + (k > 1)


wm, wb = 0, 0
for N in range(4, 601):
    pl = law(N); Mx = max(pl.values()); wm = max(wm, Mx*sqrt(pi*N)/4)
    wb = max(wb, abs(stats(N)[2] - stats(N)[3])/(2**omega(N)*4/sqrt(pi*N)))
check(f"largest weight <= 4/sqrt(pi N) (ratio at most {wm:.3f}) and |P_N - phi(N)/N| <= 2^omega(N) 4/sqrt(pi N) "
      f"(ratio at most {wb:.3f}), 4 <= N <= 600", wm <= 1 and wb <= 1)
ex = max(abs(stats(2*p)[2] - (sum(v for a, v in law(2*p).items() if a % 2) - law(2*p)[p])) for p in (53, 101, 211, 307))
hf = max(abs(sum(v for a, v in law(2*p).items() if a % 2) - 0.5) for p in (5, 7, 53, 101))
check(f"N = 2p, p an odd prime: P = P(a odd) - w(p) exactly (max dev. {ex:.1e}), and P(a odd) = 1/2 within {hf:.1e} from p = 5 on",
      ex < 1e-14 and hf < 1e-3)
prim = [(N, stats(N)[2], stats(N)[3]) for N in (30, 210, 2310)]
print("primorials:", ", ".join(f"N={N}: P={P:.4f}, phi(N)/N={F:.4f}" for N, P, F in prim))
check("along the primorials 30, 210, 2310 the fraction falls below 0.31 and is 0.199 at N = 2310 (phi(N)/N = 0.208)",
      all(P < 0.31 for _, P, _ in prim) and abs(prim[2][1] - 0.199) < 1e-3)
win = {}
for lo, hi in ((50, 200), (200, 600)):
    S = [stats(N) for N in range(lo, hi)]
    win[(lo, hi)] = (sum(s[2] for s in S)/len(S), sum(s[3] for s in S)/len(S))
    print(f"N in [{lo},{hi}):  <P_prim> = {win[(lo, hi)][0]:.5f}   <phi(N)/N> = {win[(lo, hi)][1]:.5f}   6/pi^2 = {6/pi**2:.5f}")
check("averaged over N in [50,200) and [200,600), P_prim = <phi(N)/N> within 1e-3",
      all(abs(a - b) < 1e-3 for a, b in win.values()))
check("averaged over N in [200,600), P_prim is within 1e-3 of 6/pi^2", abs(win[(200, 600)][0] - 6/pi**2) < 1e-3)
# short windows of volumes, as in the Monte Carlo: weights exp(-(N - Nbar)^2/18) on the integers within 12 of Nbar
# (a Gaussian of parameter 3 truncated at +-12), integer centres Nbar = 20..200.  No limit is claimed for a fixed width.
sw = []
for Nbar in range(20, 201):
    ns = np.arange(max(5, Nbar-12), Nbar+13); w = np.exp(-(ns-Nbar)**2/18.0); w /= w.sum()
    sw.append(sum(wi*stats(int(k))[2] for k, wi in zip(ns, w)))
sw = np.array(sw)
print(f"volumes spread with sd 3 around Nbar = 20..200: P_prim from {sw.min():.3f} to {sw.max():.3f}, mean {sw.mean():.4f}, rms deviation from 6/pi^2 {np.sqrt(((sw-6/pi**2)**2).mean()):.4f}")
check(f"volumes weighted by a Gaussian of parameter 3 truncated at +-12 around the integer centres 20..200: P_prim within "
      f"{np.abs(sw - 6/pi**2).max():.3f} of 6/pi^2", np.abs(sw - 6/pi**2).max() < 0.03)
# comparison with the Monte Carlo runs
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
rs = []
for f in sorted(glob.glob(os.path.join(D, 'split_L1*_s1.json.gz'))):
    ab = np.array(json.load(gzip.open(f, 'rt'))['ab']); a, Nn = ab[:, 0], ab.sum(1)
    rs += [a[Nn == k].std()/(sqrt(k)/2) for k in set(Nn.tolist()) if (Nn == k).sum() > 0.03*len(Nn)]
print(f"Monte Carlo (L = 12, 16; beta <= 1): sd(a|N)/(sqrt(N)/2) from {min(rs):.2f} to {max(rs):.2f}; semiclassical 1/sqrt(2) = {1/sqrt(2):.3f}")
check("the Monte Carlo law is narrower than the semiclassical one (all ratios below 1/sqrt(2))", len(rs) > 0 and max(rs) < 1/sqrt(2))
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
sys.exit(0 if all(res) else 1)
