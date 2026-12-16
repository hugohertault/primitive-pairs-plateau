#!/usr/bin/env python3
"""Elementary arithmetic used in Section 2 of the paper (Lemmas 1 to 3).

 1. density of coprime pairs in a square;
 2. Lemma 1(i):  P(gcd(a, N) = 1) = sum_{d | N} mu(d) P(d | a) for any law of the integer a;
 3. Lemma 1(ii): for the weight exp(-(a - m)^2 / 2 s^2) on Z,  |d P(d | a) - 1| <= (eps(s/d) + eps(s))/(1 - eps(s)),
    eps(x) = 2 sum_{k >= 1} exp(-2 pi^2 x^2 k^2);
 4. a bell centred on N/2 at fixed N: no universal value (N = 2p: P = 1/2 - P(a = N/2) + ..., N prime: P ~ 1);
 5. Lemma 3: | (1/H) sum_{N < n <= N+H} phi(n)/n - 6/pi^2 | <= (1 + ln(N+H))/H + 1/(N+H);
 6. the averages of phi(n)/n over even and over odd n are 4/pi^2 and 8/pi^2;
 7. Lemma 2: for a unimodal law of largest probability M, |P(d | a) - 1/d| <= M;
 8. width alone does not give 6/pi^2: a law on pairs with a Gaussian profile of any width and coprime fraction 3/pi^2.
Run: python3 arithmetic.py   (about a minute)
"""
import sys, math
from math import gcd, pi
import numpy as np
res = []
C6 = 6/pi**2


def check(name, ok):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)


def mobius(n):
    m, p, k = 1, 2, n
    while p*p <= k:
        if k % p == 0:
            k //= p
            if k % p == 0: return 0
            m = -m
        p += 1
    return -m if k > 1 else m


# 1
n = 1500; a = np.arange(1, n+1); dens = (np.gcd.outer(a, a) == 1).mean()
check(f"coprime pairs in [1,{n}]^2: density {dens:.5f} (6/pi^2 = {C6:.5f})", abs(dens - C6) < 5e-4)

# 2
rng = np.random.default_rng(1); dev = 0
for N in (12, 30, 37, 38, 210, 221):
    p = rng.random(3*N); p /= p.sum(); k = np.arange(-N, 2*N)
    lhs = p[np.gcd(k, N) == 1].sum()
    rhs = sum(mobius(d)*p[k % d == 0].sum() for d in range(1, N+1) if N % d == 0)
    dev = max(dev, abs(lhs-rhs))
check(f"Lemma 1(i): P(gcd(a,N)=1) = sum_(d|N) mu(d) P(d|a) on random laws (max dev. {dev:.1e})", dev < 1e-12)


# 3
def eps(x): return 2*sum(math.exp(-2*pi**2*x*x*k*k) for k in range(1, 40))


def P_div(d, m, s):
    k = np.arange(int(m-12*s)-d, int(m+12*s)+d+1); w = np.exp(-(k-m)**2/(2*s*s))
    return w[k % d == 0].sum()/w.sum()


worst = 0; ok = True
for s in (0.6, 1.0, 1.5, 2.3, 4.0):
    for d in (2, 3, 5, 7, 11, 30):
        for m in (0.0, 0.5, 1.3, d/2, 17.25):
            lhs = abs(d*P_div(d, m, s) - 1); bound = (eps(s/d) + eps(s))/(1 - eps(s))
            ok &= lhs <= bound*(1+1e-9) + 1e-12; worst = max(worst, lhs/bound if bound > 1e-12 else 0)
check(f"Lemma 1(ii): |d P(d|a) - 1| <= (eps(s/d) + eps(s))/(1 - eps(s)) for discrete Gaussians (150 cases; the bound is attained up to a factor {worst:.2f})", ok)
print(f"   eps(1) = {eps(1):.1e}, eps(1/2) = {eps(0.5):.4f}, eps(1/3) = {eps(1/3):.3f}, eps(1/5) = {eps(0.2):.2f}")
check("a width s >= d makes the residues modulo d uniform to 1e-8, s >= d/2 to 1.5%", eps(1) < 1e-8 and eps(0.5) < 0.015)
ok = True
for s in (0.6, 1.5, 4.0):
    for d in (2, 3, 7):
        for rr in range(d):
            k = np.arange(-80, 81); w = np.exp(-(k-1.3)**2/(2*s*s))
            ok &= abs(d*w[k % d == rr].sum()/w.sum() - 1) <= (eps(s/d) + eps(s))/(1 - eps(s)) + 1e-12
check("Lemma 1(ii) for every residue class r modulo d (the centre m becomes m - r): same bound", ok)


# 4
def P_fixed(N, s):
    k = np.arange(-60, N+61); w = np.exp(-(k-N/2)**2/(2*s*s)); w /= w.sum()
    return w[np.gcd(k, N) == 1].sum(), w[k == N//2].sum()


rows = []
for p in (19, 53, 101, 499):
    for s in (2.0, 4.0):
        P, pk = P_fixed(2*p, s); rows.append((2*p, s, P, 0.5-pk, (p-1)/(2*p)))
print("   N = 2p: " + "; ".join(f"N={N}, s={s}: P={P:.4f}, 1/2-P(a=N/2)={q:.4f}, phi(N)/N={f:.4f}" for N, s, P, q, f in rows))
check("fixed N = 2p, bell of width 2 or 4 centred on N/2: P = 1/2 - P(a = N/2) within 2e-3 (p >= 19), not phi(N)/N",
      all(abs(P-q) < 2e-3 and abs(P-f) > 0.07 for N, s, P, q, f in rows))
check("fixed N prime, Gaussian of width 3 centred on N/2: 1 - P <= 4 exp(-N^2/(8 s^2)) (N = 11, 13, 17, 37, 101)",
      all(0 <= 1 - P_fixed(p, 3.0)[0] <= 4*math.exp(-p*p/72) + 1e-15 for p in (11, 13, 17, 37, 101)))
lo = [P_fixed(Nn, 3.0)[0] for Nn in range(200, 400)]
print(f"   bell of width 3 centred on N/2, N = 200..399: P from {min(lo):.3f} to {max(lo):.3f}, mean {np.mean(lo):.4f}")
check("fixed N, width 3, N = 200..399: P ranges over more than 0.7 but its mean over N is within 0.01 of 6/pi^2",
      max(lo) - min(lo) > 0.7 and abs(np.mean(lo) - C6) < 0.01)

# 5
M = 2*10**6 + 10
phi = np.arange(M, dtype=np.int64)
for p in range(2, M):
    if phi[p] == p: phi[p::p] -= phi[p::p]//p
cum = np.concatenate([[0.0], np.cumsum(phi[1:]/np.arange(1, M))])
worst = 0; cnt = 0
for N in (1, 10, 100, 1000, 10**4, 10**5, 10**6):
    for H in (5, 20, 100, 1000, 10**4, 10**5, 10**6):
        err = abs((cum[N+H]-cum[N])/H - C6); bound = (1+math.log(N+H))/H + 1/(N+H)
        worst = max(worst, err/bound); cnt += 1
check(f"Lemma 3 (window bound) on {cnt} windows, 1 <= N <= 1e6, 5 <= H <= 1e6: error at most {100*worst:.0f}% of the bound", worst <= 1)

# 6
r_ = phi[1:200001]/np.arange(1, 200001)
check(f"mean of phi(n)/n over even n <= 2e5: {r_[1::2].mean():.5f} (4/pi^2 = {4/pi**2:.5f}); over odd n: {r_[0::2].mean():.5f} (8/pi^2 = {8/pi**2:.5f})",
      abs(r_[1::2].mean() - 4/pi**2) < 1e-4 and abs(r_[0::2].mean() - 8/pi**2) < 1e-4)


# 7
rng = np.random.default_rng(2); ok = True; worst = 0
for _ in range(300):
    n = int(rng.integers(3, 60)); k0 = int(rng.integers(0, n)); up = np.sort(rng.random(k0+1)); down = np.sort(rng.random(n-k0-1))[::-1]*up[-1]
    pr = np.concatenate([up, down]); pr /= pr.sum(); kk = np.arange(n) + int(rng.integers(-20, 20)); Mx = pr.max()
    for d in (2, 3, 5, 7, 12):
        for rr in range(d):
            v = abs(pr[kk % d == rr].sum() - 1/d); ok &= v <= Mx + 1e-12; worst = max(worst, v/Mx)
check(f"Lemma 2: |P(a = r mod d) - 1/d| <= max probability, on 300 random unimodal laws (largest ratio {worst:.2f})", ok)

# 8
def mixture(sig, r=-0.4):
    """Half of the mass on the discrete Gaussian on Z^2 minus the origin, half on the same law conditioned on both entries even."""
    n = int(10*sig) + 2; a = np.arange(-n, n+1); X, Y = np.meshgrid(a, a, indexing='ij')
    w = np.exp(-(X*X - 2*r*X*Y + Y*Y)/(2*sig*sig*(1-r*r))); w[n, n] = 0; w /= w.sum()
    e = w*((X % 2 == 0) & (Y % 2 == 0)); e /= e.sum(); mix = 0.5*w + 0.5*e
    cm = lambda v: (v*X*Y).sum()/math.sqrt((v*X*X).sum()*(v*Y*Y).sum())
    return mix[np.gcd(X, Y) == 1].sum(), math.sqrt((mix*X*X).sum())/sig, cm(mix), w[np.gcd(X, Y) == 1].sum()


mx = [mixture(sg) for sg in (5, 20, 60)]
print("   mixture: " + "; ".join(f"sigma={sg}: P={m[0]:.5f}, sd/sigma={m[1]:.4f}, corr={m[2]:+.4f} (Gaussian alone: P={m[3]:.5f})" for sg, m in zip((5, 20, 60), mx)))
check(f"width is not enough: the mixture has full support, the width and the correlation of the Gaussian, and P -> 3/pi^2 = {3/pi**2:.5f}",
      abs(mx[2][0] - 3/pi**2) < 1e-3 and abs(mx[2][1] - 1) < 1e-3 and abs(mx[2][2] + 0.4) < 1e-3 and abs(mx[2][3] - C6) < 1e-3)
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
sys.exit(0 if all(res) else 1)
