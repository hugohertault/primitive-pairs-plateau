#!/usr/bin/env python3
"""The explicit formula for primitive Gaussian pairs (Section 7 of the paper, Theorem 1, Proposition 2, Table 6).

    N_prim(t, m) = A/zeta(2) + 2 E0 + sum_rho Gt(rho)/zeta'(rho) + sum_{k>=1} Gt(-2k)/zeta'(-2k)

checked against exact sums over the lattice, centred (m = 0, where Gt(s) = (1/2) t^(-s/2) Gamma(s/2) Z_Q(s/2)) and
off centre, together with the dilation law, the decay of the terms and the rates of approach to 6/pi^2.
Notation and numerical method: gaussian_pairs.py.   Run: python3 explicit_formula.py   (a few minutes)
"""
import sys, os, math
import numpy as np, mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_pairs import load_zeros, forms, Nprim_direct, make_Gt, zero_terms, triv_terms, ZQ, simpson, window_fraction

mp.mp.dps = 20
GAM = load_zeros()
C6 = 6/math.pi**2
res = []


def check(n, ok):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ")+n)


# 1. centred case, large sigma: closed-form transform, 30 pairs of zeros and the trivial terms k = 1, 2
print("Centred Gaussians (m = 0):")
print("   r     sigma   P             N - (A - 1)   residual N_prim - A/zeta(2) - 2   zeros + trivial   zeros alone")
rows = []
for r in (0.0, -0.4):
    for sig in (10, 20, 40, 80):
        Np, Nt = Nprim_direct(sig, r, (0.0, 0.0)); t, M, Minv, D, A = forms(sig, r); tt = mp.mpf(1)/(2*mp.mpf(sig)**2)
        zt = 0
        for g in GAM[:30]:
            rho = mp.mpc(0.5, g)
            zt += 2*mp.re(mp.gamma(rho/2)*tt**(-rho/2)*ZQ(rho/2, r)/(2*mp.zeta(rho, derivative=1)))
        tr = sum((-1)**k*mp.sqrt(D)/(2*mp.pi)*mp.factorial(k)/mp.factorial(2*k)*(D*tt)**k*ZQ(k+1, r)/mp.zeta(2*k+1) for k in (1, 2))
        resid = Np - A*C6 - 2
        rows.append((r, sig, Np/Nt, Nt-(A-1), resid, float(zt+tr), float(zt), A))
        print(f"   {r:+.1f}  {sig:3d}   {Np/Nt:.7f}   {Nt-(A-1):+.1e}     {resid:+.5e}                  {float(zt+tr):+.5e}      {float(zt):+.3e}")
rel = max(abs(w[4]-w[5])/abs(w[4]) for w in rows); ab = max(abs(w[4]-w[5]) for w in rows)
check(f"centred: N = A - 1 and N_prim = A/zeta(2) + 2 + (30 pairs of zeros) + (trivial terms k = 1, 2): largest error {ab:.1e} on N_prim, "
      f"{rel:.1e} relative to the residual (r = 0 and -0.4, sigma = 10..80)",
      all(abs(w[3]) < 1e-6 for w in rows) and rel < 2e-5)
check("centred: P - 6/pi^2 = (2 + 6/pi^2)/A within 5% (sigma = 10..80, both correlations)",
      all(abs((w[2]-C6)/((2+C6)/w[7]) - 1) < 0.05 for w in rows))
w80 = [w for w in rows if w[0] == 0.0 and w[1] == 80][0]
check(f"centred, sigma = 80, r = 0: the residual {w80[4]:+.2e} is carried by the zeros ({w80[6]:+.2e})", abs(w80[6]) > abs(w80[4]))

# 2. closed form of the trivial terms at m = 0, and convergence of their series
dev = 0
for r in (0.0, -0.4):
    D = 4/(1-r*r); t = mp.mpf(1)/50
    for k in (1, 2, 3):
        old = (-1)**k/mp.factorial(k)*t**k*mp.diff(lambda s: ZQ(s, r), -k)/(2*mp.zeta(-2*k, derivative=1))
        new = (-1)**k*mp.sqrt(D)/(2*mp.pi)*mp.factorial(k)/mp.factorial(2*k)*(D*t)**k*ZQ(k+1, r)/mp.zeta(2*k+1)
        dev = max(dev, abs(old/new-1))
check(f"centred: the residue at s = -2k equals (-1)^k (sqrt D/2pi) k!/(2k)! (Dt)^k Z_Q(k+1)/zeta(2k+1) (k = 1, 2, 3; max rel. dev. {float(dev):.1e})", dev < 1e-12)
r = 0.0; D = 4; t = mp.mpf(1)/8
terms = [abs(mp.sqrt(D)/(2*mp.pi)*mp.factorial(k)/mp.factorial(2*k)*(D*t)**k*ZQ(k+1, r)/mp.zeta(2*k+1)) for k in range(1, 26)]
rat = [float(terms[i+1]/terms[i]) for i in range(len(terms)-1)]
check(f"centred, sigma = 2: the series of trivial terms converges faster than geometrically (term ratios {rat[0]:.2f} -> {rat[-1]:.3f})",
      all(rat[i+1] < rat[i] for i in range(len(rat)-1)) and rat[-1] < 0.05)

# 3. the quadrature of the Mellin transform reproduces Gamma * Epstein at m = 0
sv = simpson(np.ones(40001), 1/40000)
check(f"Simpson's rule on 40001 points integrates a constant on [0, 1] to {sv:.15f}", abs(sv-1) < 1e-14)
Gt0, A0, E00, t0 = make_Gt(5, 0.0, (0.0, 0.0))


def exact_Gt0(s):
    if isinstance(s, complex):
        z = mp.mpc(s.real, s.imag)
        return complex(0.5*mp.mpf(t0)**(-z/2)*mp.gamma(z/2)*ZQ(z/2, 0.0))
    k = int(round(-s/2))
    return complex(0.5*mp.mpf(t0)**k*(-1)**k/mp.factorial(k)*mp.diff(lambda z: ZQ(z, 0.0), -k))


dev = 0
for s_ in (complex(0.5, GAM[0]), complex(0.5, GAM[1]), -2.0, -4.0):
    ex = exact_Gt0(s_); dev = max(dev, abs(Gt0(s_)-ex)/abs(ex))
check(f"m = 0: quadrature Gt(s) = (1/2) t^(-s/2) Gamma(s/2) Z_Q(s/2) at the first two zeros and at s = -2, -4 (max rel. dev. {dev:.1e})", dev < 1e-5)


# 4. dilation: (t, m) -> (t/lam^2, lam m) maps G(x) to G(x/lam)
def G_at(sig, r, m, x):
    t, M, *_ = forms(sig, r); R = int(math.hypot(*m)/x + 12*sig/x) + 3; a = np.arange(-R, R+1); X, Y = np.meshgrid(a, a, indexing='ij')
    dx, dy = x*X-m[0], x*Y-m[1]; w = np.exp(-t*(M[0, 0]*dx*dx + 2*M[0, 1]*dx*dy + M[1, 1]*dy*dy)); w[R, R] = 0
    return w.sum()


dev = max(abs(G_at(3*2.5, -0.4, (3*3.3, 3*1.7), x)/G_at(2.5, -0.4, (3.3, 1.7), x/3) - 1) for x in (0.7, 1.9, 4.4, 9.0))
check(f"dilation: G for (sigma, m) scaled by 3 equals G(x/3) of the original (max rel. dev. {dev:.1e}), hence Gt scales as lam^s", dev < 1e-10)

# 5. the explicit formula off centre
print("\nOff centre:")
print("   sigma  r      m             N_prim exact     A/zeta(2)+2E0   residual        zeros          trivial        error")
worst = 0; zero_dom = None
for sig, r, m in ((5, 0.0, (0.0, 0.0)), (5, 0.0, (3.3, 1.7)), (5, -0.4, (6.2, 4.9)), (4, 0.0, (10.0, 10.0)), (4, 0.0, (10.0, 9.0))):
    Np, Nt = Nprim_direct(sig, r, m); Gt, A, E0, t = make_Gt(sig, r, m)
    main = A/float(mp.zeta(2)) + 2*E0; zt = zero_terms(Gt, GAM[:200]); tr = triv_terms(Gt, 6)
    err = Np - main - zt.sum() - tr; worst = max(worst, abs(err))
    if m == (10.0, 10.0): zero_dom = (zt.sum(), tr, Np-main)
    if m == (10.0, 9.0): zero_alt = zt.sum()
    print(f"   {sig}  {r:+.1f}  ({m[0]:4.1f},{m[1]:4.1f})  {Np:15.9f}  {main:13.6f}  {Np-main:+.6e}  {zt.sum():+.6e}  {tr:+.3e}  {err:+.1e}")
check(f"off-centre explicit formula, 200 pairs of zeros + 6 trivial terms, five centres (m = 0 included): max error {worst:.1e} on N_prim ~ 60-100", worst < 1e-7)
check(f"far from the origin the residual is carried by the zeros: centre (10,10), residual {zero_dom[2]:+.4f}, zeros {zero_dom[0]:+.4f}, trivial terms "
      f"{zero_dom[1]:+.4f}; centre (10,9), zeros {zero_alt:+.4f}", abs(zero_dom[0]) > 10*abs(zero_dom[1]) and abs(zero_alt) > 0.01)

# 6. the terms of the sum over zeros decay exponentially in gamma
Gt, A, E0, t = make_Gt(5, 0.0, (3.3, 1.7)); zt = zero_terms(Gt, GAM[:300]); g = np.array(GAM[:300])
n0 = int(np.argmax(np.abs(zt) < 1e-9)); sel = np.arange(300) < n0     # initial segment above the quadrature noise floor (about 1e-9)
sl = np.polyfit(g[sel], np.log(np.abs(zt[sel])), 1)[0]
check(f"off centre (sigma 5, m = (3.3,1.7)): above the quadrature noise the zero terms decay like exp({sl:.2f} gamma), compatible with the "
      f"bound exp(-(pi/4 - eps) gamma) (pi/4 = 0.785); from gamma = {g[~sel][0]:.0f} on they are below 1e-9", -1.0 < sl < -0.6)

# 7. dilation law on exact counts: N_prim(lam) - A lam^2/zeta(2) - 2 E0 - trivial(lam) = sum_rho lam^rho Gt_1(rho)/zeta'(rho)
Gt1, A1, E01, t1 = make_Gt(3, 0.0, (3.3, 1.7))
dev = 0
print()
for lam in (1.0, 2.0, 3.0):
    Np, Nt = Nprim_direct(3*lam, 0.0, (3.3*lam, 1.7*lam))
    lhs = Np - A1*lam**2/float(mp.zeta(2)) - 2*E01 - triv_terms(Gt1, 6, lam)
    rhs = zero_terms(Gt1, GAM[:200], lam).sum(); dev = max(dev, abs(lhs-rhs))
    print(f"   lam={lam}: exact zero part {lhs:+.6e}, from the zeros of the lam=1 profile {rhs:+.6e}")
check(f"dilation law: the zero part at lam = 2, 3 is predicted from the profile at lam = 1 (terms lam^rho, max error {dev:.1e})", dev < 1e-6)

# 8. rates of approach to 6/pi^2 along a ray, far from the origin (E0 ~ 0), exact counts
print("\nApproach to 6/pi^2 along the ray sigma = 0.5 lam, m = (3 lam, 3 lam), r = -0.4 (E0 = exp(-60) at every lam):")
print("   lam    sigma    P - 6/pi^2      lam |P - 6/pi^2|   lam^1.5 |P - 6/pi^2|")
ray = []
for lam in (1, 1.5, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64):
    Np, Nt = Nprim_direct(0.5*lam, -0.4, (3.0*lam, 3.0*lam)); d = Np/Nt - C6; ray.append((lam, d))
    print(f"   {lam:5.1f}  {0.5*lam:5.2f}   {d:+.3e}      {lam*abs(d):.4f}             {lam**1.5*abs(d):.4f}")
grid = np.exp(np.linspace(0, math.log(64), 481)); fine = []
for lam in grid:
    Np, Nt = Nprim_direct(0.5*lam, -0.4, (3.0*lam, 3.0*lam)); fine.append(Np/Nt - C6)
fine = np.array(fine); p1 = grid*np.abs(fine); p15 = grid**1.5*np.abs(fine); late = grid >= 1.5
print(f"   grid of {len(grid)} values of lam, equally spaced in log lam between 1 and 64:")
print(f"   max lam |P - 6/pi^2| = {p1.max():.4f} at lam = {grid[p1.argmax()]:.2f};  max lam^1.5 |P - 6/pi^2| = {p15.max():.4f} at lam = {grid[p15.argmax()]:.2f};"
      f"  for lam >= 1.5: {p15[late].max():.4f} at lam = {grid[late][p15[late].argmax()]:.2f}")
check("unconditional rate: lam |P - 6/pi^2| below 0.5 on the sampled grid, lam = 1..64", p1.max() < 0.5 and all(l*abs(d) < 0.5 for l, d in ray))
check(f"lam^(3/2) |P - 6/pi^2| below 0.5 on the sampled grid; its largest value for lam >= 1.5 is {p15[late].max():.3f}, above 0.24 "
      f"(at lam = 5 it is {5**1.5*abs(dict(ray)[5]):.4f})", p15.max() < 0.5 and p15[late].max() > 0.24 and 5**1.5*abs(dict(ray)[5]) > 0.24)
ns = int((np.sign(fine[1:]) != np.sign(fine[:-1])).sum())
check(f"the correction changes sign {ns} times on the grid (it oscillates in log lam)", ns >= 5)

# 9. centre growing like the square of the width (Proposition 2): widths lam, centre (0.3 lam^2, 0.3 lam^2), r = -0.4,
#    which is the growth of the block charges (centre ~ area, width ~ side)
print("\nCentre growing as lam^2: widths lam, centre (0.3 lam^2, 0.3 lam^2), r = -0.4:")
traj = []
for lam in np.unique(np.round(np.exp(np.linspace(0, math.log(100), 120)), 2)):
    traj.append((lam, window_fraction(lam, lam, -0.4, (0.3*lam*lam, 0.3*lam*lam)) - C6))
traj = np.array(traj); q = traj[:, 0]*np.abs(traj[:, 1])/np.log(traj[:, 0]+math.e)
for lam, d in traj[::17]: print(f"   lam = {lam:6.2f}   P - 6/pi^2 = {d:+.3e}   lam |P - 6/pi^2| / ln(lam + e) = {lam*abs(d)/math.log(lam+math.e):.4f}")
check(f"Proposition 2: lam |P - 6/pi^2| / ln(lam + e) <= {q.max():.3f} on {len(traj)} values of lam between 1 and 100, "
      f"and <= {q[traj[:, 0] >= 5].max():.4f} for lam >= 5", q.max() < 0.5 and q[traj[:, 0] >= 5].max() < 0.006)
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
sys.exit(0 if all(res) else 1)
