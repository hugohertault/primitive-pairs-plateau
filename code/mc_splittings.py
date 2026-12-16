#!/usr/bin/env python3
"""How the total volume of the torus splits between the two maps (Section 5 of the paper, Tables 4 and 5).

Total degrees (a, b) = (deg phi, deg psi) of the whole periodic L x L torus in the ensemble of sigma_model.py; the
volume is N = a + b.  After relaxation and 2000 thermalisation sweeps the total charges are recorded every 2 sweeps.

Usage:
    python3 mc_splittings.py                           analysis of the stored runs data/split_*.json.gz and checks
    python3 mc_splittings.py --run L BETA NS SEED [DIR] regenerate one run of NS sweeps into DIR (default data/);
                                                       L = 16, NS = 100000 takes about 10 minutes
Stored runs (seed 1): L = 8, beta = 1, 1.5, 2, 3 (NS = 200000); L = 12 and 16, beta = 0.5 and 1 (NS = 100000).
"""
import sys, os, json, gzip, math, glob, time, warnings
from math import gcd
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')

if len(sys.argv) > 1 and sys.argv[1] == '--run':
    from sigma_model import Sim
    L, beta, NS, seed = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    outdir = sys.argv[6] if len(sys.argv) > 6 else DATA
    s = Sim(L, beta, seed=seed)
    while s.nviol() > 0: s.sweep(hard=False)
    for _ in range(2000): s.sweep()
    out = []; t0 = time.time()
    for i in range(NS):
        s.sweep()
        if i % 2 == 0:
            a, b = [float(q.sum()) for q in s.charges()]
            out.append((round(a), round(b)))
    with gzip.open(os.path.join(outdir, f'split_L{L}_b{beta}_s{seed}.json.gz'), 'wt') as g:
        json.dump(dict(L=L, beta=beta, ab=out, t=time.time()-t0), g, separators=(',', ':'))
    sys.exit(0)

res = []


def check(name, ok):
    res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)


def phi_ratio(n):
    return sum(gcd(k, n) == 1 for k in range(1, n+1)) / n


T19 = 2.093024      # 97.5% quantile of Student's law with 19 degrees of freedom


def blocked(x, nb=20):
    """Mean and standard error from nb consecutive batches (sample standard deviation of the batch means)."""
    m = [v.mean() for v in np.array_split(np.asarray(x, float), nb)]
    return float(np.mean(m)), float(np.std(m, ddof=1)/math.sqrt(nb))


def tau_int(x, wmax=5000):
    x = np.asarray(x, float) - np.mean(x); v = x.var(); t = 0.5
    if v == 0: return float('inf')
    for k in range(1, wmax):
        c = np.dot(x[:-k], x[k:]) / (len(x)-k) / v
        if c < 0.05: break
        t += c
    return t


def gauss_1d(n, s):
    """P(gcd(a, n) = 1) for a on Z with weight exp(-(a - n/2)^2 / 2 s^2)."""
    k = np.arange(-60, n+61); w = np.exp(-(k-n/2)**2/(2*s*s))
    return float(w[np.gcd(k, n) == 1].sum()/w.sum())


def gauss_2d(m1, m2, C):
    """Primitive fraction of the pairs of Z^2 weighted by the Gaussian of mean (m1, m2) and covariance C."""
    s = math.sqrt(max(C[0, 0], C[1, 1])); n = int(max(m1, m2) + 10*s) + 2
    a = np.arange(-n, n+1); X, Y = np.meshgrid(a, a, indexing='ij'); Ci = np.linalg.inv(C); x, y = X-m1, Y-m2
    w = np.exp(-0.5*(Ci[0, 0]*x*x + 2*Ci[0, 1]*x*y + Ci[1, 1]*y*y)); w[n, n] = 0
    return float(w[np.gcd(X, Y) == 1].sum()/w.sum())


S = {}
for f in sorted(glob.glob(os.path.join(DATA, 'split_L*_s1.json.gz'))):
    d = json.load(gzip.open(f, 'rt')); ab = np.array(d['ab']); a, b = ab[:, 0], ab[:, 1]; N = a + b
    pr = np.array([gcd(int(x), int(y)) == 1 for x, y in zip(a, b)], float)
    phi = np.array([phi_ratio(int(n)) for n in N])
    vols = [n for n in sorted(set(N.tolist())) if (N == n).sum() > 0.03*len(N)]
    ratios = [a[N == n].std() / (math.sqrt(n)/2) for n in vols]
    ratios_u = [a[N == n].std() / math.sqrt(((n+1)**2-1)/12) for n in vols]
    narrow = [a[N == n].std() for n in vols]
    cond = [(n, float((N == n).mean()), float(a[N == n].std()), float(pr[N == n].mean()), phi_ratio(n),
             gauss_1d(n, max(a[N == n].std(), 0.05))) for n in vols]
    r = dict(L=d['L'], beta=d['beta'], n=len(a), Nm=N.mean(), sdN=N.std(), neg=float(np.mean((a < 0) | (b < 0))),
             minfrac=float((np.minimum(a, b)/N).min()),
             changes=int((np.diff(a) != 0).sum()), corr=float(np.corrcoef(a, b)[0, 1]), tau=tau_int(a),
             ratio=float(np.mean(ratios)), ratio_u=float(np.max(ratios_u)), sd_cond=(min(narrow), max(narrow)),
             P=blocked(pr), F=blocked(phi), D=blocked(pr - phi), asym=blocked(a - b), cond=cond,
             vol_share=float((N*pr).mean()/N.mean()),
             div={q: (float(((a % q == 0) & (b % q == 0)).mean()), float((a % q == 0).mean()*(b % q == 0).mean())) for q in (2, 3, 5)},
             G2=gauss_2d(a.mean(), b.mean(), np.cov(a, b)) if a.std() > 0.3 else float('nan'))
    S[(d['L'], d['beta'])] = r
    print(f"L={r['L']:2d} beta={r['beta']}: samples={r['n']} <N>={r['Nm']:.1f} sd(N)={r['sdN']:.2f} changes of a={r['changes']} "
          f"tau_int(a)={r['tau']:.0f} samples  corr(a,b)={r['corr']:+.3f}  sd(a|N)={r['sd_cond'][0]:.2f}..{r['sd_cond'][1]:.2f} "
          f"= {r['ratio']:.2f} x sqrt(N)/2  (<= {r['ratio_u']:.2f} x uniform)  min(a,b)/N >= {r['minfrac']:.2f}\n"
          f"     P_prim={r['P'][0]:.3f}({r['P'][1]:.3f})  <phi(N)/N>={r['F'][0]:.3f}({r['F'][1]:.3f})  diff={r['D'][0]:+.3f}({r['D'][1]:.3f})"
          f"  bivariate Gaussian={r['G2']:.3f}  <a-b>={r['asym'][0]:+.2f}({r['asym'][1]:.2f})")
    if r['changes'] >= 1500:
        print(f"     P_prim = {r['P'][0]:.5f}, 95% interval from 20 batches [{r['P'][0]-T19*r['P'][1]:.5f}, {r['P'][0]+T19*r['P'][1]:.5f}];"
              f"  share of the volume in coprime configurations E[N I]/E[N] = {r['vol_share']:.5f}\n"
              "     both degrees divisible by q, joint / product of marginals / 1/q^2: " +
              "   ".join(f"q={q}: {r['div'][q][0]:.5f} / {r['div'][q][1]:.5f} / {1/q/q:.5f}" for q in (2, 3, 5)))
big = [(12, 1.0), (12, 0.5), (16, 1.0), (16, 0.5)]
eq = big + [(8, 1.0)]
c6 = 6/math.pi**2
print("\nAt fixed volume N (volumes holding more than 3% of a run):")
print("   L beta    N  share  sd(a|N)  P_prim  phi(N)/N  Gaussian of the same width centred on N/2")
for k in eq:
    for n, fr, sd, P, F, G in S[k]['cond']:
        print(f"  {k[0]:2d} {k[1]:.1f}  {n:3d}  {fr:.3f}   {sd:.2f}    {P:.3f}   {F:.3f}     {G:.3f}")
print()
check("no negative degree in any measured configuration", all(S[k]['neg'] == 0 for k in S))
check("equilibrium runs change a at least 1500 times; beta >= 1.5 on 8x8 is frozen (< 50 changes)",
      all(S[k]['changes'] >= 1500 for k in eq) and all(S[(8, bb)]['changes'] < 50 for bb in (1.5, 2.0, 3.0)))
check("the splitting law is not uniform: sd(a|N) <= 0.3 x the uniform sd on 0..N in every equilibrium run",
      all(S[k]['ratio_u'] <= 0.3 for k in eq))
check("its width grows like sqrt(N): sd(a|N) / (sqrt(N)/2) between 0.45 and 0.65 for N from 10 to 70",
      all(0.45 <= S[k]['ratio'] <= 0.65 for k in eq))
check("it is centred on N/2: |<a-b>| < 3 sigma in the four large runs",
      all(abs(S[k]['asym'][0]) < 3*S[k]['asym'][1] + 1e-9 for k in big))
check("the smaller degree is at least 0.18 N in every equilibrium configuration", min(S[k]['minfrac'] for k in eq) >= 0.18)
allc = [c for k in eq for c in S[k]['cond']]
dphi = max(abs(c[3]-c[4]) for c in allc); dg = max(abs(c[3]-c[5]) for c in allc)
rms = lambda i: math.sqrt(np.mean([(c[3]-c[i])**2 for c in allc]))
nd = len({c[0] for c in allc})
check(f"at fixed N the primitive fraction is NOT phi(N)/N (max deviation {dphi:.2f}, rms {rms(4):.4f} over {len(allc)} pairs (run, volume), "
      f"{nd} distinct volumes)", dphi > 0.25)
check(f"at fixed N it is that of a Gaussian of the measured width centred on N/2 (max deviation {dg:.3f}, rms {rms(5):.3f})",
      dg < 0.13 and rms(5) < 0.04)
c38 = {k: [c for c in S[k]['cond'] if c[0] == 38][0] for k in ((12, 0.5), (16, 1.0))}
check("the same volume N = 38 in two runs: P = %.6f at width %.3f (L = 12, beta = 0.5) and P = %.6f at width %.3f (L = 16, beta = 1); "
      "phi(38)/38 = %.3f" % (c38[(12, 0.5)][3], c38[(12, 0.5)][2], c38[(16, 1.0)][3], c38[(16, 1.0)][2], c38[(12, 0.5)][4]),
      c38[(12, 0.5)][3] - c38[(16, 1.0)][3] > 0.08)
check("averaged over the run: primitive fraction = <phi(N)/N> within 2 sigma in the four large runs",
      all(abs(S[k]['D'][0]) < 2*S[k]['D'][1] for k in big))
check("averaged over the run: primitive fraction within 0.01 of 6/pi^2 in the four large runs (%s)" % ", ".join(f"{S[k]['P'][0]:.4f}" for k in big),
      all(abs(S[k]['P'][0] - c6) < 0.01 for k in big))
ins = [k for k in big if abs(S[k]['P'][0] - c6) < T19*S[k]['P'][1]]
check(f"6/pi^2 lies inside the 95% batch interval in {len(ins)} of the four large runs; outside for L = 16, beta = 0.5 "
      f"(lower end {S[(16, 0.5)]['P'][0]-T19*S[(16, 0.5)]['P'][1]:.5f})", len(ins) == 3 and (16, 0.5) not in ins)
dj = max(abs(S[k]['div'][q][0]-S[k]['div'][q][1]) for k in ((12, 0.5), (16, 0.5)) for q in (2, 3, 5))
check(f"L = 12, 16 at beta = 0.5: both degrees divisible by q = 2, 3, 5 with the product of the marginal frequencies within {dj:.4f}", dj < 0.005)
check("averaged over the run: primitive fraction = that of the bivariate Gaussian with the measured means and covariance, "
      "within 2 sigma, in the five equilibrium runs", all(abs(S[k]['P'][0] - S[k]['G2']) < 2*S[k]['P'][1] for k in eq))
check("8x8, beta=1: conditional width below 1.05 and primitive fraction below <phi(N)/N> by more than 1.5 sigma",
      S[(8, 1.0)]['sd_cond'][1] < 1.05 and S[(8, 1.0)]['D'][0] < -1.5*S[(8, 1.0)]['D'][1])
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
sys.exit(0 if all(res) else 1)
