#!/usr/bin/env python3
"""Block charges of two constrained sigma models (Section 4 of the paper, Tables 1, 2 and 3, Figure 1).

Ensemble: see sigma_model.py.  A block B of b x b plaquettes carries two real charges Q_phi(B), Q_psi(B), the sums of
the two charge densities; their sum is positive.  The density of volume per plaquette is rho and the quantum length is
l_q = rho^(-1/2).  The charges of a block with boundary are not integers.  The statistic studied is the pair of
nearest integers (the "rounded pair"), conditional on the pair being nonzero; the integer parts are used as a
sensitivity test.  For every block size b dividing L the script gives the correlation of the two charges, the
fraction P of coprime rounded pairs, the same fraction for the product of the two marginal laws ("independent"),
for the discrete Gaussian with the measured moments (point values, and masses of unit cells), the total variation
distance to these Gaussians, and the frequencies of simultaneous divisibility.

Errors: jackknife over 10 consecutive bins of 80 configurations.  The file data/blocks_L96_bins.json.gz stores, for
every coupling, block size and bin, the histograms of the rounded pairs and of the integer parts and the sums needed
for the moments, so that every number and every error can be recomputed without the fields.  The earlier summary
data/blocks_L96.json is kept; one check verifies that the two files agree.

Usage:
    python3 mc_blocks.py                 analysis of the stored run and checks (about a minute)
    python3 mc_blocks.py --run [OUT]     regenerate the run (L = 96, four couplings, about 10 minutes on 4 cores)
    python3 mc_blocks.py --run --quick   small run (L = 48), written to data/blocks_quick_bins.json.gz
"""
import sys, os, json, gzip, math
from collections import Counter
from math import gcd
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sigma_model import Sim

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
QUICK = '--quick' in sys.argv
L = 48 if QUICK else 96
BETAS = [0.0, 0.5, 1.0, 1.5]
NTHERM, NMEAS, EVERY = (600, 200, 5) if QUICK else (3000, 800, 10)
C6 = 6/math.pi**2
NBINS = 10


def block(q, b):
    n = q.shape[0]//b
    return q.reshape(n, b, n, b).sum(axis=(1, 3)).ravel()


def lattice(m1, m2, s1, s2):
    n = int(max(abs(m1), abs(m2)) + 10*max(s1, s2)) + 2
    a = np.arange(-n, n+1); X, Y = np.meshgrid(a, a, indexing='ij')
    return n, X, Y


def gauss_points(m1, m2, s1, s2, r):
    """Law on Z^2 proportional to the bivariate Gaussian density at the integer points (a discrete Gaussian)."""
    n, X, Y = lattice(m1, m2, s1, s2); x, y = (X-m1)/s1, (Y-m2)/s2
    w = np.exp(-(x*x - 2*r*x*y + y*y)/(2*(1-r*r)))
    return n, X, Y, w/w.sum()


def gauss_cells(m1, m2, s1, s2, r, k=16):
    """Law of the nearest integers to a bivariate Gaussian vector: mass of each unit cell (midpoint rule, k x k)."""
    n, X, Y = lattice(m1, m2, s1, s2); w = np.zeros(X.shape); off = (np.arange(k)+0.5)/k - 0.5
    for dx in off:
        for dy in off:
            x, y = (X+dx-m1)/s1, (Y+dy-m2)/s2
            w += np.exp(-(x*x - 2*r*x*y + y*y)/(2*(1-r*r)))
    return n, X, Y, w/w.sum()


def prim_fraction(n, X, Y, w):
    """Fraction of coprime pairs of a law on Z^2, conditional on the pair being nonzero."""
    w = w.copy(); w[n, n] = 0
    return float(w[np.gcd(X, Y) == 1].sum()/w.sum())


def gaussian_fraction(m1, m2, s1, s2, r):
    return prim_fraction(*gauss_points(m1, m2, s1, s2, r))


def tv_distance(h, n, X, Y, w):
    """Total variation distance between an empirical law of pairs (Counter h) and a law on the lattice, both
    conditional on the pair being nonzero."""
    w = w.copy(); w[n, n] = 0; w /= w.sum(); e = np.zeros_like(w); out = 0
    for (a, c), m in h.items():
        if (a, c) == (0, 0): continue
        if abs(a) <= n and abs(c) <= n: e[a+n, c+n] = m
        else: out += m
    tot = e.sum() + out
    return float(0.5*(np.abs(e/tot - w).sum() + out/tot))


def P_hist(h):
    num = sum(m for (a, c), m in h.items() if gcd(a, c) == 1); den = sum(m for (a, c), m in h.items() if (a, c) != (0, 0))
    return num/den


def P_indep(h):
    """Coprime fraction of the product of the two marginal laws of h, conditional on a nonzero pair (exact sum)."""
    A, C = Counter(), Counter()
    for (a, c), m in h.items(): A[a] += m; C[c] += m
    n = sum(A.values()); num = sum(ma*mc for a, ma in A.items() for c, mc in C.items() if gcd(a, c) == 1)
    return num/(n*n - A[0]*C[0])


def divis(h, q):
    """Frequencies of q | a and q | c jointly, product of the two marginal frequencies (all pairs, (0, 0) included)."""
    n = sum(h.values()); j = sum(m for (a, c), m in h.items() if a % q == 0 and c % q == 0)
    pa = sum(m for (a, c), m in h.items() if a % q == 0); pc = sum(m for (a, c), m in h.items() if c % q == 0)
    return j/n, pa*pc/n/n


def moments(S, n):
    mx, my = S[0]/n, S[1]/n; vx, vy = S[2]/n - mx*mx, S[3]/n - my*my
    return mx, my, math.sqrt(vx), math.sqrt(vy), (S[4]/n - mx*my)/math.sqrt(vx*vy)


def analyse(row):
    """All statistics of one block size, with jackknife errors over the stored bins."""
    bins = row['bins']; nb = len(bins)
    H = [Counter({(a, c): m for a, c, m in b['near']}) for b in bins]
    F = [Counter({(a, c): m for a, c, m in b['floor']}) for b in bins]
    S = [np.array(b['S']) for b in bins]; n = [b['n'] for b in bins]

    def stats(idx):
        h = sum((H[i] for i in idx), Counter()); f = sum((F[i] for i in idx), Counter())
        mx, my, sx, sy, r = moments(sum(S[i] for i in idx), sum(n[i] for i in idx))
        P, Pi = P_hist(h), P_indep(h)
        return np.array([r, P, Pi, P - Pi, P_hist(f), sx, sy, mx, my])
    full = stats(range(nb))
    jk = np.array([stats([j for j in range(nb) if j != i]) for i in range(nb)])
    err = np.sqrt((nb-1)/nb*((jk-jk.mean(0))**2).sum(0))
    h = sum(H, Counter()); N = sum(n)
    out = dict(b=row['b'], corr=full[0], corr_err=err[0], P=full[1], P_err=err[1], Pind=full[2], Pind_err=err[2],
               dP=full[3], dP_err=err[3], Pfloor=full[4], sd_a=full[5], sd_c=full[6], m_a=full[7], m_c=full[8],
               m_a_err=err[7], m_c_err=err[8], w=full[7]+full[8], nblocks=N, hist=h,
               halves=(sum(H[0::2], Counter()), sum(H[1::2], Counter())),
               frac=sum(b['dist'][0] for b in bins)/N,
               four=[math.hypot(sum(b['four'][k][0] for b in bins), sum(b['four'][k][1] for b in bins))/N for k in range(6)])
    return out


def hist(a, c):
    """Histogram of integer pairs as a sorted list [a, c, count]."""
    off = 4096; key = (a.astype(np.int64)+off)*(2*off) + (c.astype(np.int64)+off)
    k, n = np.unique(key, return_counts=True)
    return [[int(x//(2*off))-off, int(x % (2*off))-off, int(m)] for x, m in zip(k, n)]


def detail(BP, BQ, nbins=NBINS):
    """Per-bin sufficient statistics of the block charges: everything the analysis needs, without the raw fields."""
    out = []
    for sel in np.array_split(np.arange(BP.shape[0]), nbins):
        x, y = BP[sel].ravel(), BQ[sel].ravel()
        four = [[float(np.cos(2*np.pi*k*v).sum()), float(np.sin(2*np.pi*k*v).sum())] for v in (x, y) for k in (1, 2, 3)]
        out.append(dict(n=int(x.size), S=[float(v) for v in (x.sum(), y.sum(), (x*x).sum(), (y*y).sum(), (x*y).sum())],
                        dist=[float(np.abs(x-np.rint(x)).sum()), float(np.abs(y-np.rint(y)).sum())], four=four,
                        near=hist(np.rint(x).astype(int), np.rint(y).astype(int)),
                        floor=hist(np.floor(x).astype(int), np.floor(y).astype(int))))
    return out


def run(beta):
    s = Sim(L, beta, seed=1000+int(100*beta))
    while s.nviol() > 0: s.sweep(hard=False)       # reach the constrained set
    for _ in range(NTHERM): s.sweep()
    QP, QQ, rho_t, maxv, intdev = [], [], [], 0, 0.0
    for _ in range(NMEAS):
        for _ in range(EVERY): s.sweep()
        qp, qq = s.charges(); QP.append(qp); QQ.append(qq)
        rho_t.append((qp+qq).sum()/L**2); maxv = max(maxv, s.nviol())
        intdev = max(intdev, abs(qp.sum()-round(qp.sum())), abs(qq.sum()-round(qq.sum())))
    rho = float(np.mean(rho_t))
    rows = []
    for b in [b for b in range(1, L//2+1) if L % b == 0]:
        BP = np.array([block(x, b) for x in QP]); BQ = np.array([block(x, b) for x in QQ])
        rows.append(dict(b=b, bins=detail(BP, BQ)))
    x = np.array(rho_t)-rho; ac = [1.0]
    for t in range(1, 60):
        ac.append(float((x[:-t]*x[t:]).mean()/x.var()))
        if ac[-1] < 0.05: break
    tau = 0.5+sum(ac[1:])
    return dict(beta=beta, L=L, rho=rho, rho_drift=float(np.mean(rho_t[-NMEAS//4:])-np.mean(rho_t[:NMEAS//4])),
                tau_rho=tau*EVERY, maxviol=maxv, intdev=intdev, rho_t=[float(v) for v in rho_t], rows=rows)


if __name__ == '__main__':
    stored = os.path.join(DATA, 'blocks_quick_bins.json.gz' if QUICK else 'blocks_L96_bins.json.gz')
    if '--run' in sys.argv:
        extra = [a for a in sys.argv[1:] if not a.startswith('--')]
        out = extra[0] if extra else stored
        with Pool(4) as p: R = p.map(run, BETAS)
        with gzip.open(out, 'wt') as g: json.dump(R, g, separators=(',', ':'))
    else:
        R = json.load(gzip.open(stored, 'rt'))
    L = R[0]['L']
    res = []

    def check(n, ok):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ")+n)
    for r in R:
        r['rows'] = [analyse(w) for w in r['rows']]
        for w in r['rows']:
            w['size_q'] = w['b']*math.sqrt(r['rho'])
            if w['sd_a'] >= 0.3:
                args = (w['w']/2, w['w']/2, w['sd_a'], w['sd_c'], w['corr'])
                gp, gc = gauss_points(*args), gauss_cells(*args)
                w['Pgauss'], w['Pcell'] = prim_fraction(*gp), prim_fraction(*gc)
                w['tv_p'], w['tv_c'] = tv_distance(w['hist'], *gp), tv_distance(w['hist'], *gc)
                w['Psep'] = gaussian_fraction(w['m_a'], w['m_c'], w['sd_a'], w['sd_c'], w['corr'])
                h1, h2 = w['halves']; n2 = sum(m for k, m in h2.items() if k != (0, 0))
                keys = set(h1) | set(h2); n1 = sum(m for k, m in h1.items() if k != (0, 0))
                w['tv_half'] = 0.5*sum(abs(h1[k]/n1 - h2[k]/n2) for k in keys if k != (0, 0))
            else:
                w['Pgauss'] = w['Pcell'] = w['Psep'] = w['tv_p'] = w['tv_c'] = w['tv_half'] = float('nan')
        print(f"\nbeta={r['beta']}  L={r['L']}  rho={r['rho']:.4f} per plaquette  l_q={1/math.sqrt(r['rho']):.2f}  "
              f"drift={r['rho_drift']:+.4f}  tau_int(rho)={r['tau_rho']:.0f} sweeps")
        print("   b  b/l_q  volume   sd_phi sd_psi  corr           P                P_indep          P - P_indep        P_floor  "
              "P_gauss  P_cells  TV_pts  TV_cells TV_halves  dist    |F1|")
        for w in r['rows']:
            print(f"  {w['b']:2d} {w['size_q']:6.2f} {w['w']:7.2f} {w['sd_a']:7.4f} {w['sd_c']:6.4f} {w['corr']:+.3f}({w['corr_err']:.3f})"
                  f"  {w['P']:.6f}({w['P_err']:.6f})  {w['Pind']:.4f}({w['Pind_err']:.4f})  {w['dP']:+.4f}({w['dP_err']:.4f})"
                  f"  {w['Pfloor']:.6f}  {w['Pgauss']:.6f} {w['Pcell']:.6f}  {w['tv_p']:.4f}  {w['tv_c']:.4f}   {w['tv_half']:.4f}"
                  f"    {w['frac']:.3f}  {w['four'][0]:.4f}")
    print("\nSimultaneous divisibility of the rounded pair by q: joint frequency / product of the marginal frequencies / 1/q^2")
    for r in R:
        for w in r['rows']:
            if w['sd_a'] >= 1.0 and w['b'] <= L//4:
                print(f"  beta={r['beta']} b={w['b']:2d}: " + "   ".join(
                    f"q={q}: {divis(w['hist'], q)[0]:.5f} / {divis(w['hist'], q)[1]:.5f} / {1/q/q:.5f}" for q in (2, 3, 5)))
    print("\nDeviation from 6/pi^2 in the selection sd(Q_phi) > 1.5, b <= L/4:")
    for r in R:
        for w in r['rows']:
            if w['sd_a'] > 1.5 and w['b'] <= L//4:
                print(f"  beta={r['beta']} b={w['b']:2d}: P - 6/pi^2 = {w['P']-C6:+.6f}, {(w['P']-C6)/w['P_err']:+.2f} standard errors;"
                      f" floor - nearest = {w['Pfloor']-w['P']:+.5f}; sd_psi = {w['sd_c']:.4f}")
    print()
    check("constraint A_phi + A_psi > 0 holds on every triangle in every measured configuration", all(r['maxviol'] == 0 for r in R))
    check("total charges are integers (max deviation %.1e)" % max(r['intdev'] for r in R), max(r['intdev'] for r in R) < 1e-8)
    old = os.path.join(DATA, 'blocks_L96.json')
    if not QUICK and os.path.exists(old):
        O = json.load(open(old))
        dev = max(abs(w[k]-v[k]) for r, o in zip(R, O) for w, v in zip(r['rows'], o['rows']) for k in ('P', 'Pfloor', 'corr', 'sd_a', 'sd_c', 'w', 'frac'))
        check(f"the binned file reproduces the summary file blocks_L96.json (P, P_floor, correlation, widths; max dev. {dev:.1e})", dev < 1e-9)
    sel = lambda cond: [(r, w) for r in R for w in r['rows'] if w['b'] <= L//4 and cond(r, w)]
    check("b = 1: a plaquette charge lies in (-1, 1), so every nonzero rounded pair is coprime (P = 1 exactly)",
          all(r['rows'][0]['P'] == 1.0 and max(max(abs(a), abs(c)) for a, c in r['rows'][0]['hist']) <= 1 for r in R))
    S1 = sel(lambda r, w: w['sd_a'] >= 1.0 and r['beta'] <= 1.0)
    d1 = max(abs(w['dP']) for r, w in S1); z1 = max(abs(w['dP'])/w['dP_err'] for r, w in S1)
    check(f"beta <= 1, sd >= 1: |P - P_indep| <= {d1:.4f} on {len(S1)} lines (largest ratio to its paired jackknife error: {z1:.1f})", d1 < 0.010)
    small = [(r['beta'], w['b'], round(float(w['P']), 3), round(float(w['Pind']), 3)) for r in R for w in r['rows'] if w['sd_a'] < 1.0 and w['P'] < w['Pind']-0.01]
    check("below sd = 1 the constraint lowers the coprime fraction w.r.t. independent pairs on some lines: %s" % small, len(small) >= 3)
    S15 = sel(lambda r, w: w['sd_a'] > 1.5); S15b = sel(lambda r, w: w['sd_a'] > 1.5 and w['sd_c'] > 1.5)
    m15 = max(abs(w['P']-C6) for r, w in S15); m15b = max(abs(w['P']-C6) for r, w in S15b)
    check(f"sd(Q_phi) > 1.5, b <= L/4: |P - 6/pi^2| <= {m15:.6f} on {len(S15)} lines (both widths > 1.5: {m15b:.6f} on {len(S15b)} lines)",
          m15 < 0.014 and m15b < 0.013)
    zs = sorted(((w['P']-C6)/w['P_err'] for r, w in S15), key=abs, reverse=True)
    check(f"the same lines are not all statistically compatible with 6/pi^2: deviations of {zs[0]:+.1f}, {zs[1]:+.1f}, {zs[2]:+.1f}, {zs[3]:+.1f} "
          f"jackknife standard errors", sum(abs(z) > 3 for z in zs) >= 3)
    cs = {r['beta']: [w['corr'] for w in r['rows'] if 2 <= w['b'] <= L//8] for r in R if r['beta'] <= 1.0}
    check("beta <= 1, b = 2..L/8: the correlation of the two block charges is negative (from %s) and its magnitude decreases slowly with b "
          "(ratio b = 12 to b = 2: %s)" % ({k: (round(float(v[0]), 3), round(float(v[-1]), 3)) for k, v in cs.items()}, [round(float(v[-1]/v[0]), 2) for v in cs.values()]),
          all(max(v) < -0.1 for v in cs.values()) and all(0.6 < v[-1]/v[0] < 1 for v in cs.values()))
    sl = []
    for r in R:
        ws = [w for w in r['rows'] if 2 <= w['b'] <= L//8]
        sl.append(np.polyfit(np.log([w['b'] for w in ws]), np.log([w['sd_a']**2 for w in ws]), 1)[0])
    check("var(block charge) ~ b^e over b = 2..L/8 with e = %s" % np.round(sl, 2), all(1.7 < s < 2.3 for s in sl))
    onset = []
    for r in R:
        ws = [w for w in r['rows'] if w['b'] <= L//4]
        k = next(i for i in range(len(ws)) if all(abs(v['P']-C6) < 0.03 for v in ws[i:]))
        onset.append((ws[k]['size_q'], ws[k]['w'], ws[k]['sd_a']))
    print("   onset of the 0.03 band (size/l_q, volume, sd):", [tuple(round(float(x), 2) for x in o) for o in onset])
    check("the coprime fraction stays within 0.03 of 6/pi^2 from %.1f-%.1f quantum lengths on, up to b = L/4, for all beta" % (min(o[0] for o in onset), max(o[0] for o in onset)),
          all(2 < o[0] < 7 for o in onset))
    fl = max(S15, key=lambda rw: abs(rw[1]['Pfloor']-rw[1]['P']))
    check(f"sd > 1.5: integer parts instead of nearest integers change P by at most {abs(fl[1]['Pfloor']-fl[1]['P']):.5f} "
          f"(beta = {fl[0]['beta']}, b = {fl[1]['b']}), more than the 0.014 band", 0.014 < abs(fl[1]['Pfloor']-fl[1]['P']) < 0.03)
    dg = max(abs(w['P']-w['Pgauss']) for r, w in S1); dc = max(abs(w['P']-w['Pcell']) for r, w in S1)
    check(f"beta <= 1, sd >= 1: P differs from the Gaussian value by at most {dg:.5f} (point values) and {dc:.5f} (unit cells)", dg < 0.009 and dc < 0.009)
    ds = max(abs(w['Psep']-w['Pgauss']) for r, w in S1); dss = max(abs(w['P']-w['Psep']) for r, w in S1)
    asym = max(abs(w['m_a']-w['m_c'])/w['w'] for r, w in S1)
    check(f"the Gaussian values use the common centre (volume/2, volume/2) imposed by the exchange symmetry; with the two measured means "
          f"(relative asymmetry up to {asym:.3f}) they move by at most {ds:.5f} and P stays within {dss:.5f}", ds < 0.003 and dss < 0.010)
    S8 = [(r, w) for r, w in S1 if w['b'] <= 8]
    check("beta <= 1, sd >= 1, b <= 8: total variation distance to the Gaussian laws %.3f to %.3f, above the split-half distance (%.3f to %.3f): "
          "the law of the rounded pair is measurably not Gaussian" % (min(min(w['tv_p'], w['tv_c']) for r, w in S8), max(max(w['tv_p'], w['tv_c']) for r, w in S8),
                                                                      min(w['tv_half'] for r, w in S8), max(w['tv_half'] for r, w in S8)),
          all(min(w['tv_p'], w['tv_c']) > w['tv_half'] for r, w in S8))
    dj = {q: max(abs(divis(w['hist'], q)[0]-divis(w['hist'], q)[1]) for r, w in S1) for q in (2, 3, 5)}
    du = {q: max(abs(divis(w['hist'], q)[0]-1/q/q) for r, w in S1) for q in (2, 3, 5)}
    check(f"beta <= 1, sd >= 1: joint divisibility by q = 2, 3, 5 equals the product of the marginal frequencies within {dj[2]:.4f}, {dj[3]:.4f}, "
          f"{dj[5]:.4f}; distance to 1/q^2: {du[2]:.4f}, {du[3]:.4f}, {du[5]:.4f}", dj[2] < 0.004 and dj[3] < 0.004 and dj[5] < 0.004 and du[5] > 0.05)
    d0 = [round(r['rows'][0]['frac'], 3) for r in R]
    f1 = max(w['four'][0] for r in R for w in r['rows'] if w['sd_a'] >= 0.7 and w['b'] <= L//4)
    check(f"fractional parts: mean distance to the nearest integer at b = 1 is {d0} (0.25 if uniform); first Fourier coefficient "
          f"|E exp(2 pi i Q)| <= {f1:.3f} once sd >= 0.7", max(d0) < 0.2 and f1 < 0.03)
    print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
    sys.exit(0 if all(res) else 1)
