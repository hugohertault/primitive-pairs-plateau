#!/usr/bin/env python3
"""Block degrees of two constrained sigma models (Section 3 of the paper, Table 1, Figure 1).

Ensemble: see sigma_model.py.  The number of quanta of a block B of b x b plaquettes is Q_phi(B) + Q_psi(B) > 0, the
density of quanta per plaquette is rho, and the quantum length is l_q = rho^(-1/2).  For every block size b dividing L:
correlation of the two block charges, their standard deviations, and the fraction of blocks whose degrees (nearest
integers, pairs (0,0) excluded) are coprime, compared with independent degrees (each Q_phi paired with the Q_psi of a
randomly chosen other block) and with 6/pi^2.  Errors: jackknife over 10 consecutive bins of configurations.

Usage:
    python3 mc_blocks.py                 analysis of the stored run data/blocks_L96.json and checks (seconds)
    python3 mc_blocks.py --run [OUT]     regenerate the run (L = 96, four couplings, about 10 minutes on 4 cores)
    python3 mc_blocks.py --run --quick   small run (L = 48), written to data/blocks_quick.json
"""
import sys, os, json, math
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


def block(q, b):
    n = q.shape[0]//b
    return q.reshape(n, b, n, b).sum(axis=(1, 3)).ravel()


gvec = np.vectorize(gcd)


def gaussian_fraction(m1, m2, s1, s2, r):
    """Primitive fraction of the pairs (a, c) != (0, 0) of Z^2 weighted by a bivariate Gaussian (exact lattice sum)."""
    n = int(max(abs(m1), abs(m2)) + 10*max(s1, s2)) + 2
    a = np.arange(-n, n+1); X, Y = np.meshgrid(a, a, indexing='ij')
    x, y = (X-m1)/s1, (Y-m2)/s2
    w = np.exp(-(x*x - 2*r*x*y + y*y)/(2*(1-r*r))); w[n, n] = 0
    return float(w[np.gcd(X, Y) == 1].sum()/w.sum())


def pfrac(a, c):
    nz = (a != 0) | (c != 0)
    return (gvec(a[nz], c[nz]) == 1).mean()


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
    rho = float(np.mean(rho_t)); rng = np.random.default_rng(7)
    rows = []
    for b in [b for b in range(1, L//2+1) if L % b == 0]:
        BP = np.array([block(x, b) for x in QP]); BQ = np.array([block(x, b) for x in QQ])
        A = np.rint(BP).astype(int); Cc = np.rint(BQ).astype(int)
        perm = rng.permutation(Cc.size)
        Cs = Cc.ravel()[perm].reshape(Cc.shape)

        def stats(sel):
            bp, bq = BP[sel].ravel(), BQ[sel].ravel()
            return np.array([np.corrcoef(bp, bq)[0, 1], pfrac(A[sel].ravel(), Cc[sel].ravel()),
                             pfrac(A[sel].ravel(), Cs[sel].ravel()),
                             pfrac(np.floor(BP[sel]).astype(int).ravel(), np.floor(BQ[sel]).astype(int).ravel())])
        full = stats(np.arange(NMEAS))
        bins = np.array_split(np.arange(NMEAS), 10)
        jk = np.array([stats(np.concatenate([bb for j, bb in enumerate(bins) if j != i])) for i in range(10)])
        err = np.sqrt(9/10*((jk-jk.mean(0))**2).sum(0))
        rows.append(dict(b=b, size_q=b*math.sqrt(rho), w=float((BP+BQ).mean()), sd_w=float((BP+BQ).std()),
                         sd_a=float(BP.std()), sd_c=float(BQ.std()), corr=full[0], corr_err=err[0], P=full[1], P_err=err[1],
                         Pind=full[2], Pind_err=err[2], Pfloor=full[3], frac=float(np.abs(BP-np.rint(BP)).mean())))
    x = np.array(rho_t)-rho; ac = [1.0]
    for t in range(1, 60):
        ac.append(float((x[:-t]*x[t:]).mean()/x.var()))
        if ac[-1] < 0.05: break
    tau = 0.5+sum(ac[1:])
    return dict(beta=beta, L=L, rho=rho, rho_drift=float(np.mean(rho_t[-NMEAS//4:])-np.mean(rho_t[:NMEAS//4])),
                tau_rho=tau*EVERY, maxviol=maxv, intdev=intdev, rows=rows)


if __name__ == '__main__':
    stored = os.path.join(DATA, 'blocks_quick.json' if QUICK else 'blocks_L96.json')
    if '--run' in sys.argv:
        extra = [a for a in sys.argv[1:] if not a.startswith('--')]
        out = extra[0] if extra else stored
        with Pool(4) as p: R = p.map(run, BETAS)
        json.dump(R, open(out, 'w'), default=float, indent=1)
    else:
        R = json.load(open(stored))
    L = R[0]['L']
    res = []

    def check(n, ok):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ")+n)
    for r in R:
        print(f"\nbeta={r['beta']}  L={r['L']}  rho={r['rho']:.4f} quanta/plaquette  l_q={1/math.sqrt(r['rho']):.2f}  "
              f"drift={r['rho_drift']:+.4f}  tau_int(rho)={r['tau_rho']:.0f} sweeps")
        print("   b  b/l_q    <w>   sd_a   corr          P              P_indep        P_floor  |frac|  P_gauss")
        for w in r['rows']:
            w['Pgauss'] = gaussian_fraction(w['w']/2, w['w']/2, w['sd_a'], w['sd_c'], w['corr'])
            print(f"  {w['b']:2d} {w['size_q']:6.2f} {w['w']:7.1f} {w['sd_a']:6.2f} {w['corr']:+.3f}({w['corr_err']:.3f})"
                  f"  {w['P']:.3f}({w['P_err']:.3f})  {w['Pind']:.3f}({w['Pind_err']:.3f})  {w['Pfloor']:.3f}    {w['frac']:.3f}   {w['Pgauss']:.3f}")
    print()
    check("constraint A_phi + A_psi > 0 holds on every triangle in every measured configuration", all(r['maxviol'] == 0 for r in R))
    check("total charges are integers (max deviation %.1e)" % max(r['intdev'] for r in R), max(r['intdev'] for r in R) < 1e-8)
    ok = all(abs(w['P']-w['Pind']) < 3*math.hypot(w['P_err'], w['Pind_err'])+0.01 for r in R for w in r['rows'] if w['sd_a'] >= 1.0 and w['b'] <= L//4)
    check("primitive fraction = that of independent degrees with the same marginals once sd >= 1 (3 sigma + 0.01)", ok)
    small = [(r['beta'], w['b'], round(w['P'], 3), round(w['Pind'], 3)) for r in R for w in r['rows'] if w['sd_a'] < 1.0 and w['P'] < w['Pind']-0.01]
    check("below sd = 1 the constraint lowers the primitive fraction w.r.t. independent degrees: %s" % small, len(small) >= 3)
    ok = all(abs(w['P']-C6) < max(0.02, 3*w['P_err']) for r in R for w in r['rows'] if w['sd_a'] >= 1.5 and w['b'] <= L//4)
    check("primitive fraction within 0.02 (or 3 sigma) of 6/pi^2 on all blocks whose degrees fluctuate by sd >= 1.5", ok)
    ok = all(all(w['corr'] < -0.1 for w in r['rows'] if 2 <= w['b'] <= L//8) and
             np.ptp([w['corr'] for w in r['rows'] if 2 <= w['b'] <= L//8]) < 0.15 for r in R if r['beta'] <= 1.0)
    check("beta <= 1: block correlation of the two degrees is negative and does not decay with block size (b = 2..L/8)", ok)
    sl = []
    for r in R:
        ws = [w for w in r['rows'] if 2 <= w['b'] <= L//8]
        sl.append(np.polyfit(np.log([w['b'] for w in ws]), np.log([w['sd_a']**2 for w in ws]), 1)[0])
    check("area law: var(block degree) ~ b^s with s = %s" % np.round(sl, 2), all(1.7 < s < 2.3 for s in sl))
    onset = []
    for r in R:
        ws = [w for w in r['rows'] if w['b'] <= L//4]
        k = next(i for i in range(len(ws)) if all(abs(v['P']-C6) < 0.03 for v in ws[i:]))
        onset.append((ws[k]['size_q'], ws[k]['w'], ws[k]['sd_a']))
    print("   onset of the 0.03 band (size/l_q, quanta, sd):", [tuple(round(x, 2) for x in o) for o in onset])
    check("the primitive fraction stays within 0.03 of 6/pi^2 from %.1f-%.1f quantum lengths on, for all beta" % (min(o[0] for o in onset), max(o[0] for o in onset)),
          all(2 < o[0] < 7 for o in onset))
    ok = all(abs(w['Pfloor']-w['P']) < 0.03 for r in R for w in r['rows'] if w['sd_a'] >= 1.5 and w['b'] <= L//4)
    check("rounding convention irrelevant once sd >= 1.5 (floor vs nearest integer within 0.03)", ok)
    dg = max(abs(w['P']-w['Pgauss']) for r in R if r['beta'] <= 1.0 for w in r['rows'] if w['sd_a'] >= 1.0 and w['b'] <= L//4)
    check("beta <= 1, sd >= 1: the primitive fraction is that of a bivariate Gaussian with the measured means, widths and "
          "correlation, within %.3f" % dg, dg < 0.012)
    print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
    sys.exit(0 if all(res) else 1)
