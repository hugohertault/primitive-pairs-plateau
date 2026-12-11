#!/usr/bin/env python3
"""Figures of the paper, from the stored data (writes figures/fig1_blocks.pdf and figures/fig2_fixedN_rate.pdf)."""
import os, sys, json, gzip, math
from math import gcd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_pairs import Nprim_direct
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
C6 = 6/math.pi**2
cols = ['#257de0', '#f47230', '#00b894', '#f2a600']; marks = ['o', 's', '^', 'D']
INK, MUTED = '#333333', '#777777'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK,
                     'pdf.fonttype': 42})

# Figure 1: blocks
R = json.load(open(os.path.join(DATA, 'blocks_L96.json')))
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), constrained_layout=True)
for r, c, m in zip(R, cols, marks):
    ws = [w for w in r['rows'] if w['b'] <= r['L']//4]
    ax[0].errorbar([w['size_q'] for w in ws], [w['P'] for w in ws], yerr=[w['P_err'] for w in ws], color=c, marker=m, ms=3.5, lw=1,
                   capsize=0, label=r'$\beta=%.1f$' % r['beta'])
    ws2 = [w for w in r['rows'] if w['b'] <= r['L']//8]
    ax[1].errorbar([w['size_q'] for w in ws2], [w['corr'] for w in ws2], yerr=[w['corr_err'] for w in ws2], color=c, marker=m,
                   ms=3.5, lw=1, capsize=0, label=r'$\beta=%.1f$' % r['beta'])
ax[0].axhline(C6, color=MUTED, lw=0.8, ls='--'); ax[0].text(15, C6+0.02, r'$6/\pi^2$', color=INK)
ax[0].set_ylabel('primitive fraction'); ax[1].set_ylabel(r'corr$(Q_\phi,Q_\psi)$')
ax[1].axhline(0, color='#bbbbbb', lw=0.6)
for a in ax:
    a.set_xscale('log'); a.set_xlim(0.25, 35); a.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    a.xaxis.set_major_formatter(FixedFormatter(['0.3', '1', '3', '10', '30'])); a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel(r'block size $b/\ell_q$')
ax[1].set_ylim(-0.47, 0.05)
ax[0].legend(frameon=False, fontsize=7, loc='upper right')
fig.savefig(os.path.join(FIG, 'fig1_blocks.pdf')); fig.savefig('/tmp/fig1.png', dpi=170)

# Figure 2: fixed volume (left), rate of approach (right)
d = json.load(gzip.open(os.path.join(DATA, 'split_L12_b0.5_s1.json.gz'), 'rt')); ab = np.array(d['ab']); a = ab[:, 0]; N = ab.sum(1)
vols = [n for n in sorted(set(N.tolist())) if (N == n).sum() > 0.03*len(N)]
P = [np.mean(np.gcd(a[N == n], n) == 1) for n in vols]
F = [sum(gcd(k, n) == 1 for k in range(1, n+1))/n for n in vols]


def g1(n, s):
    k = np.arange(-60, n+61); w = np.exp(-(k-n/2)**2/(2*s*s)); return w[np.gcd(k, n) == 1].sum()/w.sum()


G = [g1(n, a[N == n].std()) for n in vols]
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), constrained_layout=True)
ax[0].plot(vols, F, color=cols[1], marker='s', ms=3.5, lw=1, label=r'$\varphi(N)/N$')
ax[0].plot(vols, G, color=cols[2], marker='^', ms=3.5, lw=1, label='Gaussian, same width')
ax[0].plot(vols, P, color=cols[0], marker='o', ms=4, lw=0, label='Monte Carlo')
ax[0].axhline(C6, color=MUTED, lw=0.8, ls='--')
ax[0].set_xlabel(r'volume $N$'); ax[0].set_ylabel(r'primitive fraction at fixed $N$'); ax[0].set_ylim(0.2, 1.3)
ax[0].set_yticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax[0].set_xticks(vols[::2]); ax[0].legend(frameon=False, fontsize=7, loc='upper left', ncol=3, columnspacing=1.0, handletextpad=0.4)
lam = np.unique(np.round(np.exp(np.linspace(0, math.log(64), 60)), 2)); dev = []
for l in lam:
    Np, Nt = Nprim_direct(0.5*l, -0.4, (3.0*l, 3.0*l)); dev.append(abs(Np/Nt - C6))
ax[1].loglog(lam, dev, color=cols[0], marker='o', ms=2.5, lw=0.8, label=r'$|P(\lambda)-6/\pi^2|$, exact')
ax[1].loglog(lam, 0.3*lam**-1.5, color=INK, lw=0.8, ls='--', label=r'$0.3\,\lambda^{-3/2}$')
ax[1].loglog(lam, 0.3*lam**-1.0, color=MUTED, lw=0.8, ls=':', label=r'$0.3\,\lambda^{-1}$')
ax[1].set_xlabel(r'dilation $\lambda$'); ax[1].set_ylabel(r'distance to $6/\pi^2$'); ax[1].set_ylim(1e-6, 1)
ax[1].legend(frameon=False, fontsize=7, loc='lower left')
fig.savefig(os.path.join(FIG, 'fig2_fixedN_rate.pdf')); fig.savefig('/tmp/fig2.png', dpi=170)
print('figures written')
