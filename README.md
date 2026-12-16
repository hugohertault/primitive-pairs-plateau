# Coprime pairs of topological degrees: the density 6/π² without decorrelation

Source, code and data of the paper by Hugo Hertault (December 2026).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25092929.svg)](https://doi.org/10.5281/zenodo.25092929)

The paper is archived on Zenodo: <https://doi.org/10.5281/zenodo.25092929> (DOI of all versions).

Two integers drawn independently and uniformly are coprime with probability 6/π². The paper asks what remains of this
number for two integers that are neither independent nor uniform: the degrees of two lattice O(3) sigma models on a
torus, coupled by the constraint that the sum of their topological charge densities is positive on every triangle.

* The whole torus carries two integer degrees. A block with boundary carries two real charges; the statistic studied
  there is the pair of nearest integers, and the result depends on that convention.
* The two block charges are negatively correlated over the measured range (blocks of 2 to 12 lattice spacings,
  β ≤ 1). The frequency with which 2, 3 or 5 divides both rounded charges is nevertheless the product of the two
  separate frequencies, and the fraction of coprime pairs is within 0.014 of 6/π² once each charge fluctuates by more
  than 1.5 units. Several of these deviations are statistically significant.
* The volume N of the torus does not split uniformly between the two maps. At fixed N the fraction of coprime
  splittings has no universal value; over a run in which the volume fluctuates it is 0.613 to 0.616.
* A conditional semiclassical model weighs the splitting (a, N-a) by C(2N, 2a). The paper proves that the coprime
  fraction of this law is φ(N)/N up to O(N^(-1/2+ε)), has no limit, and tends to 6/π² on average over the volume.
* For pairs of integers weighted by a Gaussian of any positive definite shape and any centre, an explicit formula
  gives the weight of the primitive pairs as a sum over the zeros of the Riemann zeta function. The fraction tends to
  6/π² under dilation, and also when the centre grows like the square of the width.

The link between the lattice model and the Gaussian laws is numerical; the paper says what is proved and what is
observed.

## Contents

| Path | Content |
|---|---|
| `paper/primitive_pairs.tex`, `paper/primitive_pairs.pdf` | the paper |
| `code/arithmetic.py` | Lemmas 1 to 3, the counterexample of Section 2 (12 checks) |
| `code/mc_blocks.py` | rounded charges of blocks, Observation 1, Tables 1 to 3 (17 checks) |
| `code/mc_splittings.py` | splittings of the whole torus, Observation 2, Tables 3 to 5 (15 checks) |
| `code/moduli_weight.py` | semiclassical weight, Proposition 1 (16 checks) |
| `code/explicit_formula.py` | explicit formula, Theorem 1, Proposition 2, Table 6 (16 checks) |
| `code/block_convergence.py` | absolute convergence after grouping, Proposition 3 (4 checks) |
| `code/sigma_model.py` | the Monte Carlo simulation (module) |
| `code/gaussian_pairs.py` | lattice sums, Mellin transform, zeta zeros (module) |
| `code/make_figures.py` | the two figures |
| `data/blocks_L96_bins.json.gz` | block runs at L = 96: for each coupling, block size and jackknife bin, the histograms of the rounded pairs and of the integer parts, and the sums for the moments |
| `data/blocks_L96.json` | earlier summary of the same runs (used by the figures; one check verifies that the two files agree) |
| `data/split_L*_b*_s1.json.gz` | time series of the total degrees (a, b), eight runs |
| `data/zeta_zeros.json` | ordinates of the first 1000 zeros of zeta (mpmath) |
| `figures/` | the figures of the paper |
| `expected_output.txt` | output of a reference run of `run_all.sh` |

## Running

Python 3.10 or later with the packages of `requirements.txt`. The reference run used Python 3.13.18, NumPy 2.5.3,
mpmath 1.3.0, SymPy 1.14.0 and Matplotlib 3.11.2.

```
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the six scripts on the stored data (about five minutes) and redraws the figures. Each script prints
the numbers quoted in the paper and a list of checks, and exits with a nonzero status if a check fails; all 80 checks
pass. The checks are numerical controls on sampled values. They do not replace the proofs of the paper.

To regenerate the Monte Carlo data from their fixed seeds:

```
python3 code/mc_blocks.py --run                    # L = 96, four couplings, about 10 minutes on 4 cores
python3 code/mc_splittings.py --run 16 0.5 100000 1  # one run: L, beta, sweeps, seed; 10 to 20 minutes
```

The stored splitting runs are `L = 8` with `beta = 1, 1.5, 2, 3` (200000 sweeps) and `L = 12, 16` with
`beta = 0.5, 1` (100000 sweeps), all with seed 1. All runs were regenerated on a second machine from these seeds and
reproduce the stored data exactly. The block runs were regenerated to produce `blocks_L96_bins.json.gz`; they
reproduce the earlier summary file to 1e-12.

To compile the paper: `cd paper && pdflatex primitive_pairs.tex` (twice). The figures are read from `figures/`.

## Contributors

* **Hugo Hertault**: author of the paper; directed the work, checked the results and takes full responsibility for the content.
* **Claude** (Anthropic): AI assistant; literature search, simulation and verification code, drafting and editing.

## Licence

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0.

© Hugo Hertault, 2026.
