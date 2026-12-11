# Coprime pairs of topological degrees: the density 6/π² without decorrelation

Source, code and data of the paper by Hugo Hertault (December 2026).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25092929.svg)](https://doi.org/10.5281/zenodo.25092929)

The paper is archived on Zenodo: <https://doi.org/10.5281/zenodo.25092929> (DOI of all versions).

Two integers drawn independently and uniformly are coprime with probability 6/π². The paper asks what remains of this
number for the two degrees of a pair of maps that are neither independent nor uniform: two lattice O(3) sigma models
on a torus, coupled by the constraint that the sum of their topological charge densities is positive on every triangle.

* The degrees of blocks are anticorrelated at every scale, and the fraction of blocks with coprime degrees is
  nevertheless 6/π² as soon as each degree fluctuates by about one and a half units.
* The volume N of the torus does not split uniformly between the two maps. At fixed N the fraction of coprime
  splittings has no universal value; averaged over the fluctuations of N it is 6/π².
* Semiclassically, the volumes of the moduli spaces of holomorphic pairs weigh the splitting (a, N-a) by C(2N, 2a).
* For pairs of integers weighted by a Gaussian of any covariance and centre, an explicit formula gives the weight of
  the primitive pairs as a sum over the zeros of the Riemann zeta function.

## Contents

| Path | Content |
|---|---|
| `paper/primitive_pairs.tex`, `paper/primitive_pairs.pdf` | the paper |
| `code/arithmetic.py` | Lemmas 1 and 2 (8 checks) |
| `code/mc_blocks.py` | block degrees, Table 1 (10 checks) |
| `code/mc_splittings.py` | splittings of the whole torus, Tables 2 and 3 (12 checks) |
| `code/moduli_weight.py` | semiclassical weight, Proposition 1 (12 checks) |
| `code/explicit_formula.py` | explicit formula, Theorem 1, Table 4 (14 checks) |
| `code/block_convergence.py` | absolute convergence in blocks, Proposition 2 (4 checks) |
| `code/sigma_model.py` | the Monte Carlo simulation (module) |
| `code/gaussian_pairs.py` | lattice sums, Mellin transform, zeta zeros (module) |
| `code/make_figures.py` | the two figures |
| `data/blocks_L96.json` | block statistics of the four runs at L = 96 |
| `data/split_L*_b*_s1.json.gz` | time series of the total degrees (a, b), eight runs |
| `data/zeta_zeros.json` | ordinates of the first 1000 zeros of zeta (mpmath) |
| `figures/` | the figures of the paper |

## Running

Python 3.10 or later with the packages of `requirements.txt`.

```
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the six scripts on the stored data (about three minutes) and redraws the figures. Each script prints
the numbers quoted in the paper and a list of checks; all 60 checks pass.

To regenerate the Monte Carlo data from their fixed seeds:

```
python3 code/mc_blocks.py --run                    # L = 96, four couplings, about 10 minutes on 4 cores
python3 code/mc_splittings.py --run 16 0.5 100000 1  # one run: L, beta, sweeps, seed; 10 to 20 minutes
```

The stored splitting runs are `L = 8` with `beta = 1, 1.5, 2, 3` (200000 sweeps) and `L = 12, 16` with
`beta = 0.5, 1` (100000 sweeps), all with seed 1. All runs were regenerated on a second machine from these seeds and
reproduce the stored data exactly.

To compile the paper: `cd paper && pdflatex primitive_pairs.tex` (twice).

## Contributors

* **Hugo Hertault**: author of the paper; directed the work, checked the results and takes full responsibility for the content.
* **Claude** (Anthropic): AI assistant; literature search, simulation and verification code, drafting and editing.

## Licence

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0.

© Hugo Hertault, 2026.
