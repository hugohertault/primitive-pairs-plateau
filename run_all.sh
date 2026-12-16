#!/bin/sh
# Runs every check of the paper on the stored data and redraws the figures.
# Stops with a nonzero status at the first script that has a failing check.
# The output of a reference run is in expected_output.txt.
set -e
cd "$(dirname "$0")"
for s in arithmetic mc_blocks mc_splittings moduli_weight explicit_formula block_convergence; do
    echo "=== code/$s.py"
    python3 code/$s.py
done
python3 code/make_figures.py
