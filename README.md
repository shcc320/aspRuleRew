# ASP Rule Rewriting Complexity Experiments

This repository provides the experiment driver and result files for a study of how local Answer Set Programming (ASP) rule rewritings affect grounded program structure and solver dynamics.

The experiments compare compact, pairwise-expanded, auxiliary-conflict, and symmetry-breaking encodings for graph coloring. The script also runs semantic sanity checks, timeout-sensitivity checks, and two secondary cross-checks based on N-Queens and sparse directed Hamiltonian-cycle instances.

## Repository structure

```text
code/run_all.py          Main experiment and analysis script
requirements.txt         Python dependencies
results/*.csv            CSV files from the reported experimental run
README.md                Reproduction instructions
```

The result files are:

```text
results/raw_clingo_stats.csv
results/summary_by_variant.csv
results/summary_by_variant_density.csv
results/summary_by_variant_n_density.csv
results/semantic_sanity.csv
results/timeout_sensitivity.csv
results/nqueens_stats.csv
results/hamiltonian_stats.csv
```

## Installation

A recent Python 3 installation is required. The experiments use the Python API of `clingo`.

```bash
python -m pip install -r requirements.txt
```

## Quick check

Use the quick mode to check that the Python environment and clingo installation are working. This mode runs a small smoke test and overwrites the CSV files with quick-test outputs, so use a fresh copy of the repository when reproducing the reported results.

```bash
python code/run_all.py --quick
```

## Reproduce the reported experiment

Run the full experiment from the repository root:

```bash
python code/run_all.py
```

The script runs the graph-coloring transition experiment, semantic sanity checks, timeout-sensitivity runs, N-Queens cross-checks, and sparse directed Hamiltonian-cycle cross-checks. It then regenerates the CSV summaries and may create local figure/table outputs for inspection.

For separate stages, use:

```bash
python code/run_all.py --stage graph
python code/run_all.py --stage semantic
python code/run_all.py --stage timeout
python code/run_all.py --stage secondary
python code/run_all.py --stage render
```

## Notes on runtime

Wall-clock time depends on the local CPU, operating system, Python version, and clingo version. The reported timing values should therefore be interpreted as machine-specific measurements, while structural measures such as grounded atoms and grounded rules should be reproducible under the same clingo version and script configuration.
