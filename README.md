# ABC conformer generation for BigSolDB

Adapted version of the artificial bee colony (ABC) conformer search from
[SmartChemDesign/abc](https://github.com/SmartChemDesign/abc), applied to a
small pilot subset of BigSolDB 2.2 (Zenodo record 22648301).

## Contents

- `bees_edited/` — adapted ABC source code (import paths, Windows paths, timeouts,
  unique temporary files, robust RDKit embedding).
- `environment.yml` — conda environment specification (Python 3.10, RDKit,
  OpenBabel, ASE, xtb + xtb-python, PySCF, geometric, rmsd, SciPy, pandas, NumPy).
- `output/conformer_summary.csv` — per-molecule conformer counts for the pilot run.
- `output/FINAL_gaseous_pilot_20261206_203417/` — 23 optimized conformers (XYZ)
  for 10 solutes.

## Setup

Create the environment from the repository root:

```bash
conda env create -f environment.yml
conda activate abc_conformations
```

On Windows the xTB Python API needs the environment's `Library/bin` on `PATH`:

```bash
set PATH=%CONDA_PREFIX%\Library\bin;%PATH%
```

## Get the dataset

The 24 MB dataset is **not included** in this repository. Download
`BigSolDBv2.2.csv` from Zenodo record 22648301
(https://zenodo.org/records/22648301) and place it at `data/BigSolDBv2.2.csv`
relative to the repository root. The batch script uses this path by default;
you can also pass another location with `--dataset`.

## Run a pilot batch

From the repository root:

```bash
python bees_edited/run_multiple_3.py \
  --n-molecules 10 --n-confs 3 \
  --global-iterations 2 --local-iterations 2 \
  --max-cycle-time 75
```

This writes results to `output/` and a summary to `output/conformer_summary.csv`.
Both paths are relative to the repository root and can be overridden with
`--output_root`.

To run a single molecule from a SMILES string (no dataset needed):

```bash
python bees_edited/Run_3.py smiles 'CCO' \
  --n_confs 3 --global_iterations 2 --local_iterations 2 \
  --max_cycle_time 75
```

Each conformer is optimized with GFN2-xTB. The summary CSV lists the number of
retained conformers per molecule.

## MOPAC calculations in water

For every retained conformer, PM7 geometry optimizations are run in implicit
water using MOPAC's COSMO solvation model (`EPS=78.4`) for three charge states:
neutral (`CHARGE=0`), cation (`CHARGE=+1`), and anion (`CHARGE=-1`). Each state
starts from the GFN2-xTB gas-phase conformer geometry and is optimized
independently.

Requires MOPAC 23 (`mopac.exe`) on `PATH` (or pass `--mopac`). From the
repository root:

```bash
python bees_edited/run_mopac.py --workers 8
```

This writes `output/mopac_water_pilot/` with, for each molecule, conformer, and
state, a `.mop` input, `.out` output, `.arc` archive, and `.xyz` final optimized
geometry. `output/mopac_water_pilot/mopac_summary.csv` collects the parsed
heats of formation, COSMO solvation energies/areas/volumes, dipole moments,
orbital energies, convergence flags, and timings for all 69 jobs (10 molecules,
23 conformers, 3 charge states).
