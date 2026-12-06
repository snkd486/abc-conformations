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

The large dataset (`data/BigSolDBv2.2.csv`) and the Miniforge installer are
excluded from this repository. Download the dataset from Zenodo record 22648301.

## Setup

```bash
conda env create -f environment.yml
conda activate abc_conformations
```

On Windows the xTB Python API needs the environment's `Library/bin` on `PATH`:

```bash
set PATH=%CONDA_PREFIX%\Library\bin;%PATH%
```

## Run a pilot batch

```bash
python bees_edited/run_multiple_3.py \
  --dataset D:/bishe/data/BigSolDBv2.2.csv \
  --output_root D:/bishe/output \
  --n-molecules 10 --n-confs 3 \
  --global-iterations 2 --local-iterations 2 \
  --max-cycle-time 75
```

Each conformer is optimized with GFN2-xTB. The summary CSV lists the number of
retained conformers per molecule.
