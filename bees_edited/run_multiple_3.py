"""Batch driver for the adapted ABC conformer generator.

Runs Run_3.py on a small, tractable subset of BigSolDB solutes and records
how many conformers were produced for each molecule.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'Run_3.py'


def safe_name(smiles):
    name = smiles
    for char in '\\/:*?"<>|':
        name = name.replace(char, '_')
    return name.strip().strip('.')[:180] or 'molecule'


def rotatable_bonds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcNumRotatableBonds(mol), mol.GetNumHeavyAtoms()


def load_candidates(dataset, limit, max_rot, max_heavy):
    seen = set()
    chosen = []
    with open(dataset, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get('SMILES_Solute') or '').strip()
            if not smiles or smiles in seen:
                continue
            seen.add(smiles)
            counts = rotatable_bonds(smiles)
            if counts is None:
                continue
            rot, heavy = counts
            if rot < 1 or rot > max_rot or heavy > max_heavy:
                continue
            chosen.append(smiles)
            if len(chosen) >= limit:
                break
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default=str(HERE.parent / 'data' / 'BigSolDBv2.2.csv'))
    parser.add_argument('--output_root', default=str(HERE.parent / 'output'))
    parser.add_argument('--n-molecules', type=int, default=10)
    parser.add_argument('--n-confs', type=int, default=4)
    parser.add_argument('--global-iterations', type=int, default=3)
    parser.add_argument('--local-iterations', type=int, default=3)
    parser.add_argument('--max-cycle-time', type=int, default=120)
    parser.add_argument('--max-rot', type=int, default=3)
    parser.add_argument('--max-heavy', type=int, default=25)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    time_mark = 'pilot_%s' % time.strftime('%Y%m%d_%H%M%S')
    final_dir = output_root / ('FINAL_gaseous_' + time_mark)
    logs_dir = output_root / 'runner_logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    smiles_list = load_candidates(
        args.dataset, args.n_molecules, args.max_rot, args.max_heavy
    )
    print(f'Selected {len(smiles_list)} molecules from {args.dataset}', flush=True)

    summary = []
    for idx, smiles in enumerate(smiles_list, 1):
        name = safe_name(smiles)
        log_path = logs_dir / f'{idx:02d}_{name[:60]}.log'
        cmd = [
            sys.executable, str(SOURCE), 'smiles', smiles,
            '--n_confs', str(args.n_confs),
            '--global_iterations', str(args.global_iterations),
            '--local_iterations', str(args.local_iterations),
            '--time_mark', time_mark,
            '--output_root', str(output_root),
            '--max_cycle_time', str(args.max_cycle_time),
        ]
        started = time.time()
        print(f'[{idx}/{len(smiles_list)}] {smiles}', flush=True)
        with open(log_path, 'w', encoding='utf-8') as log:
            try:
                proc = subprocess.run(
                    cmd, cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT,
                    timeout=args.max_cycle_time + 180,
                    env={**os.environ, 'OMP_NUM_THREADS': '2'},
                )
                status = 'ok' if proc.returncode == 0 else f'exit_{proc.returncode}'
            except subprocess.TimeoutExpired:
                status = 'timeout'

        elapsed = time.time() - started
        ensemble_dir = final_dir / name / 'ENSEMBLE'
        n_confs = len(list(ensemble_dir.glob('*.xyz'))) if ensemble_dir.is_dir() else 0
        print(f'    -> {status}, {n_confs} conformers, {elapsed:.1f}s', flush=True)
        summary.append({
            'smiles': smiles,
            'name': name,
            'status': status,
            'n_conformers': n_confs,
            'ensemble_dir': str(ensemble_dir),
            'log': str(log_path),
            'elapsed_s': round(elapsed, 1),
        })

    summary_path = output_root / 'conformer_summary.csv'
    with open(summary_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Summary written to {summary_path}', flush=True)
    print(f'Conformers written under {final_dir}', flush=True)


if __name__ == '__main__':
    main()
