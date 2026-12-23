#!/usr/bin/env python3
"""Run MOPAC PM7 COSMO (water) calculations on ABC conformer ensembles.

For every conformer in the ENSEMBLE directories, three charge states are
computed independently: neutral (0), cation (+1), anion (-1).  Each job is a
PM7 geometry optimization in implicit water (COSMO, EPS=78.4) starting from
the GFN2-xTB gas-phase conformer geometry.

Outputs per conformer/state:
    <state>.mop   MOPAC input
    <state>.out   MOPAC output (energies, orbital levels, charges, timings)
    <state>.arc   MOPAC archive (optimization summary + trajectory)
    <state>.xyz   final optimized geometry (extracted from the .arc file)

A machine-readable summary of all jobs is written to mopac_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENSEMBLE_ROOT = REPO_ROOT / "output" / "FINAL_gaseous_pilot_20261206_203417"
DEFAULT_SUMMARY = REPO_ROOT / "output" / "conformer_summary.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "mopac_water_pilot"
DEFAULT_STATES = "neutral:0,cation:1,anion:-1"

STATES_RE = re.compile(r"^([A-Za-z0-9_-]+):([+-]?\d+)$")


def parse_states(spec: str) -> list[tuple[str, int]]:
    states = []
    for item in spec.split(","):
        m = STATES_RE.match(item.strip())
        if not m:
            raise ValueError(f"Invalid state specification: {item!r}")
        states.append((m.group(1), int(m.group(2))))
    return states


def read_conformer_xyz(path: Path) -> tuple[list[str], str]:
    """Return (coordinate lines, comment) from an XYZ file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0].strip())
    coords = lines[2 : 2 + n_atoms]
    if len(coords) != n_atoms:
        raise ValueError(f"XYZ atom count mismatch in {path}")
    return coords, lines[1].strip() if len(lines) > 1 else ""


def build_mopac_input(
    coords: list[str], state: str, charge: int, method: str, epsilon: float,
    extra_keywords: str, title: str,
) -> str:
    keywords = [method, f"EPS={epsilon:g}", f"CHARGE={charge:+d}" if charge else "CHARGE=0"]
    if extra_keywords.strip():
        keywords.append(extra_keywords.strip())
    # MOPAC line 1: keywords; line 2: blank (default multiplicity); line 3: title;
    # remaining lines: Cartesian coordinates in Angstroms.
    lines = [" ".join(keywords), "", f"{title} | {state}", *coords]
    return "\n".join(lines) + "\n"


def find_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_out(text: str) -> dict:
    """Extract key quantities from a MOPAC .out file."""
    return {
        "charge_on_system": find_float(r"CHARGE ON SYSTEM\s*=\s*([+-]?\d+)", text),
        "heat_of_formation_kcal_mol": find_float(
            r"FINAL HEAT OF FORMATION\s*=\s*([+-]?\d+\.\d+)\s+KCAL/MOL", text
        ),
        "heat_of_formation_kj_mol": find_float(
            r"FINAL HEAT OF FORMATION\s*=\s*[+-]?\d+\.\d+\s+KCAL/MOL\s*=\s*([+-]?\d+\.\d+)\s+KJ/MOL",
            text,
        ),
        "dielectric_energy_ev": find_float(r"DIELECTRIC ENERGY\s*=\s*([+-]?\d+\.\d+)\s+EV", text),
        "cosmo_area_a2": find_float(r"COSMO AREA\s*=\s*(\d+\.\d+)\s+SQUARE ANGSTROMS", text),
        "cosmo_volume_a3": find_float(r"COSMO VOLUME\s*=\s*(\d+\.\d+)\s+CUBIC ANGSTROMS", text),
        "gradient_norm": find_float(r"GRADIENT NORM\s*=\s*(\d+\.\d+)", text),
        "homo_ev": find_float(r"HOMO LUMO ENERGIES \(EV\)\s*=\s*([+-]?\d+\.\d+)", text),
        "lumo_ev": find_float(r"HOMO LUMO ENERGIES \(EV\)\s*=\s*[+-]?\d+\.\d+\s+([+-]?\d+\.\d+)", text),
        "alpha_somo_ev": find_float(r"ALPHA SOMO LUMO \(EV\)\s*=\s*([+-]?\d+\.\d+)", text),
        "alpha_lumo_ev": find_float(r"ALPHA SOMO LUMO \(EV\)\s*=\s*[+-]?\d+\.\d+\s+([+-]?\d+\.\d+)", text),
        "beta_somo_ev": find_float(r"BETA\s+SOMO LUMO \(EV\)\s*=\s*([+-]?\d+\.\d+)", text),
        "beta_lumo_ev": find_float(r"BETA\s+SOMO LUMO \(EV\)\s*=\s*[+-]?\d+\.\d+\s+([+-]?\d+\.\d+)", text),
        "ionization_potential_ev": find_float(r"IONIZATION POTENTIAL\s*=\s*(\d+\.\d+)\s+EV", text),
        "molecular_weight": find_float(r"MOLECULAR WEIGHT\s*=\s*(\d+\.\d+)", text),
        "scf_converged": "SCF FIELD WAS ACHIEVED" in text,
        "geometry_optimized": any(marker in text for marker in (
            "GEOMETRY OPTIMISED", "HERBERTS TEST WAS SATISFIED", "1SCF WAS SPECIFIED"
        )),
        "ended_normally": "JOB ENDED NORMALLY" in text,
        "formula": (re.search(r"Empirical Formula:\s*(.+)", text).group(1).strip()
                    if re.search(r"Empirical Formula:\s*(.+)", text) else ""),
        "warnings": "; ".join(sorted(set(re.findall(
            r"(?m)^\s*(THE GEOMETRY MAY NOT BE COMPLETELY OPTIMIZED|"
            r"TRUST RADIUS NOW LESS THAN.*|SCF FIELD DID NOT CONVERGE.*|"
            r"ERROR.*)$", text
        )))),
    }


def parse_arc_geometry(arc_text: str) -> list[str]:
    """Extract final coordinates from the 'FINAL GEOMETRY OBTAINED' section."""
    marker = "FINAL GEOMETRY OBTAINED"
    if marker not in arc_text:
        raise ValueError("No FINAL GEOMETRY OBTAINED section in .arc file")
    tail = arc_text.split(marker, 1)[1].splitlines()
    coords = []
    for line in tail:
        parts = line.split()
        if len(parts) < 4:
            if coords:
                break
            continue
        symbol = parts[0]
        if not re.fullmatch(r"[A-Za-z]{1,2}", symbol):
            if coords:
                break
            continue
        try:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            if coords:
                break
            continue
        coords.append(f"{symbol:<3s} {x:16.8f} {y:16.8f} {z:16.8f}")
    if not coords:
        raise ValueError("Could not parse final geometry from .arc file")
    return coords


def parse_arc_dipole(arc_text: str) -> float | None:
    return find_float(r"DIPOLE\s*=\s*(\d+\.\d+)\s+DEBYE", arc_text)


def run_one_job(job: dict) -> dict:
    out_dir: Path = job["out_dir"]
    job_dir = out_dir / job["smiles"] / job["conformer"]
    job_dir.mkdir(parents=True, exist_ok=True)
    stem = job["state"]

    input_text = build_mopac_input(
        job["coords"], job["state"], job["charge"],
        job["method"], job["epsilon"], job["extra_keywords"], job["smiles"],
    )

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mopac_") as scratch:
        scratch_path = Path(scratch)
        (scratch_path / "job.mop").write_text(input_text, encoding="ascii")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run(
                [job["mopac"], "job.mop"],
                cwd=scratch_path, env=env,
                capture_output=True, text=True, timeout=job["timeout"],
            )
        except subprocess.TimeoutExpired:
            return {**job, "status": "timeout", "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": f"MOPAC exceeded {job['timeout']} s"}

        out_file = scratch_path / "job.out"
        arc_file = scratch_path / "job.arc"
        if not out_file.exists():
            return {**job, "status": "error", "elapsed_s": round(time.monotonic() - t0, 2),
                    "error": f"no .out file; stdout={proc.stdout!r} stderr={proc.stderr!r}"}

        out_text = out_file.read_text(encoding="utf-8", errors="replace")
        arc_text = arc_file.read_text(encoding="utf-8", errors="replace") if arc_file.exists() else ""
        parsed = parse_out(out_text)

        # Persist MOPAC inputs/outputs with descriptive names.
        (job_dir / f"{stem}.mop").write_text(input_text, encoding="ascii")
        shutil.copyfile(out_file, job_dir / f"{stem}.out")
        if arc_file.exists():
            shutil.copyfile(arc_file, job_dir / f"{stem}.arc")

        geom = None
        geom_error = None
        if arc_text:
            try:
                geom = parse_arc_geometry(arc_text)
            except ValueError as exc:
                geom_error = str(exc)
        else:
            geom_error = "no .arc file"
        if geom is not None:
            xyz_lines = [str(len(geom)), f"{job['smiles']} | {job['state']} | PM7 COSMO water", *geom]
            (job_dir / f"{stem}.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="ascii")

        problems = []
        if proc.returncode != 0:
            problems.append(f"exit_code={proc.returncode}")
        if geom_error:
            problems.append(geom_error)
        if not parsed["ended_normally"]:
            problems.append("job did not end normally")
        if parsed["heat_of_formation_kcal_mol"] is None:
            problems.append("no final heat of formation")
        if not parsed["scf_converged"]:
            problems.append("SCF not converged")
        if not parsed["geometry_optimized"]:
            problems.append("geometry not optimized")

        result = {
            **job,
            "status": "ok" if not problems else "failed",
            "elapsed_s": round(time.monotonic() - t0, 2),
            "error": "; ".join(problems),
            "dipole_debye": parse_arc_dipole(arc_text),
            **parsed,
            "mop_file": str((job_dir / f"{stem}.mop").relative_to(REPO_ROOT)).replace("\\", "/"),
            "out_file": str((job_dir / f"{stem}.out").relative_to(REPO_ROOT)).replace("\\", "/"),
            "xyz_file": (str((job_dir / f"{stem}.xyz").relative_to(REPO_ROOT)).replace("\\", "/")
                         if geom is not None else ""),
        }
        return result


def collect_jobs(args, states: list[tuple[str, int]]) -> list[dict]:
    mopac = args.mopac or shutil.which("mopac") or shutil.which("mopac.exe")
    if not mopac:
        raise RuntimeError("MOPAC executable not found; pass --mopac /path/to/mopac.exe")

    ensembles: list[tuple[str, int, Path]] = []
    if args.summary and args.summary.exists():
        with args.summary.open(newline="", encoding="utf-8") as fh:
            for i, row in enumerate(csv.DictReader(fh), start=1):
                if row.get("status") != "ok":
                    continue
                ensemble_dir = Path(row["ensemble_dir"])
                if not ensemble_dir.is_dir():
                    raise FileNotFoundError(f"Ensemble directory missing: {ensemble_dir}")
                ensembles.append((row["smiles"], i, ensemble_dir))
    else:
        for i, mol_dir in enumerate(sorted(p for p in args.ensemble_root.iterdir() if p.is_dir()), 1):
            ensembles.append((mol_dir.name, i, mol_dir / "ENSEMBLE"))

    jobs = []
    for smiles, mol_index, ensemble_dir in ensembles:
        for xyz_path in sorted(ensemble_dir.glob("*.xyz")):
            coords, _ = read_conformer_xyz(xyz_path)
            for state, charge in states:
                jobs.append({
                    "molecule_index": mol_index,
                    "smiles": smiles,
                    "conformer": xyz_path.stem,
                    "state": state,
                    "charge": charge,
                    "coords": coords,
                    "out_dir": args.out_dir,
                    "mopac": mopac,
                    "method": args.method,
                    "epsilon": args.epsilon,
                    "extra_keywords": args.extra_keywords,
                    "timeout": args.timeout,
                })
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble-root", type=Path, default=DEFAULT_ENSEMBLE_ROOT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mopac", default=None, help="Path to mopac.exe (default: on PATH)")
    parser.add_argument("--method", default="PM7", help="Semiempirical Hamiltonian (default: PM7)")
    parser.add_argument("--epsilon", type=float, default=78.4,
                        help="COSMO dielectric constant (default: 78.4 = water)")
    parser.add_argument("--extra-keywords", default="", help="Additional MOPAC keywords")
    parser.add_argument("--states", default=DEFAULT_STATES,
                        help="Comma-separated name:charge pairs (default: neutral:0,cation:1,anion:-1)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300, help="Per-job timeout in seconds")
    args = parser.parse_args()

    states = parse_states(args.states)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = collect_jobs(args, states)
    print(f"Running {len(jobs)} MOPAC jobs ({args.method}, EPS={args.epsilon:g}, "
          f"states={[s for s, _ in states]}, workers={args.workers})", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one_job, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            res = future.result()
            results.append(res)
            job = futures[future]
            hof = res.get("heat_of_formation_kcal_mol")
            print(f"[{done}/{len(jobs)}] {job['molecule_index']:02d} {job['conformer']} "
                  f"{job['state']}: {res['status']} "
                  f"dHf={hof:.2f} kcal/mol" if hof is not None else
                  f"[{done}/{len(jobs)}] {job['molecule_index']:02d} {job['conformer']} "
                  f"{job['state']}: {res['status']} {res.get('error', '')}", flush=True)

    # Stable ordering for the summary CSV.
    state_order = {s: i for i, (s, _) in enumerate(states)}
    results.sort(key=lambda r: (r["molecule_index"], r["smiles"], r["conformer"],
                                state_order[r["state"]]))

    columns = [
        "molecule_index", "smiles", "conformer", "state", "charge", "status",
        "heat_of_formation_kcal_mol", "heat_of_formation_kj_mol",
        "dielectric_energy_ev", "cosmo_area_a2", "cosmo_volume_a3",
        "gradient_norm", "dipole_debye", "homo_ev", "lumo_ev",
        "alpha_somo_ev", "alpha_lumo_ev", "beta_somo_ev", "beta_lumo_ev",
        "ionization_potential_ev", "molecular_weight", "formula",
        "charge_on_system", "scf_converged", "geometry_optimized", "ended_normally",
        "warnings", "error", "elapsed_s", "mop_file", "out_file", "xyz_file",
    ]
    summary_path = args.out_dir / "mopac_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in columns})

    n_ok = sum(1 for r in results if r["status"] == "ok")
    print(f"Done: {n_ok}/{len(results)} jobs succeeded. Summary: {summary_path}", flush=True)
    for r in results:
        if r["status"] != "ok":
            print(f"  FAILED {r['smiles']} / {r['conformer']} / {r['state']}: {r.get('error')}",
                  file=sys.stderr)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
