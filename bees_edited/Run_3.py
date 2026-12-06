import argparse
import os
import time

import Cycle
from Molecule import HiveMolecule


def main():
    parser = argparse.ArgumentParser(
        description="Optimize a molecule using Hive.", 
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "input",
        type=str,
        choices=['molfile', 'smiles'],
        help="Type of molecule input (.mol or smiles)",
    )
    parser.add_argument(
        "molecule",
        type=str,
        help="Molecule to be optimized (SMILES or .mol file path)",
    )
    parser.add_argument(
        "--n_confs",
        type=int,
        default=6,
        help="required number of conformations in enseble ",
    )      
    parser.add_argument(
        "--global_iterations",
        type=int,
        default=20,
        help="Number of ABC iterations of global conformation search",
    )
    parser.add_argument(
        "--local_iterations",
        type=int,
        default=20,
        help="Number of ABC iterations of local conformation search",
    )
    parser.add_argument(
        "--global_exists",
        action='store_true',
        help="Provide the local search in respect to user's global conformation",
    )
    
    parser.add_argument(
        "--MP2",
        action='store_true',
        help="flag that enables optimization at the MP2 level of theory",
    )
    parser.add_argument(
    "--basis",
    default='sto-3g',
    help="choose basis available in PySCF package",
    )

    parser.add_argument(
    "--iters",
    default=100,
    help="Number of iterations of final optimization",
    )
    
    parser.add_argument('--time_mark', type=str, default=None)
    parser.add_argument('--output_root', type=str, default=None,
                        help='Root directory for generated conformers')
    parser.add_argument('--max_cycle_time', type=int, default=300,
                        help='Maximum time in seconds spent on one molecule')

    args = parser.parse_args()
    if args.time_mark:
        time_mark = args.time_mark
    else:
        time_mark = time.strftime("%Y_%m_%d_%H_%M_%S")
    print(args)
    
    
    print(f"Molecule to be optimized: {args.molecule}")
    mol = HiveMolecule(args.input, args.molecule)
    
    if args.output_root:
        output_root = os.path.abspath(args.output_root)
    else:
        output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'OUTPUT_BEES')
    FOLDER = os.path.join(output_root, f'FINAL_gaseous_{time_mark}')

    ensemble = Cycle.full_cycle(mol, args.global_iterations, args.local_iterations,
                               args.global_exists, args.n_confs, args.MP2, args.basis,
                               args.iters, FOLDER, max_cycle_time=args.max_cycle_time)
    print(f'RESULT_JSON {{"smiles": "{args.molecule}", "n_conformers": {len(ensemble)}}}')
    return ensemble

if __name__ == "__main__":
    main()
