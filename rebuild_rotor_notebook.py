"""Build an output-free RFEMNN analysis notebook."""

import argparse
from pathlib import Path

import nbformat as nbf


PAPER_TITLE = (
    "Rotor dynamics informed deep learning for detection, identification, "
    "and localization of shaft crack and unbalance defects"
)
PAPER_DOI = "10.1016/j.aei.2023.102128"


def _python_literal(path: Path) -> str:
    return repr(path.as_posix())


def build_notebook(
    data_dir: Path,
    output_dir: Path,
    groups: tuple[int, ...],
    epochs: int,
    trusted_pickle: bool,
) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.10"}
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            f"# RFEMNN rotor diagnostics\n\n"
            f"Code companion for **{PAPER_TITLE}**.\n\n"
            f"DOI: https://doi.org/{PAPER_DOI}\n\n"
            "The repository does not contain datasets, trained weights, or generated results."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n"
            "import pandas as pd\n\n"
            "candidate_roots = (Path.cwd(), Path.cwd().parent)\n"
            "REPOSITORY_ROOT = next(\n"
            "    (root for root in candidate_roots if (root / 'rfemnn_reproduction.py').is_file()),\n"
            "    None,\n"
            ")\n"
            "if REPOSITORY_ROOT is None:\n"
            "    raise FileNotFoundError('Run this notebook from the repository root or its notebooks directory.')\n"
            "sys.path.insert(0, str(REPOSITORY_ROOT))\n\n"
            "from rfemnn_reproduction import (\n"
            "    build_real_matrix_dataset,\n"
            "    build_fault_regime_summary,\n"
            "    generate_structured_rfemnn_artifacts,\n"
            "    train_structured_rfemnn,\n"
            ")\n\n"
            f"DATA_DIR = REPOSITORY_ROOT / Path({_python_literal(data_dir)})\n"
            f"OUTPUT_DIR = REPOSITORY_ROOT / Path({_python_literal(output_dir)})\n"
            f"GROUPS = {groups!r}\n"
            f"EPOCHS = {epochs}\n"
            f"TRUSTED_PICKLE = {trusted_pickle!r}\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Input check\n\n"
            "The rotor-structure arrays can contain Python objects. Enable trusted pickle loading "
            "only for data whose source and contents you have verified."
        ),
        nbf.v4.new_code_cell(
            "patterns = (\n"
            "    'simulate_accelearation_crack{group}.npy',\n"
            "    'faulty_structure{group}.npy',\n"
            "    'crack_depth{group}.npy',\n"
            "    'crack_position{group}.npy',\n"
            "    'unbalance_mass{group}.npy',\n"
            "    'unbalance_position{group}.npy',\n"
            "    'rotating_speed{group}.npy',\n"
            "    'radiusscope{group}.npy',\n"
            ")\n"
            "required = [DATA_DIR / pattern.format(group=group) for group in GROUPS for pattern in patterns]\n"
            "missing = [path for path in required if not path.is_file()]\n"
            "pd.DataFrame({'required_file': [str(path) for path in required], "
            "'present': [path.is_file() for path in required]})\n"
        ),
        nbf.v4.new_code_cell(
            "if missing:\n"
            "    raise FileNotFoundError(f'Missing {len(missing)} required arrays under {DATA_DIR}')\n"
            "if not TRUSTED_PICKLE:\n"
            "    raise PermissionError('Set TRUSTED_PICKLE=True only after verifying the object arrays.')\n\n"
            "dataset = build_real_matrix_dataset(\n"
            "    DATA_DIR,\n"
            "    groups=GROUPS,\n"
            "    trusted_pickle=TRUSTED_PICKLE,\n"
            ")\n"
            "build_fault_regime_summary(dataset)\n"
        ),
        nbf.v4.new_markdown_cell("## Train the structured RFEMNN"),
        nbf.v4.new_code_cell(
            "result = train_structured_rfemnn(dataset, seed=42, epochs=EPOCHS)\n"
            "result.metrics\n"
        ),
        nbf.v4.new_markdown_cell("## Export metrics and diagnostic figures"),
        nbf.v4.new_code_cell(
            "artifacts = generate_structured_rfemnn_artifacts(OUTPUT_DIR, dataset, result)\n"
            "pd.DataFrame({\n"
            "    'artifact': list(artifacts.keys()),\n"
            "    'path': [str(path) for path in artifacts.values()],\n"
            "})\n"
        ),
    ]
    return notebook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("notebooks/rfemnn_demo.ipynb"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 2, 3, 5])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--trusted-pickle",
        action="store_true",
        help="Allow loading verified object arrays required by the rotor structures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    notebook = build_notebook(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        groups=tuple(args.groups),
        epochs=args.epochs,
        trusted_pickle=args.trusted_pickle,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
