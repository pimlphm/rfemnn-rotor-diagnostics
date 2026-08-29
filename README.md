# RFEMNN rotor diagnostics

Conservative code seed associated with the 2023 *Advanced Engineering Informatics* article:

> **Rotor dynamics informed deep learning for detection, identification, and localization of shaft crack and unbalance defects**

DOI: [10.1016/j.aei.2023.102128](https://doi.org/10.1016/j.aei.2023.102128)

This directory contains curated Python source only. It contains no dataset, trained weights, generated results, publisher files, or embedded notebook output.

## Contents

- `rfemnn_reproduction.py`: dataset loaders, feature extraction, baseline models, RFEMNN/PINN model definitions, training functions, metrics, and diagnostic plots.
- `rotor_degradation.py`: stiffness-degradation schedule, ROSS rotor construction, rubbing-response simulation, time-domain features, and FFT utilities.
- `rebuild_rotor_notebook.py`: creates a clean, output-free notebook with explicit data and output paths.

## Setup

Python 3.10 or 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Expected data layout

The loaders use the historical filenames, including the spelling of `accelearation`. For the default groups `(1, 2, 3, 5)`, place these files under `data/`:

```text
data/
├── simulate_accelearation_crack1.npy
├── faulty_structure1.npy
├── crack_depth1.npy
├── crack_position1.npy
├── unbalance_mass1.npy
├── unbalance_position1.npy
├── rotating_speed1.npy
├── radiusscope1.npy
├── ... the same eight names for group 2
├── ... the same eight names for group 3
└── ... the same eight names for group 5
```

Each group must contain aligned arrays:

- `simulate_accelearation_crack{group}.npy`: vibration signals, one row per parent sample.
- `faulty_structure{group}.npy`: ROSS rotor objects aligned with the signals.
- `crack_depth{group}.npy`, `crack_position{group}.npy`: crack labels.
- `unbalance_mass{group}.npy`, `unbalance_position{group}.npy`: unbalance labels.
- `rotating_speed{group}.npy`, `radiusscope{group}.npy`: operating-condition values.

The rotor arrays can contain serialized Python objects. Loading them requires `trusted_pickle=True`. Use that option only with arrays whose source and contents you have verified; NumPy object loading can execute unsafe payloads.

## Commands

Compile all Python files without loading the research dependencies:

```powershell
python -m py_compile rfemnn_reproduction.py rotor_degradation.py rebuild_rotor_notebook.py
```

Inspect the degradation schedule without writing files:

```powershell
python rotor_degradation.py
```

Run one ROSS rubbing simulation and write the result outside version control:

```powershell
python rotor_degradation.py --simulate --samples 1 --output-dir outputs
```

Create the analysis notebook:

```powershell
python rebuild_rotor_notebook.py `
  --data-dir data `
  --output-dir outputs `
  --output notebooks/rfemnn_demo.ipynb `
  --trusted-pickle
```

Open and execute the notebook from the repository root:

```powershell
jupyter lab notebooks/rfemnn_demo.ipynb
```

## Limitations

- The article dataset, trained parameters, and reference result files are absent, so the published numerical results cannot be independently checked from this seed alone.
- The ROSS simulator depends on six-degree-of-freedom APIs used by the historical script. ROSS releases with different element or rubbing-solver interfaces can require compatibility adjustments.
- The stiffness curve is a seeded synthetic schedule taken from the historical script; it is not a calibrated physical degradation law.
- The raw notebook export contained incomplete Keras/TCN fragments with undefined state and incompatible tensor shapes. Those fragments are excluded; the RFEMNN, matrix-embedded PINN, and structured RFEMNN implementations are retained in `rfemnn_reproduction.py`.
- The dataset builders derive class labels from median crack-depth and unbalance-mass thresholds. These proxy labels are not substitutes for original experimental class annotations.
- Training defaults are small enough for a code-level smoke run and do not establish the article's reported performance.

No license file has been added to this code seed.
