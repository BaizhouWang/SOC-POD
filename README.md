# SOC-POD

Python implementation of **spinor-based projection-operator diabatization (SOC-POD)** for calculating donor–acceptor electronic couplings from OpenMX Hamiltonian and overlap matrices, with or without spin–orbit coupling (SOC). 

## 1. Files and requirements

- `SOC_ecoupling.py` — electronic-coupling calculations.
- `electronic_coupling/` — 0 K BAPbI and PEAPbI OpenMX inputs and reference results (SOC/non-SOC).
- `electronic_coupling_300K/` — finite-temperature input preparation and example data.
- `MI/calculate_mi.py` — MI calculation from precomputed structural descriptors and SOC-response data.

Required: **OpenMX** (examples use OpenMX 3.9), **Python 3**, `numpy`, `scipy`, and a modified `TB2J_OpenMX` interface providing `OpenmxWrapper.HSE_k()`that returns Hamiltonian and overlap matrices. The MI script additionally requires `scikit-learn`.

```bash
python -m pip install numpy scipy scikit-learn
```



## 2. Run an electronic-coupling calculation

**Step 1 — Run OpenMX SCF.** Start from a supplied `.dat` input, update `DATA.PATH`, and enable Hamiltonian export:

```text
System.Name              bapbi
HS.fileout               on
scf.SpinPolarization     NC
scf.SpinOrbit.Coupling   On
```

Use the matching non-SOC input/settings for scalar calculations. Run OpenMX using your local executable (and MPI launcher, if needed):

```bash
openmx bapbi-soc-scf.dat > openmx.log
```

Check SCF convergence and the resulting `bapbi.scfout` (the prefix comes from `System.Name`).

**Step 2 — Organize the files.** The script expects an OpenMX output in a numbered directory for each configuration:

```text
work/
├── SOC_ecoupling.py
├── 1/bapbi.scfout
├── 2/bapbi.scfout
└── ...
```

For a single 0 K geometry, `1/bapbi.scfout` is sufficient. For AIMD configurations, perform one OpenMX SCF calculation per selected snapshot, then collect the `.scfout` files into correspondingly numbered directories.

**Step 3 — Edit the configuration variables** near the beginning of `SOC_ecoupling.py`:

| Parameter                         | Meaning and how to set it                                                                                                                |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `RUN_ROOT`                        | Root containing numbered snapshot folders; `"./"` for the current working directory.                                                     |
| `PREFIX`                          | OpenMX `System.Name`, e.g. `"bapbi"` for `bapbi.scfout`.                                                                                 |
| `START_I`, `END_I`                | Inclusive first/last snapshot numbers; use `1, 1` for a single geometry.                                                                 |
| `KP`                              | k point for Hamiltonian reconstruction; `np.array([0., 0., 0.])` for Γ (used here).                                                      |
| `IS_SOC`                          | `True` for SOC/noncollinear inputs; `False` for the corresponding scalar calculation.                                                    |
| `APPLY_LOWDIN`                    | Set `True` to orthogonalize the nonorthogonal AO basis (recommended).                                                                    |
| `ENFORCE_KRAMERS`                 | Enable within-doublet gauge selection for SOC calculations at Γ.                                                                         |
| `KRAMERS_E_TOL`                   | Numerical tolerance for warning about Kramers-pair energy splitting; uses the parsed Hamiltonian energy unit.                            |
| `NATOMS`                          | Number of atoms in the OpenMX input.                                                                                                     |
| `ELE_GROUPS`                      | Atom-ID ranges and **number of spatial AOs per atom**; must match the OpenMX basis and atom order.                                       |
| `FRAG_DONOR`                      | **1-based atom IDs** defining the donor fragment; in this script the acceptor is the complement.                                         |
| `HOMO_D`, `HOMO_A`                | **1-based fragment orbital indices** of the donor/acceptor HOMO, obtained after fragment diagonalization (not full-system band indices). |
| `N_OCC`, `N_VIR`                  | Numbers of occupied and unoccupied fragment levels to include in the coupling window.                                                    |
| `OUTPUT_ROOT`                     | Output directory root; `"."` by default.                                                                                                 |
| `WRITE_ENERGIES`                  | Write full-system and fragment energies.                                                                                                 |
| `WRITE_VEFF`, `WRITE_VMAT`        | Write frontier effective couplings and coupling matrix elements.                                                                         |
| `WRITE_VPAIR`, `WRITE_VPAIR_VEFF` | Write individual selected donor–acceptor orbital-pair results.                                                                           |
| `WRITE_VWIN`, `WRITE_VWIN_AVG`    | Write per-snapshot coupling windows and their arithmetic average.                                                                        |

**Important:** Reconfigure `NATOMS`, `ELE_GROUPS`, `FRAG_DONOR`, and the HOMO indices when changing materials or AO basis. The current script has example-specific values and is not automatically transferable to other structures. For SOC, selected orbital levels are treated as Kramers pairs; use a nonmagnetic Γ-point calculation with a consistent fragment partition.

**Step 4 — Run:**

```bash
python SOC_ecoupling.py
```

Run SOC and non-SOC cases **separately**, using their respective `.scfout` files and the appropriate `IS_SOC` setting. Outputs are placed in `coupling/soc/` or `coupling/spinfree/` and, if requested, `energies/soc/` or `energies/spinfree/`.

### Expected outputs

| File                                   | Description                                                              |
| -------------------------------------- | ------------------------------------------------------------------------ |
|                                        |                                                                          |
|                                        |                                                                          |
| `_Veff_<i>.txt`                        | HOCO–HOCO and LUCO–LUCO effective couplings.                             |
| `_Vmat_<i>.txt`                        | Corresponding complex coupling-matrix elements (real/imaginary columns). |
| `_Vpair_<i>.txt`, `_VpairVeff_<i>.txt` | Couplings for selected orbital pairs.                                    |
| `_Vwin_<i>.txt`                        | Effective-coupling matrix for the selected orbital window.               |
| `_Vwin_avg.txt`                        | **Mean coupling magnitude** over snapshots, not mean squared coupling.   |

**Units:** `SOC_ecoupling.py` does **not** convert the Hamiltonian energy units. Its energies and couplings use the units returned by the installed `TB2J_OpenMX` parser. If this is Hartree, convert couplings to meV by multiplying by **27211.386245988**. 

For 300 K examples, `electronic_coupling_300K/BAPbI/SOC/prepare.py` generates frame-specific OpenMX inputs from `XDATCAR` and an OpenMX template; edit its frame range, template filename, and prefix before use. The OpenMX SCF jobs must still be run separately.

## 3. Mutual-information analysis

The script `MI/calculate_mi.py` calculates the mutual information (MI) between structural descriptors and the **HOCO/LUCO SOC-response time series**. Input descriptors and the response index must be prepared beforehand.

Default directory layout:

```text
MI/
├── calculate_mi.py
├── S.dat                         # frame, S_HOCO, S_LUCO
├── angle_I-I-I/angle_I-I-I.dat   # frame, descriptor_1, descriptor_2, ...
├── velocity_Pb/velocity_Pb.dat
└── ...
```

Each `.dat` file must have a **frame number in column 1** and numeric data in subsequent columns. Frames in the descriptor files and `S.dat` must match exactly; the script does not interpolate or reorder frames. It searches direct `.dat` files in first-level descriptor subdirectories.

Run from the repository root:

```bash
python MI/calculate_mi.py
```

Optional arguments:

```bash
python MI/calculate_mi.py --root /path/to/MI --s-file S.dat \
    --output mutual_information_results.csv --random-state 0
```

| Option           | Meaning                                                                                |
| ---------------- | -------------------------------------------------------------------------------------- |
| `--root`         | Directory containing `S.dat` and descriptor folders; defaults to the script directory. |
| `--s-file`       | Reference HOCO/LUCO response data; default `S.dat`.                                    |
| `--output`       | Base filename for result CSVs.                                                         |
| `--random-state` | Optional seed for repeatable MI estimation; omitted by default.                        |

The script uses `sklearn.feature_selection.mutual_info_regression` with `n_neighbors=3` and continuous features. **MI is calculated separately for every descriptor column**, and the reported group mean is the arithmetic mean of the individual MI values (not a joint MI). For the `velocity_*` folders, the features represent individual **atomic speeds** (velocity magnitudes), not RMSF. MI values are in **nats**.

Expected outputs:

```text
MI/mutual_information_results_HOCO.csv
MI/mutual_information_results_LUCO.csv
```

Each CSV contains the descriptor folder name, `Mean MI`, and individual `MI_1`, `MI_2`, etc. values corresponding to columns 2, 3, etc. of the input `.dat` file.

## 4. Reference data



For questions or bug reports, please open a [GitHub issue](https://github.com/WeiLiweili/SOC-POD/issues).
