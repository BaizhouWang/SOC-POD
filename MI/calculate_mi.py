#!/usr/bin/env python3
"""
Calculate column-wise mutual information between continuous variables and
HOCO/LUCO, then export each target's results to a CSV file.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_selection import mutual_info_regression


K_NEIGHBORS = 3
DEFAULT_REFERENCE_NAME = "S.dat"
DEFAULT_OUTPUT_NAME = "mutual_information_results.csv"

# True: keep negative MI values when calculating the mean; False: replace them with 0.
KEEP_NEGATIVE_MI_IN_MEAN = False
# True: count negative MI entries in the mean denominator; False: exclude them.
COUNT_NEGATIVE_MI_IN_MEAN_DENOMINATOR = False


@dataclass(frozen=True)
class NumericTable:
    path: Path
    column_names: tuple[str, ...]
    data: np.ndarray


@dataclass(frozen=True)
class FolderMIResult:
    folder_name: str
    data_file: Path
    feature_names: tuple[str, ...]
    hoco_mi: np.ndarray
    luco_mi: np.ndarray


def _read_leading_header_candidates(path: Path) -> list[tuple[str, ...]]:
    candidates: list[tuple[str, ...]] = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith("#"):
                break

            tokens = tuple(stripped[1:].strip().split())
            if tokens:
                candidates.append(tokens)

    return candidates


def _choose_column_names(
    header_candidates: list[tuple[str, ...]],
    n_columns: int,
) -> tuple[str, ...]:
    for tokens in reversed(header_candidates):
        if len(tokens) == n_columns:
            return tokens

    # Preserve variable names when only the leading frame name is omitted.
    for tokens in reversed(header_candidates):
        if len(tokens) == n_columns - 1:
            return ("frame", *tokens)

    return ("frame", *(f"data_column_{i}" for i in range(2, n_columns + 1)))


def read_numeric_table(path: Path) -> NumericTable:
    """
    Read a whitespace-delimited numeric file without deleting, filling,
    interpolating, or reordering samples.
    """
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")

    header_candidates = _read_leading_header_candidates(path)

    try:
        data = np.loadtxt(
            path,
            dtype=np.float64,
            comments="#",
            ndmin=2,
            encoding="utf-8-sig",
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to parse numeric file {path}: {exc}") from exc

    if data.size == 0 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"File contains no usable numeric data: {path}")

    finite_mask = np.isfinite(data)
    if not finite_mask.all():
        bad_row, bad_column = np.argwhere(~finite_mask)[0]
        raise ValueError(
            f"{path} contains NaN or Inf at numeric data row "
            f"{bad_row + 1}, column {bad_column + 1}"
        )

    column_names = _choose_column_names(header_candidates, data.shape[1])
    return NumericTable(path=path, column_names=column_names, data=data)


def calculate_pairwise_continuous_mi(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int | None = None,
) -> np.ndarray:
    """
    Calculate pairwise MI between each column of X and continuous target y.

    The estimator uses k=3, treats every feature as continuous, and returns
    MI[j] = I(X[:, j], y). It does not preprocess or rescale the data.
    """
    X_array = np.asarray(X)
    y_array = np.asarray(y)

    if X_array.ndim != 2:
        raise ValueError(f"X must be a two-dimensional array; got {X_array.shape}")
    if y_array.ndim != 1:
        raise ValueError(f"y must be a one-dimensional array; got {y_array.shape}")

    if not np.issubdtype(X_array.dtype, np.number) or np.iscomplexobj(X_array):
        raise TypeError("X must be a real-valued numeric array")
    if not np.issubdtype(y_array.dtype, np.number) or np.iscomplexobj(y_array):
        raise TypeError("y must be a one-dimensional real-valued numeric array")

    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError(
            "X and y have different sample counts: "
            f"X has {X_array.shape[0]} rows and y has {y_array.shape[0]} values"
        )
    if X_array.shape[1] == 0:
        raise ValueError("X must contain at least one feature column")
    if X_array.shape[0] <= K_NEIGHBORS:
        raise ValueError(
            f"The sample count must exceed k={K_NEIGHBORS}; "
            f"got {X_array.shape[0]}"
        )

    if not np.isfinite(X_array).all():
        raise ValueError("X contains NaN or Inf")
    if not np.isfinite(y_array).all():
        raise ValueError("y contains NaN or Inf")

    mi = mutual_info_regression(
        X_array,
        y_array,
        discrete_features=False,
        n_neighbors=K_NEIGHBORS,
        random_state=random_state,
    )

    mi_array = np.asarray(mi, dtype=np.float64)
    expected_shape = (X_array.shape[1],)
    if mi_array.shape != expected_shape:
        raise RuntimeError(
            "mutual_info_regression returned an unexpected shape: "
            f"expected {expected_shape}, got {mi_array.shape}"
        )
    return mi_array


def discover_data_files(
    root: Path,
) -> tuple[list[tuple[Path, Path]], list[Path], list[str]]:
    """
    Find direct .dat files in first-level subfolders without recursion.

    Prefer a file matching the folder name; otherwise use the sole .dat file.
    Skip folders without one and reject ambiguous folders.
    """
    selected: list[tuple[Path, Path]] = []
    skipped: list[Path] = []
    notices: list[str] = []

    subfolders = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )

    for folder in subfolders:
        dat_files = sorted(
            (
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.casefold() == ".dat"
            ),
            key=lambda path: (path.name.casefold(), path.name),
        )

        if not dat_files:
            skipped.append(folder)
            continue

        same_name_files = [
            path for path in dat_files if path.stem.casefold() == folder.name.casefold()
        ]

        if len(same_name_files) == 1:
            chosen = same_name_files[0]
            if len(dat_files) > 1:
                ignored = ", ".join(
                    path.name for path in dat_files if path != chosen
                )
                notices.append(
                    f"Folder {folder.name} uses matching file {chosen.name}; "
                    f"other direct .dat files were ignored: {ignored}"
                )
        elif len(dat_files) == 1:
            chosen = dat_files[0]
        else:
            names = ", ".join(path.name for path in dat_files)
            raise ValueError(
                f"Folder {folder} contains multiple direct .dat files and no "
                "unique matching file: "
                f"{names}"
            )

        selected.append((folder, chosen))

    if not selected:
        raise ValueError(
            f"No processable .dat files were found in first-level subfolders of {root}"
        )

    return selected, skipped, notices


def require_exact_frame_alignment(
    reference_frames: np.ndarray,
    data_frames: np.ndarray,
    data_file: Path,
    reference_file: Path = Path(DEFAULT_REFERENCE_NAME),
) -> None:
    reference_name = reference_file.name
    if reference_frames.shape != data_frames.shape:
        raise ValueError(
            f"{data_file} and {reference_name} have different sample counts: "
            f"{reference_name} has {reference_frames.size} rows and "
            f"{data_file.name} has {data_frames.size} rows"
        )

    mismatch_indices = np.flatnonzero(reference_frames != data_frames)
    if mismatch_indices.size:
        index = int(mismatch_indices[0])
        raise ValueError(
            f"{data_file} and {reference_name} have different frame values at "
            f"numeric data row {index + 1}: {reference_name} has {reference_frames[index]!r}, "
            f"while {data_file.name} has {data_frames[index]!r}"
        )


def calculate_all_folders(
    root: Path,
    reference_path: Path,
    random_state: int | None,
) -> tuple[list[FolderMIResult], list[Path], list[str]]:
    reference_table = read_numeric_table(reference_path)
    if reference_table.data.shape[1] < 3:
        raise ValueError(
            f"{reference_path} must contain at least three columns: frame in column 1, "
            "HOCO in column 2, and LUCO in column 3"
        )

    reference_frames = reference_table.data[:, 0]
    hoco = reference_table.data[:, 1]
    luco = reference_table.data[:, 2]

    if reference_frames.size <= K_NEIGHBORS:
        raise ValueError(
            f"The sample count must exceed k={K_NEIGHBORS}; "
            f"{reference_path.name} contains {reference_frames.size} samples"
        )

    data_files, skipped, notices = discover_data_files(root)
    results: list[FolderMIResult] = []

    # Finish all validation and calculations before writing the output files.
    for folder, data_file in data_files:
        table = read_numeric_table(data_file)
        if table.data.shape[1] < 2:
            raise ValueError(
                f"{data_file} must contain at least two columns: frame in "
                "column 1 and at least one variable from column 2 onward"
            )

        frames = table.data[:, 0]
        X = table.data[:, 1:]
        require_exact_frame_alignment(reference_frames, frames, data_file, reference_path)

        hoco_mi = calculate_pairwise_continuous_mi(
            X,
            hoco,
            random_state=random_state,
        )
        luco_mi = calculate_pairwise_continuous_mi(
            X,
            luco,
            random_state=random_state,
        )

        results.append(
            FolderMIResult(
                folder_name=folder.name,
                data_file=data_file,
                feature_names=table.column_names[1:],
                hoco_mi=hoco_mi,
                luco_mi=luco_mi,
            )
        )

    return results, skipped, notices


def _write_csv_rows(
    writer,
    results: list[FolderMIResult],
    target_name: str,
    max_features: int,
) -> None:
    headers = ["Folder", "Mean MI"] + [
        f"MI_{i} (source column {i + 1})"
        for i in range(1, max_features + 1)
    ]
    writer.writerow(headers)

    for result in results:
        mi_values = result.hoco_mi if target_name == "HOCO" else result.luco_mi

        # The report mean is arithmetic; it is not total, joint, or normalized MI.
        negative_mask = mi_values < 0
        mean_values = (
            mi_values
            if KEEP_NEGATIVE_MI_IN_MEAN
            else np.where(negative_mask, 0.0, mi_values)
        )
        denominator = (
            len(mi_values)
            if COUNT_NEGATIVE_MI_IN_MEAN_DENOMINATOR
            else int(np.count_nonzero(~negative_mask))
        )
        mean_mi = (
            float(np.sum(mean_values) / denominator)
            if denominator > 0
            else 0.0
        )
        row_values = [
            result.folder_name,
            mean_mi,
            *(float(value) for value in mi_values),
        ]
        row_values.extend([None] * (max_features - len(mi_values)))
        writer.writerow(row_values)


def write_csv_files(
    results: list[FolderMIResult], output_path: Path
) -> tuple[Path, Path]:
    if not results:
        raise ValueError("No MI results are available to write to CSV")
    if output_path.suffix.casefold() != ".csv":
        raise ValueError("The output filename must use the .csv extension")

    max_features = max(len(result.feature_names) for result in results)
    hoco_path = output_path.with_name(f"{output_path.stem}_HOCO{output_path.suffix}")
    luco_path = output_path.with_name(f"{output_path.stem}_LUCO{output_path.suffix}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_path = Path(temp_dir)
        for target_name, path in (("HOCO", hoco_path), ("LUCO", luco_path)):
            if path.is_dir():
                raise IsADirectoryError(f"Output path is a directory: {path}")
            with (temp_path / path.name).open("w", encoding="utf-8", newline="") as handle:
                _write_csv_rows(csv.writer(handle), results, target_name, max_features)

        for path in (hoco_path, luco_path):
            (temp_path / path.name).replace(path)

    return hoco_path, luco_path


def _resolve_from_root(path: Path, root: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = root / expanded
    return expanded.resolve()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate column-wise MI between continuous variables in .dat "
            f"files under first-level subfolders and HOCO/LUCO in {DEFAULT_REFERENCE_NAME}, "
            "then export each target's results to a CSV file."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            f"Root directory containing {DEFAULT_REFERENCE_NAME} and the data "
            "subfolders (default: script directory)"
        ),
    )
    parser.add_argument(
        "--s-file",
        "--ln-file",
        metavar="PATH",
        type=Path,
        default=Path(DEFAULT_REFERENCE_NAME),
        help=(
            "Path to the HOCO/LUCO data file, resolved from --root when relative "
            f"(default: {DEFAULT_REFERENCE_NAME})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_NAME),
        help=(
            "Base .csv path for the _HOCO and _LUCO files, resolved from --root "
            "when relative "
            f"(default: {DEFAULT_OUTPUT_NAME})"
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help=(
            "Optional integer random seed (default: None); it may be set for "
            "repeatability but is not a parameter reported in the paper"
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    root = (
        args.root.expanduser().resolve()
        if args.root is not None
        else Path(__file__).resolve().parent
    )
    if not root.is_dir():
        print(f"Error: root path does not exist or is not a directory: {root}", file=sys.stderr)
        return 1

    reference_path = _resolve_from_root(args.s_file, root)
    output_path = _resolve_from_root(args.output, root)

    try:
        results, skipped, notices = calculate_all_folders(
            root=root,
            reference_path=reference_path,
            random_state=args.random_state,
        )
        hoco_output_path, luco_output_path = write_csv_files(results, output_path)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for result in results:
        print(
            f"Processed: {result.folder_name} / {result.data_file.name} / "
            f"{len(result.feature_names)} feature columns"
        )
    for notice in notices:
        print(f"Notice: {notice}")
    if skipped:
        print(
            "Skipped first-level subfolders without a direct .dat file: "
            + ", ".join(folder.name for folder in skipped)
        )

    seed_text = "None (not specified in the paper)" if args.random_state is None else str(args.random_state)
    print(f"random_state: {seed_text}")
    print(f"HOCO CSV written to: {hoco_output_path}")
    print(f"LUCO CSV written to: {luco_output_path}")
    print(
        "MI_1, MI_2, and so on in both CSV files correspond to columns 2, "
        "3, and so on in each source .dat file."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
