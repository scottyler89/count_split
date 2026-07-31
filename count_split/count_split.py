"""Fast, reproducible random allocation of observed molecules into count folds.

Each observed molecule receives one independent uniform variate and is assigned
to exactly one fold using the requested cumulative proportions.  Allocation is
simultaneous: requested proportions are never reinterpreted as sequential
fractions of a remainder.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import h5py
import numpy as np
from numba import njit, prange
from scipy import sparse

_MAX_INT64 = np.iinfo(np.int64).max
_MAX_SEED = np.iinfo(np.uint32).max


class CountSplitError(ValueError):
    """Raised when counts or allocation probabilities violate the API contract."""


def cp(file1: str, file2: str | None = None) -> None:
    """Copy one file, retaining the legacy ``cp('source target')`` form."""

    if file2 is None:
        parts = file1.split()
        if len(parts) != 2:
            raise CountSplitError("cp requires source and destination paths")
        file1, file2 = parts
    shutil.copyfile(file1, file2)


def get_bins(total_vars: int, bin_size: int = 5000) -> list[int]:
    """Return inclusive chunk boundaries ending at ``total_vars``."""

    if total_vars < 0:
        raise CountSplitError("total_vars must be nonnegative")
    if bin_size <= 0:
        raise CountSplitError("bin_size must be positive")
    return [*range(0, total_vars, bin_size), total_vars]


def _validate_proportions(percent_vect: Sequence[float]) -> np.ndarray:
    proportions = np.asarray(percent_vect, dtype=np.float64)
    if proportions.ndim != 1 or len(proportions) < 2:
        raise CountSplitError("percent_vect must contain at least two proportions")
    if not np.isfinite(proportions).all() or (proportions < 0).any():
        raise CountSplitError("proportions must be finite and nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(proportions.sum())
    if not np.isfinite(total) or total <= 0:
        raise CountSplitError("proportions must have a positive sum")
    proportions = proportions / total
    return proportions


def _validate_seed(seed: int | None) -> int:
    """Return the internal seed sentinel after validating public input."""

    if seed is None:
        return -1
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise CountSplitError("seed must be an integer or None")
    seed_value = int(seed)
    if seed_value < 0 or seed_value > _MAX_SEED:
        raise CountSplitError(f"seed must be between 0 and {_MAX_SEED}")
    return seed_value


def _validate_total_molecules(values: np.ndarray) -> None:
    """Reject totals that cannot be represented by the compiled allocator."""

    if values.size and float(np.sum(values, dtype=np.float64)) > _MAX_INT64:
        raise CountSplitError("total molecule count exceeds signed 64-bit capacity")


def _preferred_output_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """Preserve integer storage widths; integral floats return integer folds."""

    if np.issubdtype(dtype, np.integer) and not np.issubdtype(dtype, np.bool_):
        return dtype
    return np.dtype(np.int64)


def _validate_dense_counts(in_mat: Any) -> tuple[np.ndarray, np.dtype[Any]]:
    counts = np.asarray(in_mat)
    if counts.ndim != 2:
        raise CountSplitError("in_mat must be a two-dimensional count matrix")
    if (
        not np.issubdtype(counts.dtype, np.number)
        or np.issubdtype(counts.dtype, np.bool_)
        or np.issubdtype(counts.dtype, np.complexfloating)
    ):
        raise CountSplitError("counts must be real numeric values, excluding booleans")
    if not np.isfinite(counts).all():
        raise CountSplitError("counts must be finite")
    if (counts < 0).any():
        raise CountSplitError("counts must be nonnegative")
    if not np.equal(counts, np.floor(counts)).all():
        raise CountSplitError("counts must be integral; floating values are not truncated")
    if counts.size and np.max(counts) > _MAX_INT64:
        raise CountSplitError("count value exceeds signed 64-bit capacity")
    output_dtype = _preferred_output_dtype(counts.dtype)
    converted = np.ascontiguousarray(counts, dtype=np.int64)
    _validate_total_molecules(converted)
    return converted, output_dtype


def _validate_sparse_counts(
    in_mat: sparse.spmatrix,
) -> tuple[sparse.csc_matrix, np.dtype[Any]]:
    """Validate and efficiently canonicalize sparse counts in 64-bit scratch space."""

    values = np.asarray(in_mat.data)
    if (
        not np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.bool_)
        or np.issubdtype(values.dtype, np.complexfloating)
    ):
        raise CountSplitError("counts must be real numeric values, excluding booleans")
    if not np.isfinite(values).all():
        raise CountSplitError("counts must be finite")
    if (values < 0).any():
        raise CountSplitError("counts must be nonnegative")
    if not np.equal(values, np.floor(values)).all():
        raise CountSplitError("counts must be integral; floating values are not truncated")
    if values.size and np.max(values) > _MAX_INT64:
        raise CountSplitError("count value exceeds signed 64-bit capacity")
    _validate_total_molecules(values)

    output_dtype = _preferred_output_dtype(values.dtype)
    input_is_integer = np.issubdtype(values.dtype, np.integer)
    input_is_canonical = bool(getattr(in_mat, "has_canonical_format", False))
    if input_is_integer and input_is_canonical:
        # Fast path: the allocation kernel accepts every integer width, so an
        # already-canonical matrix needs only the requested CSC orientation.
        counts = in_mat.tocsc(copy=False)
    else:
        # Use private int64 scratch storage so duplicate summation cannot
        # overflow a narrow dtype and never mutates the caller's matrix.
        counts = in_mat.astype(np.int64, copy=True).tocsc(copy=False)
        if not counts.has_canonical_format:
            counts.sum_duplicates()

    if (
        not input_is_canonical
        and np.issubdtype(output_dtype, np.integer)
        and counts.data.size
        and np.max(counts.data) > np.iinfo(output_dtype).max
    ):
        raise CountSplitError(
            "canonicalized duplicate count exceeds the input dtype capacity"
        )
    return counts, output_dtype


@njit(cache=True)
def seed_rng(seed: int) -> None:
    """Seed Numba's NumPy RNG for compatibility with existing callers."""

    np.random.seed(seed)


@njit(cache=True)
def get_full_vect(in_vect: np.ndarray) -> np.ndarray:
    """Expand count entries into their entry indexes (legacy helper)."""

    total = 0
    for value in in_vect:
        if not np.isfinite(value) or value < 0 or value != int(value):
            raise ValueError("counts must be finite, nonnegative integers")
        total += int(value)
        if total < 0:
            raise OverflowError("total molecule count exceeds signed 64-bit capacity")
    out_vect = np.empty(total, dtype=np.int64)
    start = 0
    for index in range(len(in_vect)):
        end = start + int(in_vect[index])
        out_vect[start:end] = index
        start = end
    return out_vect


@njit(cache=True)
def re_collate_vect(in_vect: np.ndarray, full_length: int) -> np.ndarray:
    """Count expanded entry indexes (legacy helper)."""

    if full_length < 0:
        raise ValueError("full_length must be nonnegative")
    out_vect = np.zeros(full_length, dtype=np.int64)
    for index in range(len(in_vect)):
        target = int(in_vect[index])
        if target < 0 or target >= full_length:
            raise ValueError("entry index is outside full_length")
        out_vect[target] += 1
    return out_vect


@njit(parallel=True)
def _recollate_allocations(
    fold_ids: np.ndarray,
    offsets: np.ndarray,
    n_folds: int,
) -> np.ndarray:
    """Re-collate molecule-level fold IDs into count-entry fold counts."""

    n_entries = len(offsets) - 1
    outputs = np.zeros((n_folds, n_entries), dtype=np.int64)
    for entry in prange(n_entries):
        for molecule in range(offsets[entry], offsets[entry + 1]):
            outputs[fold_ids[molecule], entry] += 1
    return outputs


@njit
def _allocate_uniform_counts(
    count_vect: np.ndarray,
    proportions: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Allocate one uniform variate per observed molecule and re-collate."""

    if seed >= 0:
        np.random.seed(seed)

    offsets = np.empty(len(count_vect) + 1, dtype=np.int64)
    offsets[0] = 0
    for index in range(len(count_vect)):
        offsets[index + 1] = offsets[index] + count_vect[index]

    molecule_count = offsets[-1]
    uniforms = np.random.random(molecule_count)
    cumulative = np.cumsum(proportions)
    cumulative[-1] = 1.0
    fold_ids = np.searchsorted(cumulative, uniforms, side="right")
    return _recollate_allocations(fold_ids, offsets, len(proportions))


@njit(cache=True)
def get_split_counts(in_vect: np.ndarray, percent_1: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a count vector into two folds without deterministic rounding."""

    if not np.isfinite(percent_1) or percent_1 < 0.0 or percent_1 > 1.0:
        raise ValueError("percent_1 must be between zero and one")
    for value in in_vect:
        if not np.isfinite(value) or value < 0 or value != int(value):
            raise ValueError("counts must be finite, nonnegative integers")
    proportions = np.array((percent_1, 1.0 - percent_1), dtype=np.float64)
    result = _allocate_uniform_counts(in_vect.astype(np.int64), proportions, -1)
    return result[0], result[1]


@njit(cache=True)
def split_mat_counts_jit(
    in_mat: np.ndarray,
    percent_1: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled two-fold dense allocator retained for API compatibility."""

    if not np.isfinite(percent_1) or percent_1 < 0.0 or percent_1 > 1.0:
        raise ValueError("percent_1 must be between zero and one")
    proportions = np.array((percent_1, 1.0 - percent_1), dtype=np.float64)
    n_rows, n_columns = in_mat.shape
    flattened = in_mat.T.ravel()
    for value in flattened:
        if not np.isfinite(value) or value < 0 or value != int(value):
            raise ValueError("counts must be finite, nonnegative integers")
    allocated = _allocate_uniform_counts(flattened.astype(np.int64), proportions, -1)
    return (
        allocated[0].reshape((n_columns, n_rows)).T,
        allocated[1].reshape((n_columns, n_rows)).T,
    )


def _allocate_dense(
    counts: np.ndarray,
    proportions: np.ndarray,
    *,
    output_dtype: np.dtype[Any],
    seed: int | None,
) -> tuple[np.ndarray, ...]:
    n_rows, n_columns = counts.shape
    internal_seed = _validate_seed(seed)
    allocated = _allocate_uniform_counts(
        np.ascontiguousarray(counts.T).ravel(),
        proportions,
        internal_seed,
    )
    outputs = tuple(
        allocated[index]
        .reshape((n_columns, n_rows))
        .T.astype(output_dtype, copy=False)
        for index in range(len(proportions))
    )
    reconstructed = outputs[0].copy()
    for output in outputs[1:]:
        reconstructed += output
    if not np.array_equal(reconstructed, counts):
        raise RuntimeError("internal count-conservation failure")
    return outputs


def _allocate_sparse(
    counts: sparse.csc_matrix,
    proportions: np.ndarray,
    *,
    output_dtype: np.dtype[Any],
    seed: int | None,
) -> tuple[sparse.csc_matrix, ...]:
    allocated = _allocate_uniform_counts(counts.data, proportions, _validate_seed(seed))
    outputs = []
    for fold in range(len(proportions)):
        output = sparse.csc_matrix(
            (
                allocated[fold].astype(output_dtype, copy=False),
                counts.indices.copy(),
                counts.indptr.copy(),
            ),
            shape=counts.shape,
            dtype=output_dtype,
        )
        output.eliminate_zeros()
        outputs.append(output)
    total = sum(outputs[1:], outputs[0]).tocsc()
    if (total != counts).nnz:
        raise RuntimeError("internal sparse count-conservation failure")
    return tuple(outputs)


def split_mat_counts(
    in_mat: Any,
    percent_1: float = 0.5,
    bin_size: int = 5000,
    return_sparse: bool = False,
    seed: int | None = None,
) -> tuple[Any, Any]:
    """Allocate a dense two-dimensional matrix into two molecule folds."""

    del bin_size  # retained for backward compatibility; allocation is matrix-wide
    proportions = _validate_proportions((percent_1, 1.0 - percent_1))
    counts, output_dtype = _validate_dense_counts(in_mat)
    outputs = _allocate_dense(
        counts, proportions, output_dtype=output_dtype, seed=seed
    )
    if return_sparse:
        return sparse.csc_matrix(outputs[0]), sparse.csc_matrix(outputs[1])
    return outputs[0], outputs[1]


def split_sparse(
    in_mat: sparse.spmatrix,
    percent_1: float = 0.5,
    bin_size: int = 5000,
    seed: int | None = None,
) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Allocate a sparse matrix without densifying it."""

    del bin_size  # retained for backward compatibility; allocation uses sparse data
    proportions = _validate_proportions((percent_1, 1.0 - percent_1))
    counts, output_dtype = _validate_sparse_counts(in_mat)
    outputs = _allocate_sparse(
        counts, proportions, output_dtype=output_dtype, seed=seed
    )
    return outputs[0], outputs[1]


def multi_split(
    in_mat: Any,
    percent_vect: Sequence[float] = (0.45, 0.25, 0.30),
    bin_size: int = 5000,
    seed: int | None = None,
) -> list[Any]:
    """Simultaneously allocate observed molecules into two or more folds.

    ``percent_vect`` describes final fold probabilities directly. Values are
    normalized to sum to one. The same seed and canonically ordered matrix
    produce identical outputs.
    """

    del bin_size  # retained for API compatibility
    proportions = _validate_proportions(percent_vect)
    if sparse.issparse(in_mat):
        counts, output_dtype = _validate_sparse_counts(in_mat)
        return list(
            _allocate_sparse(
                counts, proportions, output_dtype=output_dtype, seed=seed
            )
        )
    counts, output_dtype = _validate_dense_counts(in_mat)
    return list(
        _allocate_dense(counts, proportions, output_dtype=output_dtype, seed=seed)
    )


def split_mat_counts_h5(
    in_mat_file: str,
    out_mat_file_1: str,
    out_mat_file_2: str,
    percent_1: float = 0.5,
    bin_size: int = 5000,
    key: str = "infile",
    seed: int | None = None,
) -> None:
    """Split one dense HDF5 dataset into two copied output containers."""

    _validate_proportions((percent_1, 1.0 - percent_1))
    internal_seed = _validate_seed(seed)
    with h5py.File(in_mat_file, "r") as input_file:
        if key not in input_file:
            raise CountSplitError(f"HDF5 key not found: {key}")
        input_dataset = input_file[key]
        if input_dataset.ndim != 2:
            raise CountSplitError("HDF5 count dataset must be two-dimensional")
        bins = get_bins(input_dataset.shape[1], bin_size)

    cp(in_mat_file, out_mat_file_1)
    cp(in_mat_file, out_mat_file_2)
    if internal_seed >= 0:
        seed_rng(internal_seed)
    with (
        h5py.File(in_mat_file, "r") as input_file,
        h5py.File(out_mat_file_1, "r+") as output_file_1,
        h5py.File(out_mat_file_2, "r+") as output_file_2,
    ):
        input_dataset = input_file[key]
        output_1 = output_file_1[key]
        output_2 = output_file_2[key]
        for start, end in pairwise(bins):
            first, second = split_mat_counts(input_dataset[:, start:end], percent_1=percent_1)
            output_1[:, start:end] = first
            output_2[:, start:end] = second
