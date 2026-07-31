import h5py
import numpy as np
import pytest
from numba import get_num_threads, set_num_threads
from scipy import sparse

from count_split.count_split import (
    CountSplitError,
    _validate_sparse_counts,
    cp,
    get_bins,
    get_full_vect,
    get_split_counts,
    multi_split,
    re_collate_vect,
    seed_rng,
    split_mat_counts,
    split_mat_counts_h5,
    split_mat_counts_jit,
    split_sparse,
)


def _sum_outputs(outputs):
    return sum(outputs[1:], outputs[0])


@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_three_way_final_proportions_conservation_and_legacy_return_type(kind):
    counts = np.full((5, 20), 10_000, dtype=np.int64)
    value = counts if kind == "dense" else getattr(sparse, f"{kind}_matrix")(counts)
    outputs = multi_split(value, percent_vect=[0.325, 0.325, 0.35], seed=17)

    assert isinstance(outputs, list)
    assert len(outputs) == 3
    if kind == "dense":
        assert np.array_equal(_sum_outputs(outputs), counts)
    else:
        assert all(sparse.isspmatrix_csc(output) for output in outputs)
        assert all(output.dtype == counts.dtype for output in outputs)
        assert (_sum_outputs(outputs) != sparse.csc_matrix(counts)).nnz == 0
    fractions = np.array([output.sum() for output in outputs]) / counts.sum()
    assert np.allclose(fractions, [0.325, 0.325, 0.35], atol=0.002)
    assert abs(fractions[0] - fractions[1]) < 0.002


def test_four_way_allocation_and_integer_weights():
    counts = np.full((4, 8), 20_000, dtype=np.int64)
    outputs = multi_split(counts, percent_vect=[1, 2, 3, 4], seed=9)
    assert np.array_equal(_sum_outputs(outputs), counts)
    fractions = np.array([output.sum() for output in outputs]) / counts.sum()
    assert np.allclose(fractions, [0.1, 0.2, 0.3, 0.4], atol=0.002)


def test_zero_weight_fold_is_retained_for_backward_compatibility():
    counts = np.arange(12, dtype=np.int64).reshape(3, 4)
    outputs = multi_split(counts, [0, 1], seed=9)
    assert not outputs[0].any()
    assert np.array_equal(outputs[1], counts)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (3, 4)])
@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_empty_and_all_zero_matrices_are_supported(shape, kind):
    counts = np.zeros(shape, dtype=np.int64)
    value = counts if kind == "dense" else getattr(sparse, f"{kind}_matrix")(counts)
    outputs = multi_split(value, [0.2, 0.3, 0.5], seed=5)

    assert [output.shape for output in outputs] == [shape, shape, shape]
    if kind == "dense":
        assert all(not output.any() for output in outputs)
    else:
        assert all(output.nnz == 0 and sparse.isspmatrix_csc(output) for output in outputs)


def test_dense_csr_and_csc_are_identical_for_same_seed_and_order():
    counts = np.array([[0, 2, 7], [4, 0, 1], [3, 9, 0]], dtype=np.int64)
    dense = multi_split(counts, [0.2, 0.3, 0.5], seed=29)
    csr = multi_split(sparse.csr_matrix(counts), [0.2, 0.3, 0.5], seed=29)
    csc = multi_split(sparse.csc_matrix(counts), [0.2, 0.3, 0.5], seed=29)
    for dense_fold, csr_fold, csc_fold in zip(dense, csr, csc, strict=True):
        assert np.array_equal(dense_fold, csr_fold.toarray())
        assert np.array_equal(dense_fold, csc_fold.toarray())


def test_same_seed_repeats_and_different_seed_changes_allocation():
    counts = np.full((20, 10), 50, dtype=np.int64)
    first = multi_split(counts, [0.5, 0.5], seed=31)
    second = multi_split(counts, [0.5, 0.5], seed=31)
    third = multi_split(counts, [0.5, 0.5], seed=32)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(first, third, strict=True))


def test_parallel_recollation_is_thread_count_invariant():
    counts = np.arange(1, 501, dtype=np.int64).reshape(20, 25)
    original_threads = get_num_threads()
    try:
        set_num_threads(1)
        single_thread = multi_split(counts, [0.25, 0.25, 0.5], seed=37)
        set_num_threads(min(2, original_threads))
        multiple_threads = multi_split(counts, [0.25, 0.25, 0.5], seed=37)
    finally:
        set_num_threads(original_threads)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(single_thread, multiple_threads, strict=True)
    )


def test_existing_numba_seed_bridge_remains_supported():
    counts = np.full((10, 5), 20, dtype=np.int64)
    seed_rng(41)
    first = multi_split(counts, [0.5, 0.5])
    seed_rng(41)
    second = multi_split(counts, [0.5, 0.5])
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_two_way_legacy_functions_conserve_and_round_without_parity_bias():
    seed_rng(7)
    observed = []
    for _ in range(5_000):
        first, second = get_split_counts(np.array([2], dtype=np.int64), 0.2)
        assert np.array_equal(first + second, np.array([2]))
        observed.append(first[0])
    assert np.mean(observed) == pytest.approx(0.4, abs=0.03)

    matrix = np.arange(24, dtype=np.int64).reshape(6, 4)
    first, second = split_mat_counts(matrix, percent_1=0.3, seed=11)
    assert np.array_equal(first + second, matrix)


def test_legacy_helpers_and_return_sparse_contracts_remain_available():
    count_vector = np.array([2, 0, 3], dtype=np.int64)
    expanded = get_full_vect(count_vector)
    assert np.array_equal(expanded, np.array([0, 0, 2, 2, 2]))
    assert np.array_equal(re_collate_vect(expanded, 3), count_vector)

    matrix = np.arange(12, dtype=np.int64).reshape(3, 4)
    seed_rng(19)
    jit_first, jit_second = split_mat_counts_jit(matrix, 0.4)
    assert np.array_equal(jit_first + jit_second, matrix)
    first, second = split_mat_counts(matrix, 0.4, return_sparse=True, seed=19)
    assert sparse.isspmatrix_csc(first) and sparse.isspmatrix_csc(second)
    assert ((first + second) != sparse.csc_matrix(matrix)).nnz == 0


def test_sparse_duplicate_entries_and_large_integer_counts_are_preserved():
    duplicated = sparse.csc_matrix(
        (
            np.array([10_000_001, 10_000_003], dtype=np.int64),
            np.array([0, 0]),
            np.array([0, 2]),
        ),
        shape=(1, 1),
    )
    expected = np.array([[20_000_004]], dtype=np.int64)
    dense_outputs = multi_split(expected, [0.3, 0.7], seed=23)
    sparse_outputs = multi_split(duplicated, [0.3, 0.7], seed=23)
    assert all(output.dtype == np.int64 for output in sparse_outputs)
    assert all(
        np.array_equal(dense, observed.toarray())
        for dense, observed in zip(dense_outputs, sparse_outputs, strict=True)
    )


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32],
)
@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_integer_input_dtype_is_preserved(dtype, kind):
    counts = np.array([[0, 2, 7], [4, 0, 1], [3, 9, 0]], dtype=dtype)
    value = counts if kind == "dense" else getattr(sparse, f"{kind}_matrix")(counts)
    outputs = multi_split(value, [0.3, 0.7], seed=53)
    assert all(output.dtype == counts.dtype for output in outputs)
    if kind == "dense":
        assert np.array_equal(outputs[0] + outputs[1], counts)
    else:
        assert ((outputs[0] + outputs[1]) != sparse.csc_matrix(counts)).nnz == 0


def test_integral_float_input_returns_integer_counts():
    counts = np.array([[0.0, 2.0], [3.0, 1.0]], dtype=np.float32)
    outputs = multi_split(counts, [0.5, 0.5], seed=59)
    assert all(output.dtype == np.int64 for output in outputs)
    assert np.array_equal(outputs[0] + outputs[1], counts)


def test_sparse_duplicates_are_summed_safely_before_allocation():
    duplicated = sparse.csc_matrix(
        (
            np.array([5, 7, 3], dtype=np.int16),
            np.array([0, 0, 1]),
            np.array([0, 2, 3]),
        ),
        shape=(2, 2),
    )
    outputs = multi_split(duplicated, [0.4, 0.6], seed=61)
    expected = sparse.csc_matrix(np.array([[12, 0], [0, 3]], dtype=np.int16))
    assert all(output.dtype == np.int16 for output in outputs)
    assert ((outputs[0] + outputs[1]) != expected).nnz == 0
    assert not duplicated.has_canonical_format
    assert np.array_equal(duplicated.data, np.array([5, 7, 3], dtype=np.int16))


def test_canonical_csc_integer_input_uses_zero_copy_validation_fast_path():
    counts = sparse.csc_matrix(np.array([[0, 2], [3, 1]], dtype=np.int32))
    validated, output_dtype = _validate_sparse_counts(counts)
    assert validated is counts
    assert output_dtype == np.dtype(np.int32)


def test_sparse_duplicate_sum_exceeding_input_dtype_is_rejected():
    duplicated = sparse.csc_matrix(
        (
            np.array([100, 100], dtype=np.int8),
            np.array([0, 0]),
            np.array([0, 2]),
        ),
        shape=(1, 1),
    )
    with pytest.raises(CountSplitError, match="input dtype capacity"):
        multi_split(duplicated, [0.5, 0.5], seed=67)


def test_compatibility_bin_size_does_not_change_matrix_wide_allocation():
    counts = np.arange(120, dtype=np.int64).reshape(10, 12)
    small = multi_split(counts, [0.2, 0.3, 0.5], bin_size=1, seed=43)
    large = multi_split(counts, [0.2, 0.3, 0.5], bin_size=10_000, seed=43)
    assert all(np.array_equal(a, b) for a, b in zip(small, large, strict=True))

    sparse_small = split_sparse(sparse.csr_matrix(counts), 0.4, bin_size=1, seed=43)
    sparse_large = split_sparse(sparse.csr_matrix(counts), 0.4, bin_size=10_000, seed=43)
    assert all(
        (a != b).nnz == 0 for a, b in zip(sparse_small, sparse_large, strict=True)
    )


@pytest.mark.parametrize(
    "counts, proportions, message",
    [
        (np.array([[1.5]]), [0.5, 0.5], "integral"),
        (np.array([[-1]]), [0.5, 0.5], "nonnegative"),
        (np.array([[1]]), [-0.1, 1.1], "nonnegative"),
        (np.array([[1]]), [np.nan, 1.0], "finite"),
    ],
)
def test_invalid_inputs_fail_without_silent_coercion(counts, proportions, message):
    with pytest.raises(CountSplitError, match=message):
        multi_split(counts, proportions)


@pytest.mark.parametrize(
    "counts, message",
    [
        (np.array([[True]]), "real numeric"),
        (np.array([[1 + 0j]]), "real numeric"),
        (np.array([[2**63]], dtype=np.uint64), "64-bit"),
    ],
)
def test_unsafe_count_dtypes_and_ranges_are_rejected(counts, message):
    with pytest.raises(CountSplitError, match=message):
        multi_split(counts, [0.5, 0.5])
    with pytest.raises(CountSplitError, match=message):
        multi_split(sparse.csc_matrix(counts), [0.5, 0.5])


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_invalid_explicit_seeds_are_rejected(seed):
    with pytest.raises(CountSplitError, match="seed"):
        multi_split(np.ones((2, 2), dtype=np.int64), [0.5, 0.5], seed=seed)


def test_proportion_input_is_not_mutated_and_overflow_is_rejected():
    weights = np.array([1.0, 2.0, 3.0])
    original = weights.copy()
    multi_split(np.ones((2, 2), dtype=np.int64), weights, seed=3)
    assert np.array_equal(weights, original)
    with pytest.raises(CountSplitError, match="positive sum"):
        multi_split(np.ones((1, 1), dtype=np.int64), [1e308, 1e308])


def test_get_bins_validates_and_preserves_legacy_boundaries():
    assert get_bins(0) == [0]
    assert get_bins(10, 4) == [0, 4, 8, 10]
    with pytest.raises(CountSplitError, match="positive"):
        get_bins(10, 0)


def test_hdf5_and_legacy_cp_forms(tmp_path):
    source = tmp_path / "source.h5"
    first_path = tmp_path / "first.h5"
    second_path = tmp_path / "second.h5"
    copied = tmp_path / "copied.h5"
    counts = np.arange(60, dtype=np.int64).reshape(10, 6)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("infile", data=counts)
        handle.attrs["sentinel"] = "preserved"

    cp(f"{source} {copied}")
    assert copied.read_bytes() == source.read_bytes()
    split_mat_counts_h5(
        str(source), str(first_path), str(second_path), percent_1=0.4, bin_size=2, seed=13
    )
    expected_first, expected_second = split_mat_counts(counts, percent_1=0.4, seed=13)
    with h5py.File(first_path) as first_file, h5py.File(second_path) as second_file:
        assert np.array_equal(first_file["infile"][:] + second_file["infile"][:], counts)
        assert np.array_equal(first_file["infile"][:], expected_first)
        assert np.array_equal(second_file["infile"][:], expected_second)
        assert first_file.attrs["sentinel"] == "preserved"


def test_hdf5_seeded_result_is_chunk_size_invariant(tmp_path):
    source = tmp_path / "source.h5"
    counts = np.arange(120, dtype=np.int64).reshape(10, 12)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("counts", data=counts)

    paths = [tmp_path / f"fold_{index}.h5" for index in range(4)]
    split_mat_counts_h5(
        str(source), str(paths[0]), str(paths[1]), key="counts", bin_size=1, seed=47
    )
    split_mat_counts_h5(
        str(source), str(paths[2]), str(paths[3]), key="counts", bin_size=100, seed=47
    )
    for first_path, second_path in zip(paths[:2], paths[2:], strict=True):
        with h5py.File(first_path) as first, h5py.File(second_path) as second:
            assert np.array_equal(first["counts"][:], second["counts"][:])


def test_hdf5_validates_before_creating_outputs(tmp_path):
    source = tmp_path / "source.h5"
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    with h5py.File(source, "w") as handle:
        handle.create_dataset("wrong_key", data=np.ones((2, 2), dtype=np.int64))

    with pytest.raises(CountSplitError, match="key not found"):
        split_mat_counts_h5(str(source), str(first), str(second), key="counts")
    assert not first.exists() and not second.exists()
